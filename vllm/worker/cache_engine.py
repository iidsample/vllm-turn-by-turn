# SPDX-License-Identifier: Apache-2.0
"""CacheEngine class for managing the KV cache."""
import time
from typing import List, Dict, Tuple, Optional

import torch

from vllm.attention import get_attn_backend
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, ParallelConfig
from vllm.logger import init_logger
from vllm.utils import (STR_DTYPE_TO_TORCH_DTYPE, LayerBlockType,
                        get_dtype_size, is_pin_memory_available)    
from vllm.core.block_manager import BlockTable


logger = init_logger(__name__)


class CacheEngine:
    """Manages the KV cache.

    This class is responsible for initializing and managing the GPU and CPU KV
    caches. It also provides methods for performing KV cache operations, such
    as swapping and copying.
    """

    def __init__(
        self,
        cache_config: CacheConfig,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        device_config: DeviceConfig,
    ) -> None:
        self.cache_config = cache_config
        self.model_config = model_config
        self.parallel_config = parallel_config
        self.device_config = device_config

        self.head_size = model_config.get_head_size()
        # Models like Jamba, have mixed typed layers, E.g Mamba
        self.num_attention_layers = model_config.get_num_layers_by_block_type(
            parallel_config, LayerBlockType.attention)
        self.num_kv_heads = model_config.get_num_kv_heads(parallel_config)

        self.block_size = cache_config.block_size
        self.num_gpu_blocks = cache_config.num_gpu_blocks
        if self.num_gpu_blocks:
            self.num_gpu_blocks //= parallel_config.pipeline_parallel_size
        self.num_cpu_blocks = cache_config.num_cpu_blocks
        if self.num_cpu_blocks:
            self.num_cpu_blocks //= parallel_config.pipeline_parallel_size

        if cache_config.cache_dtype == "auto":
            self.dtype = model_config.dtype
        else:
            self.dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]

        # Get attention backend.
        self.attn_backend = get_attn_backend(self.head_size,
                                             model_config.dtype,
                                             cache_config.cache_dtype,
                                             self.block_size,
                                             model_config.is_attention_free,
                                             use_mla=model_config.use_mla)

        # Initialize the cache.
        self.gpu_cache = self._allocate_kv_cache(
            self.num_gpu_blocks, self.device_config.device_type)
        self.cpu_cache = self._allocate_kv_cache(self.num_cpu_blocks, "cpu")
        
        # Create dedicated CUDA streams for async export/import operations
        if self.device_config.device_type == "cuda":
            self.export_stream = torch.cuda.Stream()
            self.import_stream = torch.cuda.Stream()
        else:
            self.export_stream = None
            self.import_stream = None

    def _allocate_kv_cache(
        self,
        num_blocks: int,
        device: str,
    ) -> List[torch.Tensor]:
        """Allocates KV cache on the specified device."""
        kv_cache_shape = self.attn_backend.get_kv_cache_shape(
            num_blocks, self.block_size, self.num_kv_heads, self.head_size)
        pin_memory = is_pin_memory_available() if device == "cpu" else False
        kv_cache: List[torch.Tensor] = []

        for _ in range(self.num_attention_layers):
            # null block in CpuGpuBlockAllocator requires at least that
            # block to be zeroed-out.
            # We zero-out everything for simplicity.
            layer_kv_cache = torch.zeros(kv_cache_shape,
                                         dtype=self.dtype,
                                         pin_memory=pin_memory,
                                         device=device)

            # view back to (TOTAL_PAGES, PAGE_SIZE, entry_shape...) for cases
            # when entry_shape is higher than 1D
            kv_cache.append(layer_kv_cache)
        return kv_cache

    def swap_in(self, src_to_dst: torch.Tensor) -> None:
        # NOTE: src_to_dst is a map from CPU block number to GPU block number.
        for i in range(self.num_attention_layers):
            self.attn_backend.swap_blocks(self.cpu_cache[i], self.gpu_cache[i],
                                          src_to_dst)

    def swap_out(self, src_to_dst: torch.Tensor) -> None:
        # NOTE: src_to_dst is a map from GPU block number to CPU block number.
        for i in range(self.num_attention_layers):
            self.attn_backend.swap_blocks(self.gpu_cache[i], self.cpu_cache[i],
                                          src_to_dst)

    def copy(self, src_to_dsts: torch.Tensor) -> None:
        # NOTE: src_to_dsts is a map from source GPU block number to a list of
        # destination GPU block numbers.
        self.attn_backend.copy_blocks(self.gpu_cache, src_to_dsts)

    # ---- KV Cache Export/Import Methods ----

    def get_block_kv_data(self, physical_block_ids: List[int], output_file: str = "kv_cache.txt") -> bool:
        """Get KV cache data for a specific physical block and write to file."""
        for physical_block_id in physical_block_ids:
            try:
                with open(output_file, "w") as f:
                    header = f"KV_CACHE_BLOCK_{physical_block_id}"
                    f.write(header + "\n")
                    
                    for layer_idx in range(self.num_attention_layers):
                        # Direct access to GPU cache
                        block_cache = self.gpu_cache[layer_idx][:, physical_block_id, :, :, :]
                        
                        if block_cache.dtype == torch.bfloat16:
                            k_cache = block_cache[0].float().cpu().numpy()
                            v_cache = block_cache[1].float().cpu().numpy()
                        else:
                            k_cache = block_cache[0].cpu().numpy()
                            v_cache = block_cache[1].cpu().numpy()
                        
                        # Write raw values
                        f.write(f"LAYER_{layer_idx}_K_SHAPE {k_cache.shape}\n")
                        for i, row in enumerate(k_cache):
                            f.write(f"LAYER_{layer_idx}_K_ROW_{i} {' '.join(map(str, row.flatten()))}\n")
                        
                        f.write(f"LAYER_{layer_idx}_V_SHAPE {v_cache.shape}\n")
                        for i, row in enumerate(v_cache):
                            f.write(f"LAYER_{layer_idx}_V_ROW_{i} {' '.join(map(str, row.flatten()))}\n")
                return True
            
            except Exception as e:
                f.write(f"Error accessing block {physical_block_id}: {e}")
                return False

    def get_kv_cache_shape_per_block(self) -> Tuple[int, ...]:
        """Returns the shape of the KV cache for a single block for one layer."""
        # Shape is (2, block_size, num_kv_heads, head_size)
        # Derived from the global shape (2, num_blocks, block_size, ...)
        # Use 1 for num_blocks if it's 0, as get_kv_cache_shape might expect > 0
        num_blocks_for_shape = self.num_gpu_blocks if self.num_gpu_blocks else 1
        global_shape = self.attn_backend.get_kv_cache_shape(
            num_blocks_for_shape,
            self.block_size,
            self.num_kv_heads,
            self.head_size)

        # Expected global shape: (2, num_blocks, block_size, num_kv_heads, head_size)
        if len(global_shape) != 5 or global_shape[0] != 2:
             logger.warning(f"Unexpected KV cache shape from backend: {global_shape}. "
                            "Assuming standard per-block shape: (2, block_size, num_kv_heads, head_size).", exc_info=True)
             # Return the expected shape directly based on parameters as fallback
             return (2, self.block_size, self.num_kv_heads, self.head_size)

        # Extract shape by removing the num_blocks dimension (index 1)
        per_block_shape = (global_shape[0], ) + global_shape[2:]
        # Expected per_block_shape: (2, block_size, num_kv_heads, head_size)
        return per_block_shape

    def export_blocks_to_cpu_buffer(
        self,
        block_table: List[int]
    ) -> List[List[torch.Tensor]]:
        """Copies the KV cache data from GPU blocks specified by a block table
           to a CPU buffer keyed by logical block index.

        Args:
            block_table: The block table mapping logical indices to physical blocks
                         for the sequence group to export.

        Returns:
            A list of lists of CPU tensors.
            Each list contains one tensor per layer, holding the combined K/V
            data for that block (shape: (2, block_size, ...)).
        """
        cpu_buffer: List[List[torch.Tensor]] = []
        if not self.gpu_cache:
            logger.warning("GPU cache is empty. Cannot export.")
            return cpu_buffer
        if self.num_gpu_blocks == 0:
            logger.warning("No GPU blocks allocated. Cannot export.")
            return cpu_buffer


        for physical_block_id in block_table:
            try:    
                combined_tensors_for_block: List[torch.Tensor] = []
                for layer_idx in range(self.num_attention_layers):
                    combined_gpu_slice = self.gpu_cache[layer_idx][:, physical_block_id, :, :, :]
                    combined_tensors_for_block.append(combined_gpu_slice.cpu())
                
                cpu_buffer.append(combined_tensors_for_block)
                logger.info(f"{len(combined_tensors_for_block)} LEN TENSORS FOR BLOCK APPENDED")
            
            except Exception as e:
                logger.error(f"Error accessing block {physical_block_id}: {e}")
                return False
        
        return cpu_buffer

    def export_blocks_to_cpu_buffer_async(
        self,
        block_table: List[int]
    ) -> Tuple[torch.Tensor, torch.cuda.Event]:
        """Asynchronously exports KV cache from GPU to CPU using a separate CUDA stream.
        
        Args:
            block_table: The block table mapping logical indices to physical blocks.
        
        Returns:
            Tuple of (cpu_buffer, completion_event):
            - cpu_buffer: Tensor of shape [num_blocks, num_layers, ...] (data may not be ready yet!)
            - completion_event: CUDA event to check/wait for completion
        """
        if self.export_stream is None:
            logger.warning("Export stream not available (non-CUDA device). Falling back to sync export.")
            return self.export_blocks_to_cpu_buffer(block_table), None
        
        num_blocks = len(block_table)
        
        # Pre-allocate CPU buffer as a single tensor (faster than nested lists)
        sample_shape = self.gpu_cache[0][:, 0, :, :, :].shape
        # Shape: [num_blocks, num_layers, *sample_shape]
        cpu_buffer = torch.empty(
            (num_blocks, self.num_attention_layers, *sample_shape),
            dtype=self.dtype,
            device='cpu',
            pin_memory=True  # Faster GPU->CPU transfer
        )
        
        # Now do the copies on the stream - just copies, no allocations!
        with torch.cuda.stream(self.export_stream):
            # gpu_buffer: List[List[torch.Tensor]] = []
            # for _ in range(num_blocks):
            #     block_tensors = [torch.empty(sample_shape, dtype=self.dtype, device='gpu') 
            #                   for _ in range(self.num_attention_layers)]
            #     gpu_buffer.append(block_tensors)
            
            # for block_idx, physical_block_id in enumerate(block_table):
            #     try:
            #         for layer_idx in range(self.num_attention_layers):
            #             gpu_slice = self.gpu_cache[layer_idx][:, physical_block_id, :, :, :]
            #             gpu_buffer[block_idx][layer_idx] = gpu_slice
            #     except Exception as e:
            #         logger.error(f"Error accessing block {physical_block_id}: {e}")
            #         return [], None

            # cpu_buffer.copy_(gpu_buffer, non_blocking=True)
            gpu_stacked = torch.stack([
                torch.stack([self.gpu_cache[layer_idx][:, bid, :, :, :] 
                            for layer_idx in range(self.num_attention_layers)])
                for bid in block_table
            ])
            cpu_buffer.copy_(gpu_stacked, non_blocking=True)
            
            completion_event = torch.cuda.Event()
            completion_event.record(self.export_stream)
        
        # logger.info(f"Initiated async export of {num_blocks} block.s")
        return cpu_buffer, completion_event

    def import_cpu_buffer_to_gpu(
        self,
        cpu_buffer: torch.Tensor,
        block_table: List[int]
    ) -> None:
        """Synchronously imports KV cache from CPU to GPU.
        
        Uses a two-stage approach for efficiency:
        1. Single CPU→GPU copy of entire buffer to a staging area
        2. GPU→GPU scatter to place blocks in correct KV cache locations

        Args:
            cpu_buffer: Tensor of shape [num_blocks, num_layers, *block_shape] containing
                       the KV cache data on CPU.
            block_table: The block table for the target sequence group, mapping
                         logical block numbers to allocated physical GPU blocks.
        """
        if cpu_buffer is None or cpu_buffer.numel() == 0:
            logger.debug("Import CPU buffer is empty. Nothing to import.")
            return
        if not self.gpu_cache:
            logger.error("GPU cache is empty. Cannot import.")
            return
        if self.num_gpu_blocks == 0:
            logger.error("No GPU blocks allocated. Cannot import.")
            return

        num_blocks = len(block_table)
        
        # Stage 1: Single CPU→GPU copy of entire buffer
        gpu_staging = cpu_buffer.to(device='cuda', non_blocking=False)
        
        # Stage 2: GPU→GPU scatter - place blocks in correct KV cache locations
        for logical_idx, target_physical_gpu_id in enumerate(block_table):
            if target_physical_gpu_id >= self.num_gpu_blocks:
                logger.error(f"Target physical block ID {target_physical_gpu_id} "
                             f"is out of bounds ({self.num_gpu_blocks}). Skipping import.")
                continue

            if logical_idx >= num_blocks:
                logger.error(f"Logical index {logical_idx} out of bounds for cpu_buffer "
                             f"(num_blocks={num_blocks}). Skipping.")
                continue

            try:
                for layer_idx in range(self.num_attention_layers):
                    # Source: staging buffer for this block and layer
                    src_block = gpu_staging[logical_idx, layer_idx]
                    # Target: KV cache slot for this physical block
                    self.gpu_cache[layer_idx][:, target_physical_gpu_id, ...].copy_(src_block)

            except IndexError:
                logger.error(f"IndexError accessing target GPU block {target_physical_gpu_id}. "
                             f"Is num_gpu_blocks ({self.num_gpu_blocks}) correct?", exc_info=True)
                continue
            except Exception as e:
                logger.error(f"Error copying data for logical block {logical_idx} "
                             f"to physical block {target_physical_gpu_id}: {e}", exc_info=True)
                continue
        
        logger.info(f"Completed sync import of {num_blocks} blocks via GPU staging")

    def import_cpu_buffer_to_gpu_async(
        self,
        cpu_buffer: torch.Tensor,
        block_table: List[int]
    ) -> Optional[torch.cuda.Event]:
        """Asynchronously imports KV cache from CPU to GPU using a separate CUDA stream.
        
        Uses a two-stage approach for efficiency:
        1. Single CPU→GPU copy of entire buffer to a staging area
        2. GPU→GPU scatter to place blocks in correct KV cache locations
        
        Args:
            cpu_buffer: Tensor of shape [num_blocks, num_layers, *block_shape] containing
                       the KV cache data on CPU (ideally pinned memory).
            block_table: The block table for the target sequence group, mapping
                        logical block numbers to allocated physical GPU blocks.
        
        Returns:
            completion_event: CUDA event to check/wait for completion, or None if failed.
        """
        if cpu_buffer is None or cpu_buffer.numel() == 0:
            logger.debug("Import CPU buffer is empty. Nothing to import.")
            return None
        if not self.gpu_cache:
            logger.error("GPU cache is empty. Cannot import.")
            return None
        if self.num_gpu_blocks == 0:
            logger.error("No GPU blocks allocated. Cannot import.")
            return None
        
        if self.import_stream is None:
            logger.warning("Import stream not available (non-CUDA device). Falling back to sync import.")
            self.import_cpu_buffer_to_gpu(cpu_buffer, block_table)
            return None
        
        num_blocks = len(block_table)
        
        with torch.cuda.stream(self.import_stream):
            # Stage 1: Single CPU→GPU copy of entire buffer
            # Pre-allocate GPU staging buffer matching cpu_buffer shape
            # start_event = torch.cuda.Event(enable_timing=True)
            # end_event = torch.cuda.Event(enable_timing=True)
            # start_event.record()
            gpu_staging = torch.empty_like(cpu_buffer, device='cuda')
            # time_start = time.time()
            gpu_staging.copy_(cpu_buffer, non_blocking=True)
            # end_event.record()
            # torch.cuda.synchronize()
            # print(f"Big Copy: {start_event.elapsed_time(end_event):.2f}ms")
            # print(f"CPU->GPU copy timing {time.time() - time_start}s")
            
            # # Stage 2: GPU→GPU scatter - place blocks in correct KV cache locations
            # for logical_idx, target_physical_gpu_id in enumerate(block_table):
            #     if target_physical_gpu_id >= self.num_gpu_blocks:
            #         logger.error(f"Target physical block ID {target_physical_gpu_id} "
            #                     f"is out of bounds ({self.num_gpu_blocks}). Skipping import.")
            #         continue
                
            #     if logical_idx >= num_blocks:
            #         logger.error(f"Logical index {logical_idx} out of bounds for cpu_buffer "
            #                     f"(num_blocks={num_blocks}). Skipping.")
            #         continue
                
            try:
                # gpu_staging shape: [num_blocks, num_layers, *block_shape]
                # gpu_cache[layer] shape: [2, num_gpu_blocks, block_size, num_kv_heads, head_size]
                # start_event = torch.cuda.Event(enable_timing=True)
                # end_event = torch.cuda.Event(enable_timing=True)
                # start_event.record()
                block_indices = torch.tensor(block_table, dtype=torch.long, device='cuda')
                for layer_idx in range(self.num_attention_layers):
                    # Source: staging buffer for this block and layer
                    # time_ref = time.time()
                    # src_block = gpu_staging[logical_idx, layer_idx]
                    # print(f"Referencing gpu staging {time.time() - time_ref}s")
                    # Target: KV cache slot for this physical block
                    # time_ref = time.time()
                    # start_event_1 = torch.cuda.Event(enable_timing=True)
                    # end_event_1 = torch.cuda.Event(enable_timing=True)
                    # start_event_1.record()
                    src = gpu_staging[:, layer_idx].transpose(0, 1)
                    self.gpu_cache[layer_idx].index_copy_(1, block_indices, src)
                    # end_event_1.record()
                    # torch.cuda.synchronize()
                    # print(f"Single block Scatter: {start_event_1.elapsed_time(end_event_1):.2f}ms")
                    # print(f"Moving to gpu cache {time.time() - time_ref}s")
                # print("GPU->GPU timing", time.time() - time_start)
                # end_event.record()
                # torch.cuda.synchronize()
                # print(f"Scatter: {start_event.elapsed_time(end_event):.2f}ms")
            except IndexError:
                logger.error(f"IndexError accessing target GPU block. "
                            f"Is num_gpu_blocks ({self.num_gpu_blocks}) correct?", exc_info=True)
                # continue
            except Exception as e:
                logger.error(f"Error copying data for logical block "
                            f"to physical block: {e}", exc_info=True)
                # continue
            
            # Record completion event
            completion_event = torch.cuda.Event()
            completion_event.record(self.import_stream)
        
        logger.info(f"Initiated async import of {num_blocks} blocks via GPU staging")
        return completion_event

    # ---- End KV Cache Export/Import Methods ----

    @staticmethod
    def get_cache_block_size(
        cache_config: CacheConfig,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
    ) -> int:
        head_size = model_config.get_head_size()
        num_heads = model_config.get_num_kv_heads(parallel_config)
        num_attention_layers = model_config.get_num_layers_by_block_type(
            parallel_config, LayerBlockType.attention)

        if cache_config.cache_dtype == "auto":
            dtype = model_config.dtype
        else:
            dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]

        key_cache_entry = num_heads * head_size

        # For MLA there is no value cache, since the latent vector
        # is joint keys and values.
        value_cache_entry = key_cache_entry if not model_config.use_mla else 0
        total = num_attention_layers * cache_config.block_size * \
            (key_cache_entry + value_cache_entry)

        dtype_size = get_dtype_size(dtype)
        return dtype_size * total
