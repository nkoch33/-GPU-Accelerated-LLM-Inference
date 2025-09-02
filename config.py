"""
Configuration settings for GPU-accelerated LLM inference
"""
import os
from dataclasses import dataclass
from typing import Optional, List

@dataclass
class InferenceConfig:
    """Configuration for LLM inference optimization"""
    
    # Model settings
    model_name: str = "microsoft/DialoGPT-medium"
    max_length: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    
    # GPU optimization settings
    use_fp16: bool = True
    use_cuda: bool = True
    device: str = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    batch_size: int = 1
    max_batch_size: int = 8
    
    # Memory optimization
    gradient_checkpointing: bool = True
    low_cpu_mem_usage: bool = True
    torch_dtype: str = "float16" if use_fp16 else "float32"
    
    # Benchmarking settings
    warmup_runs: int = 3
    benchmark_runs: int = 10
    sequence_lengths: List[int] = None
    batch_sizes: List[int] = None
    
    def __post_init__(self):
        if self.sequence_lengths is None:
            self.sequence_lengths = [64, 128, 256, 512, 1024]
        if self.batch_sizes is None:
            self.batch_sizes = [1, 2, 4, 8]
        
        # Auto-detect CUDA availability
        try:
            import torch
            if torch.cuda.is_available() and self.use_cuda:
                self.device = "cuda"
            else:
                self.device = "cpu"
                self.use_fp16 = False
        except ImportError:
            self.device = "cpu"
            self.use_fp16 = False
