"""
GPU-Accelerated LLM Inference Engine
Optimized transformer inference with FP16 mixed-precision and CUDA acceleration
"""

import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    GenerationConfig,
    BitsAndBytesConfig
)
from typing import List, Dict, Optional, Union
import time
import gc
from contextlib import contextmanager
import psutil
import os

from config import InferenceConfig


class GPUInferenceEngine:
    """
    High-performance GPU-accelerated inference engine for large language models
    """
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.generation_config = None
        self.device = torch.device(config.device)
        
        # Performance tracking
        self.inference_times = []
        self.memory_usage = []
        
        self._setup_model()
        self._setup_generation_config()
    
    def _setup_model(self):
        """Initialize model with GPU optimizations"""
        print(f"Loading model: {self.config.model_name}")
        print(f"Device: {self.device}")
        print(f"FP16: {self.config.use_fp16}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            padding_side="left"
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Model loading configuration
        model_kwargs = {
            "torch_dtype": torch.float16 if self.config.use_fp16 else torch.float32,
            "low_cpu_mem_usage": self.config.low_cpu_mem_usage,
            "device_map": "auto" if self.config.use_cuda else None,
        }
        
        # Add gradient checkpointing for memory efficiency
        if self.config.gradient_checkpointing:
            model_kwargs["use_cache"] = False
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            **model_kwargs
        )
        
        # Enable gradient checkpointing if specified
        if self.config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        
        # Move to device if not using device_map
        if not self.config.use_cuda or model_kwargs.get("device_map") is None:
            self.model = self.model.to(self.device)
        
        # Set to evaluation mode
        self.model.eval()
        
        print(f"Model loaded successfully on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def _setup_generation_config(self):
        """Setup generation configuration for optimal performance"""
        self.generation_config = GenerationConfig(
            max_length=self.config.max_length,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            top_k=self.config.top_k,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=False,
        )
    
    @contextmanager
    def _memory_cleanup(self):
        """Context manager for memory cleanup"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        yield
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    
    def _get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage statistics"""
        memory_stats = {}
        
        # System memory
        memory_stats['system_memory_gb'] = psutil.virtual_memory().used / (1024**3)
        
        # GPU memory if available
        if torch.cuda.is_available():
            memory_stats['gpu_memory_allocated_gb'] = torch.cuda.memory_allocated() / (1024**3)
            memory_stats['gpu_memory_reserved_gb'] = torch.cuda.memory_reserved() / (1024**3)
            memory_stats['gpu_memory_max_allocated_gb'] = torch.cuda.max_memory_allocated() / (1024**3)
        
        return memory_stats
    
    def generate(
        self, 
        prompts: Union[str, List[str]], 
        max_new_tokens: Optional[int] = None,
        batch_size: Optional[int] = None
    ) -> Dict[str, Union[str, List[str], float]]:
        """
        Generate text with GPU acceleration and performance tracking
        
        Args:
            prompts: Input prompt(s) for generation
            max_new_tokens: Maximum number of new tokens to generate
            batch_size: Batch size for processing (overrides config)
        
        Returns:
            Dictionary containing generated text, timing, and memory stats
        """
        if isinstance(prompts, str):
            prompts = [prompts]
        
        batch_size = batch_size or self.config.batch_size
        max_new_tokens = max_new_tokens or (self.config.max_length - 50)
        
        with self._memory_cleanup():
            # Tokenize inputs
            start_time = time.time()
            
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.max_length - max_new_tokens
            ).to(self.device)
            
            # Get memory usage before generation
            memory_before = self._get_memory_usage()
            
            # Generate with torch.no_grad for efficiency
            with torch.no_grad():
                if self.config.use_fp16:
                    with torch.cuda.amp.autocast():
                        outputs = self.model.generate(
                            **inputs,
                            generation_config=self.generation_config,
                            max_new_tokens=max_new_tokens,
                            num_return_sequences=1,
                            pad_token_id=self.tokenizer.pad_token_id
                        )
                else:
                    outputs = self.model.generate(
                        **inputs,
                        generation_config=self.generation_config,
                        max_new_tokens=max_new_tokens,
                        num_return_sequences=1,
                        pad_token_id=self.tokenizer.pad_token_id
                    )
            
            # Decode outputs
            generated_texts = self.tokenizer.batch_decode(
                outputs, 
                skip_special_tokens=True
            )
            
            # Remove input prompts from generated text
            for i, prompt in enumerate(prompts):
                if generated_texts[i].startswith(prompt):
                    generated_texts[i] = generated_texts[i][len(prompt):].strip()
            
            end_time = time.time()
            inference_time = end_time - start_time
            
            # Get memory usage after generation
            memory_after = self._get_memory_usage()
            
            # Track performance metrics
            self.inference_times.append(inference_time)
            self.memory_usage.append(memory_after)
            
            return {
                'generated_texts': generated_texts if len(generated_texts) > 1 else generated_texts[0],
                'inference_time': inference_time,
                'tokens_per_second': sum(len(text.split()) for text in generated_texts) / inference_time,
                'memory_before': memory_before,
                'memory_after': memory_after,
                'batch_size': len(prompts)
            }
    
    def benchmark_throughput(
        self, 
        test_prompts: List[str],
        sequence_lengths: Optional[List[int]] = None,
        batch_sizes: Optional[List[int]] = None
    ) -> Dict[str, Dict]:
        """
        Benchmark throughput across different batch sizes and sequence lengths
        
        Args:
            test_prompts: List of test prompts
            sequence_lengths: List of sequence lengths to test
            batch_sizes: List of batch sizes to test
        
        Returns:
            Dictionary with benchmark results
        """
        sequence_lengths = sequence_lengths or self.config.sequence_lengths
        batch_sizes = batch_sizes or self.config.batch_sizes
        
        results = {}
        
        print("Starting throughput benchmark...")
        print(f"Sequence lengths: {sequence_lengths}")
        print(f"Batch sizes: {batch_sizes}")
        
        for seq_len in sequence_lengths:
            results[f"seq_len_{seq_len}"] = {}
            
            for batch_size in batch_sizes:
                if batch_size > len(test_prompts):
                    continue
                
                print(f"Testing seq_len={seq_len}, batch_size={batch_size}")
                
                # Prepare batch
                batch_prompts = test_prompts[:batch_size]
                
                # Warmup runs
                for _ in range(self.config.warmup_runs):
                    self.generate(batch_prompts, max_new_tokens=seq_len//2)
                
                # Benchmark runs
                times = []
                for _ in range(self.config.benchmark_runs):
                    result = self.generate(batch_prompts, max_new_tokens=seq_len//2)
                    times.append(result['inference_time'])
                
                # Calculate statistics
                avg_time = sum(times) / len(times)
                min_time = min(times)
                max_time = max(times)
                throughput = batch_size / avg_time
                
                results[f"seq_len_{seq_len}"][f"batch_{batch_size}"] = {
                    'avg_inference_time': avg_time,
                    'min_inference_time': min_time,
                    'max_inference_time': max_time,
                    'throughput_samples_per_sec': throughput,
                    'tokens_per_second': result.get('tokens_per_second', 0),
                    'memory_usage': result.get('memory_after', {})
                }
        
        return results
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get aggregated performance statistics"""
        if not self.inference_times:
            return {}
        
        return {
            'avg_inference_time': sum(self.inference_times) / len(self.inference_times),
            'min_inference_time': min(self.inference_times),
            'max_inference_time': max(self.inference_times),
            'total_inferences': len(self.inference_times),
            'avg_memory_usage_gb': sum(
                mem.get('gpu_memory_allocated_gb', 0) 
                for mem in self.memory_usage
            ) / len(self.memory_usage) if self.memory_usage else 0
        }
    
    def clear_cache(self):
        """Clear GPU cache and reset performance tracking"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        self.inference_times.clear()
        self.memory_usage.clear()
