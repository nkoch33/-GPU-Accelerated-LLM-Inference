"""
Example usage of GPU-Accelerated LLM Inference Engine
Demonstrates various use cases and optimization techniques
"""

import torch
from gpu_inference import GPUInferenceEngine
from benchmark import LLMBenchmark
from config import InferenceConfig


def basic_inference_example():
    """Basic inference example"""
    print("Basic Inference Example")
    print("=" * 50)
    
    # Create configuration
    config = InferenceConfig(
        model_name="microsoft/DialoGPT-medium",
        use_fp16=True,
        max_length=256,
        batch_size=1
    )
    
    # Initialize engine
    engine = GPUInferenceEngine(config)
    
    # Single inference
    prompt = "The future of artificial intelligence is"
    result = engine.generate(prompt)
    
    print(f"Prompt: {prompt}")
    print(f"Generated: {result['generated_texts']}")
    print(f"Inference time: {result['inference_time']:.4f}s")
    print(f"Tokens per second: {result['tokens_per_second']:.2f}")
    print()


def batch_inference_example():
    """Batch inference example"""
    print("Batch Inference Example")
    print("=" * 50)
    
    config = InferenceConfig(
        model_name="microsoft/DialoGPT-medium",
        use_fp16=True,
        batch_size=4
    )
    
    engine = GPUInferenceEngine(config)
    
    # Batch inference
    prompts = [
        "The future of artificial intelligence is",
        "Climate change is affecting",
        "Machine learning algorithms can",
        "The development of renewable energy"
    ]
    
    result = engine.generate(prompts)
    
    print("Batch Results:")
    for i, (prompt, generated) in enumerate(zip(prompts, result['generated_texts'])):
        print(f"{i+1}. {prompt} -> {generated}")
    
    print(f"\nBatch inference time: {result['inference_time']:.4f}s")
    print(f"Throughput: {result['batch_size']/result['inference_time']:.2f} samples/sec")
    print()


def performance_comparison_example():
    """Compare FP16 vs FP32 performance"""
    print("Performance Comparison Example")
    print("=" * 50)
    
    prompt = "The future of artificial intelligence is"
    
    # FP16 configuration
    fp16_config = InferenceConfig(
        model_name="microsoft/DialoGPT-medium",
        use_fp16=True,
        batch_size=1
    )
    fp16_engine = GPUInferenceEngine(fp16_config)
    
    # FP32 configuration
    fp32_config = InferenceConfig(
        model_name="microsoft/DialoGPT-medium",
        use_fp16=False,
        batch_size=1
    )
    fp32_engine = GPUInferenceEngine(fp32_config)
    
    # Benchmark both
    print("Testing FP16...")
    fp16_result = fp16_engine.generate(prompt)
    
    print("Testing FP32...")
    fp32_result = fp32_engine.generate(prompt)
    
    # Compare results
    speedup = fp32_result['inference_time'] / fp16_result['inference_time']
    latency_reduction = (1 - fp16_result['inference_time'] / fp32_result['inference_time']) * 100
    
    print(f"\nPerformance Comparison:")
    print(f"FP16 inference time: {fp16_result['inference_time']:.4f}s")
    print(f"FP32 inference time: {fp32_result['inference_time']:.4f}s")
    print(f"Speedup: {speedup:.2f}x")
    print(f"Latency reduction: {latency_reduction:.1f}%")
    print()


def memory_optimization_example():
    """Demonstrate memory optimization techniques"""
    print("Memory Optimization Example")
    print("=" * 50)
    
    config = InferenceConfig(
        model_name="microsoft/DialoGPT-medium",
        use_fp16=True,
        gradient_checkpointing=True,
        low_cpu_mem_usage=True,
        batch_size=2
    )
    
    engine = GPUInferenceEngine(config)
    
    # Test memory usage
    prompts = [
        "The future of artificial intelligence is",
        "Climate change is affecting our planet"
    ]
    
    result = engine.generate(prompts)
    
    print("Memory Usage:")
    memory_stats = result['memory_after']
    for key, value in memory_stats.items():
        if 'gb' in key:
            print(f"{key}: {value:.2f} GB")
    
    print(f"Generated text: {result['generated_texts']}")
    print()


def interactive_chat_example():
    """Interactive chat example"""
    print("Interactive Chat Example")
    print("=" * 50)
    print("Type 'quit' to exit\n")
    
    config = InferenceConfig(
        model_name="microsoft/DialoGPT-medium",
        use_fp16=True,
        max_length=128,
        temperature=0.8
    )
    
    engine = GPUInferenceEngine(config)
    
    conversation_history = ""
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        
        if not user_input:
            continue
        
        # Add to conversation history
        conversation_history += f"Human: {user_input}\nBot: "
        
        # Generate response
        result = engine.generate(conversation_history, max_new_tokens=50)
        response = result['generated_texts']
        
        # Update conversation history
        conversation_history += f"{response}\n"
        
        print(f"Bot: {response}")
        print(f"(Response time: {result['inference_time']:.3f}s)\n")
        
        # Keep conversation history manageable
        if len(conversation_history) > 500:
            conversation_history = conversation_history[-500:]


def benchmark_example():
    """Run comprehensive benchmark"""
    print("Running Comprehensive Benchmark")
    print("=" * 50)
    
    config = InferenceConfig(
        model_name="microsoft/DialoGPT-medium",
        use_fp16=True,
        sequence_lengths=[64, 128, 256],
        batch_sizes=[1, 2, 4],
        warmup_runs=2,
        benchmark_runs=5
    )
    
    benchmark = LLMBenchmark(config)
    report_path = benchmark.generate_report()
    
    print(f"Benchmark completed! Report saved to: {report_path}")
    print()


def main():
    """Run all examples"""
    print("GPU-Accelerated LLM Inference Examples")
    print("=" * 60)
    
    # Check CUDA availability
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("CUDA not available, using CPU")
    
    print()
    
    try:
        # Run examples
        basic_inference_example()
        batch_inference_example()
        performance_comparison_example()
        memory_optimization_example()
        
        # Ask user if they want to run interactive chat
        response = input("Would you like to try the interactive chat? (y/n): ").strip().lower()
        if response in ['y', 'yes']:
            interactive_chat_example()
        
        # Ask user if they want to run benchmark
        response = input("Would you like to run the comprehensive benchmark? (y/n): ").strip().lower()
        if response in ['y', 'yes']:
            benchmark_example()
        
    except KeyboardInterrupt:
        print("\n\nExamples interrupted by user")
    except Exception as e:
        print(f"\nError running examples: {e}")
        print("Make sure you have installed all requirements: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
