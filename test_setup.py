"""
Simple test script to verify the GPU-accelerated LLM inference setup
"""

import sys
import torch
from config import InferenceConfig

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    
    try:
        from gpu_inference import GPUInferenceEngine
        print("GPUInferenceEngine imported successfully")
    except ImportError as e:
        print(f"Failed to import GPUInferenceEngine: {e}")
        return False
    
    try:
        from benchmark import LLMBenchmark
        print("LLMBenchmark imported successfully")
    except ImportError as e:
        print(f"Failed to import LLMBenchmark: {e}")
        return False
    
    return True

def test_config():
    """Test configuration creation"""
    print("\nTesting configuration...")
    
    try:
        config = InferenceConfig()
        print(f"Configuration created successfully")
        print(f"   Model: {config.model_name}")
        print(f"   Device: {config.device}")
        print(f"   FP16: {config.use_fp16}")
        return True
    except Exception as e:
        print(f"Configuration test failed: {e}")
        return False

def test_cuda_availability():
    """Test CUDA availability"""
    print("\nTesting CUDA availability...")
    
    if torch.cuda.is_available():
        print(f"CUDA is available")
        print(f"   Device: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        return True
    else:
        print("CUDA is not available - will use CPU")
        return False

def test_dependencies():
    """Test if all required dependencies are installed"""
    print("\nTesting dependencies...")
    
    required_packages = [
        'torch',
        'transformers', 
        'numpy',
        'tqdm',
        'psutil',
        'matplotlib',
        'seaborn',
        'pandas'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"{package}")
        except ImportError:
            print(f"{package} - not installed")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    return True

def main():
    """Run all tests"""
    print("GPU-Accelerated LLM Inference Setup Test")
    print("=" * 50)
    
    tests = [
        test_dependencies,
        test_imports,
        test_config,
        test_cuda_availability
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"Test {test.__name__} failed with exception: {e}")
            results.append(False)
    
    print("\n" + "=" * 50)
    print("Test Results Summary:")
    
    passed = sum(results)
    total = len(results)
    
    if passed == total:
        print(f"All tests passed ({passed}/{total})")
        print("\nSetup is ready! You can now run:")
        print("   python example_usage.py")
    else:
        print(f"{passed}/{total} tests passed")
        print("\nPlease fix the issues above before proceeding")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
