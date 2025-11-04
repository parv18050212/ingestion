#!/usr/bin/env python3
"""
Quick setup verification for DeepSeek-OCR on A100 GPU
Tests all dependencies and GPU configuration
"""

import sys
import time
from pathlib import Path


class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'


def print_header(title: str):
    print(f"\n{Colors.BOLD}{'='*70}{Colors.END}")
    print(f"{Colors.BOLD}{title:^70}{Colors.END}")
    print(f"{Colors.BOLD}{'='*70}{Colors.END}\n")


def print_success(msg: str):
    print(f"{Colors.GREEN}[OK]{Colors.END} {msg}")


def print_error(msg: str):
    print(f"{Colors.RED}[FAIL]{Colors.END} {msg}")


def print_warning(msg: str):
    print(f"{Colors.YELLOW}[WARN]{Colors.END} {msg}")


def print_info(msg: str):
    print(f"{Colors.BLUE}[INFO]{Colors.END} {msg}")


def test_python_version():
    """Test Python version."""
    print_header("Python Version")
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"

    if version.major == 3 and version.minor >= 10:
        print_success(f"Python {version_str}")
        return True
    else:
        print_error(f"Python {version_str} (need 3.10+)")
        return False


def test_pytorch():
    """Test PyTorch installation and CUDA."""
    print_header("PyTorch & CUDA")

    try:
        import torch
        print_success(f"PyTorch {torch.__version__}")

        # Check CUDA
        if torch.cuda.is_available():
            print_success("CUDA is available")

            # Get GPU info
            gpu_count = torch.cuda.device_count()
            print_info(f"GPU count: {gpu_count}")

            for i in range(gpu_count):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_capability = torch.cuda.get_device_capability(i)
                total_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3

                print_info(f"GPU {i}: {gpu_name}")
                print_info(f"  Compute Capability: {gpu_capability[0]}.{gpu_capability[1]}")
                print_info(f"  Total VRAM: {total_memory:.1f}GB")

                # Test tensor creation
                test_tensor = torch.zeros(1000, 1000).cuda(i)
                allocated = torch.cuda.memory_allocated(i) / 1024**2
                print_info(f"  Test allocation: {allocated:.1f}MB")
                del test_tensor
                torch.cuda.empty_cache()

            return True
        else:
            print_error("CUDA is NOT available")
            print_warning("DeepSeek-OCR requires CUDA GPU")
            return False

    except ImportError:
        print_error("PyTorch not installed")
        print_info("Install with: pip install torch>=2.6.0")
        return False
    except Exception as e:
        print_error(f"PyTorch test failed: {e}")
        return False


def test_transformers():
    """Test transformers library."""
    print_header("Transformers")

    try:
        import transformers
        print_success(f"Transformers {transformers.__version__}")

        # Check version
        version = tuple(int(x) for x in transformers.__version__.split('.')[:2])
        if version >= (4, 46):
            print_success("Version is compatible (4.46+)")
            return True
        else:
            print_warning(f"Version {transformers.__version__} may not be compatible (need 4.46+)")
            return False

    except ImportError:
        print_error("Transformers not installed")
        print_info("Install with: pip install transformers>=4.46.3")
        return False


def test_flash_attention():
    """Test flash attention (optional)."""
    print_header("Flash Attention (Optional)")

    try:
        import flash_attn
        print_success(f"Flash Attention {flash_attn.__version__}")
        print_info("This will speed up inference significantly")
        return True
    except ImportError:
        print_warning("Flash Attention not installed (optional)")
        print_info("For faster inference: pip install flash-attn>=2.7.3 --no-build-isolation")
        return True  # Not critical


def test_other_dependencies():
    """Test other required dependencies."""
    print_header("Other Dependencies")

    deps = {
        "pymupdf": "fitz",
        "Pillow": "PIL",
        "langchain_text_splitters": "langchain_text_splitters",
        "google.generativeai": "google.generativeai",
        "supabase": "supabase",
        "python-dotenv": "dotenv",
        "accelerate": "accelerate",
    }

    all_ok = True
    for package, import_name in deps.items():
        try:
            module = __import__(import_name.split('.')[0])
            version = getattr(module, '__version__', 'unknown')
            print_success(f"{package}: {version}")
        except ImportError:
            print_error(f"{package} not installed")
            all_ok = False

    if not all_ok:
        print_info("\nInstall missing packages: pip install -r requirements_deepseek.txt")

    return all_ok


def test_environment():
    """Test environment variables."""
    print_header("Environment Configuration")

    import os
    from dotenv import load_dotenv

    load_dotenv()

    required_vars = [
        "SUPABASE_URL",
        "SUPABASE_SERVICE_KEY",
        "GOOGLE_API_KEY",
    ]

    optional_vars = [
        "COURSE_MATERIALS_DIR",
        "PROCESSED_DIR",
        "DEEPSEEK_DPI",
        "DEEPSEEK_PROMPT_TYPE",
    ]

    all_ok = True
    for var in required_vars:
        value = os.getenv(var)
        if value:
            if "KEY" in var or "SECRET" in var:
                display = value[:10] + "..." if len(value) > 10 else "***"
            else:
                display = value
            print_success(f"{var} = {display}")
        else:
            print_error(f"{var} is NOT set")
            all_ok = False

    print("\nOptional configuration:")
    for var in optional_vars:
        value = os.getenv(var)
        if value:
            print_info(f"{var} = {value}")
        else:
            print_info(f"{var} = (using default)")

    if not all_ok:
        print_warning("\nCreate a .env file with required variables")
        print_info("See DEEPSEEK_SETUP.md for details")

    return all_ok


def test_model_loading():
    """Test loading DeepSeek-OCR model."""
    print_header("DeepSeek-OCR Model Loading")

    print_info("This will download ~7GB on first run...")
    print_info("Testing model initialization (may take a few minutes)...")

    try:
        from deepseek_ocr import create_processor
        import torch

        start_time = time.time()

        # Create processor for A100
        processor = create_processor(vram_gb=40, quantize=False)

        load_time = time.time() - start_time

        print_success(f"Model loaded successfully in {load_time:.1f}s")

        # Show VRAM usage
        vram = processor.get_vram_usage()
        if vram["available"]:
            print_info(f"VRAM allocated: {vram['allocated_gb']:.2f}GB / {vram['total_gb']:.2f}GB")
            print_info(f"VRAM free: {vram['free_gb']:.2f}GB")

            # Check if enough VRAM
            if vram['free_gb'] < 2:
                print_warning("Low VRAM available - may run into issues with large PDFs")
            else:
                print_success("Sufficient VRAM available")

        return True

    except Exception as e:
        print_error(f"Model loading failed: {e}")
        print_info("Check your internet connection and GPU availability")
        return False


def test_sample_ocr():
    """Test OCR on a sample image."""
    print_header("Sample OCR Test")

    print_info("Creating a test image with text and formulas...")

    try:
        from PIL import Image, ImageDraw, ImageFont
        from deepseek_ocr import create_processor
        import io

        # Create test image with math
        img = Image.new('RGB', (800, 400), color='white')
        draw = ImageDraw.Draw(img)

        # Try to use a larger font
        try:
            font = ImageFont.truetype("arial.ttf", 32)
        except:
            font = ImageFont.load_default()

        # Draw some text and formulas
        test_text = [
            "Sample Physics Document",
            "",
            "The equation of motion is:",
            "F = ma",
            "",
            "Kinetic energy: KE = 1/2 mv^2",
            "",
            "Einstein's equation: E = mc^2"
        ]

        y = 20
        for line in test_text:
            draw.text((20, y), line, fill='black', font=font)
            y += 40

        # Convert to bytes
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        image_bytes = buf.getvalue()

        print_info("Processing test image with DeepSeek-OCR...")

        # Get processor
        processor = create_processor(vram_gb=40)

        # Process image
        start_time = time.time()
        result = processor.process_image(image_bytes, prompt_type="document_markdown")
        ocr_time = time.time() - start_time

        print_success(f"OCR completed in {ocr_time:.2f}s")
        print_info(f"Format detected: {result['format']}")
        print_info(f"Has LaTeX: {result['metadata']['has_latex']}")
        print_info(f"Extracted text length: {len(result['text'])} chars")

        print("\nExtracted text preview:")
        print("-" * 70)
        print(result['text'][:300])
        if len(result['text']) > 300:
            print("...")
        print("-" * 70)

        return True

    except Exception as e:
        print_error(f"Sample OCR test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_pdf_files():
    """Check for PDF files to process."""
    print_header("PDF Files Check")

    import os
    from dotenv import load_dotenv

    load_dotenv()

    course_dir = os.getenv("COURSE_MATERIALS_DIR", "course_materials/Physics/")
    course_path = Path(course_dir)

    if not course_path.exists():
        print_warning(f"Course materials directory not found: {course_path}")
        print_info("Create the directory and add PDF files to process")
        return False

    pdf_files = list(course_path.glob("*.pdf"))

    if not pdf_files:
        print_warning(f"No PDF files found in {course_path}")
        print_info("Add PDF files to process")
        return False

    print_success(f"Found {len(pdf_files)} PDF files")

    # Show first few files
    print("\nFiles to process:")
    for i, pdf_file in enumerate(pdf_files[:5]):
        size_mb = pdf_file.stat().st_size / 1024 / 1024
        print_info(f"  {pdf_file.name} ({size_mb:.1f}MB)")

    if len(pdf_files) > 5:
        print_info(f"  ... and {len(pdf_files) - 5} more")

    return True


def main():
    """Run all tests."""
    print_header("DeepSeek-OCR A100 Setup Verification")
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    results = {}

    # Run tests
    results["Python Version"] = test_python_version()
    results["PyTorch & CUDA"] = test_pytorch()
    results["Transformers"] = test_transformers()
    results["Flash Attention"] = test_flash_attention()
    results["Other Dependencies"] = test_other_dependencies()
    results["Environment"] = test_environment()

    # Only test model loading if basics pass
    if results["PyTorch & CUDA"] and results["Transformers"]:
        results["Model Loading"] = test_model_loading()

        # Only test OCR if model loads
        if results["Model Loading"]:
            results["Sample OCR"] = test_sample_ocr()

    results["PDF Files"] = test_pdf_files()

    # Summary
    print_header("Test Summary")

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for test_name, passed_status in results.items():
        status_icon = "[PASS]" if passed_status else "[FAIL]"
        status_color = Colors.GREEN if passed_status else Colors.RED
        print(f"{status_color}{status_icon}{Colors.END} {test_name}")

    print(f"\n{Colors.BOLD}Results: {passed}/{total} tests passed{Colors.END}\n")

    if passed == total:
        print_success("All tests passed! Ready to process PDFs.")
        print("\nNext steps:")
        print("  1. Test single PDF:")
        print('     python deepseek_ocr.py "course_materials/Physics/Chapter 1.pdf" 0')
        print("\n  2. Process all PDFs:")
        print('     python ingestion_deepseek.py --folder course_materials/Physics/')

    else:
        print_warning(f"{total - passed} test(s) failed.")
        print("\nReview the errors above and:")
        print("  1. Install missing dependencies: pip install -r requirements_deepseek.txt")
        print("  2. Configure .env file (see DEEPSEEK_SETUP.md)")
        print("  3. Verify CUDA GPU is available")

    print()


if __name__ == "__main__":
    main()
