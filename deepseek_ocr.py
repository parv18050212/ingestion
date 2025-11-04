#!/usr/bin/env python3
"""
DeepSeek-OCR Integration Module
Optimized for RTX 4050 6GB VRAM
Replaces Vision API + Mathpix with pure DeepSeek-OCR solution
"""

import os
import io
import gc
import re
import sys
import logging
import tempfile
import contextlib
from typing import Dict, List, Optional, Union
from pathlib import Path

import torch
from PIL import Image
import fitz  # PyMuPDF

# Configure logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


@contextlib.contextmanager
def suppress_stdout_stderr():
    """
    Context manager to suppress stdout and stderr.
    Prevents BrokenPipeError when DeepSeek's text streamer tries to print.
    """
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        try:
            sys.stdout = devnull
            sys.stderr = devnull
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr


def strip_grounding_tags(text: str) -> str:
    """
    Remove DeepSeek-OCR grounding tags from text.

    DeepSeek-OCR outputs grounding information with content type tags
    like <|ref|>equation<|/ref|> and bounding box coordinates like
    <|det|>[[x1,y1,x2,y2]]<|/det|>. While useful for location tracking,
    these tags pollute embeddings and hurt RAG retrieval quality.

    Args:
        text: Raw text output from DeepSeek-OCR

    Returns:
        Clean text with grounding tags removed
    """
    # Remove content type tags: <|ref|>...<|/ref|>
    text = re.sub(r'<\|ref\|>.*?<\|/ref\|>', '', text)

    # Remove bounding box tags: <|det|>[[...]]<|/det|>
    text = re.sub(r'<\|det\|>\[\[.*?\]\]<\|/det\|>', '', text)

    # Clean up multiple consecutive newlines (preserve double newlines for paragraphs)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


class DeepSeekOCRProcessor:
    """
    DeepSeek-OCR processor optimized for A100-80GB GPU.
    Uses Gundam mode (recommended) with dynamic tiling for superior accuracy.
    """

    # Configuration for A100-80GB GPU - Gundam Mode (Recommended)
    DEFAULT_CONFIG = {
        "model_name": "deepseek-ai/DeepSeek-OCR",
        "base_size": 1024,  # Global view resolution (1024×1024)
        "image_size": 640,  # Tile resolution (640×640 per crop)
        "crop_mode": True,  # Enable dynamic tiling (Gundam mode)
        "min_crops": 2,  # Minimum number of tiles
        "max_crops": 9,  # Maximum tiles (9 for 80GB VRAM, 6 for 40GB)
        "torch_dtype": "bfloat16",  # Use bfloat16 for speed and accuracy
        "device_map": "auto",  # Auto device mapping
        "low_cpu_mem_usage": True,  # Required when using device_map="auto"
        "trust_remote_code": True,
    }

    PROMPT_TEMPLATES = {
        "document_markdown": "Convert this document image to markdown format with LaTeX formulas.",
        "document_latex": "Extract all text and formulas in LaTeX format.",
        "math_focus": "Focus on accurately recognizing mathematical formulas and equations.",
        "table_focus": "Focus on preserving table structure and formatting.",
    } 

    def __init__(
        self,
        model_name: str = None,
        base_size: int = None,
        image_size: int = None,
        crop_mode: bool = None,
        max_crops: int = None,
        device: str = None,
        quantize: bool = False,
        quantize_bits: int = 8,
    ):
        """
        Initialize DeepSeek-OCR processor.

        Args:
            model_name: HuggingFace model name (default: deepseek-ai/DeepSeek-OCR)
            base_size: Global view size - 1024 for Gundam mode
            image_size: Tile size - 640 for Gundam mode (if None, same as base_size)
            crop_mode: Enable dynamic tiling (True for Gundam mode)
            max_crops: Maximum number of tiles (9 for 80GB, 6 for 40GB, 4 for 24GB)
            device: Device to use ('cuda', 'cpu', or None for auto)
            quantize: Whether to use quantization (8-bit or 4-bit)
            quantize_bits: Quantization bits (8 or 4)
        """
        self.config = self.DEFAULT_CONFIG.copy()

        if model_name:
            self.config["model_name"] = model_name
        if base_size:
            self.config["base_size"] = base_size
        if image_size:
            self.config["image_size"] = image_size
        elif base_size and crop_mode is False:
            # Native resolution modes: image_size = base_size
            self.config["image_size"] = base_size
        if crop_mode is not None:
            self.config["crop_mode"] = crop_mode
        if max_crops:
            self.config["max_crops"] = max_crops

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.quantize = quantize
        self.quantize_bits = quantize_bits

        self.model = None
        self.processor = None
        self.tokenizer = None

        log.info(f"Initializing DeepSeek-OCR with config: {self.config}")
        log.info(f"Device: {self.device}, Quantize: {quantize} ({quantize_bits}-bit)")

        self._load_model()

    def _load_model(self):
        """Load DeepSeek-OCR model and tokenizer."""
        try:
            from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

            log.info(f"Loading model: {self.config['model_name']}")
            log.info("This may take a few minutes on first run (downloading ~7GB)...")

            # Prepare quantization config if enabled
            quantization_config = None
            if self.quantize:
                log.info(f"Using {self.quantize_bits}-bit quantization")
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=(self.quantize_bits == 8),
                    load_in_4bit=(self.quantize_bits == 4),
                    bnb_4bit_compute_dtype=torch.bfloat16 if self.quantize_bits == 4 else None,
                )

            # Load tokenizer (processor not needed - infer() handles images)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config["model_name"],
                trust_remote_code=self.config["trust_remote_code"],
            )

            # Load model with appropriate settings
            model_kwargs = {
                "trust_remote_code": self.config["trust_remote_code"],
                "low_cpu_mem_usage": self.config["low_cpu_mem_usage"],
            }

            if quantization_config:
                model_kwargs["quantization_config"] = quantization_config
                model_kwargs["device_map"] = self.config["device_map"]
            else:
                # Use bfloat16 for non-quantized models
                model_kwargs["torch_dtype"] = torch.bfloat16
                model_kwargs["device_map"] = self.config["device_map"]

            self.model = AutoModel.from_pretrained(
                self.config["model_name"],
                **model_kwargs
            )

            # Set to eval mode
            self.model.eval()

            # Get VRAM usage
            if torch.cuda.is_available():
                vram_allocated = torch.cuda.memory_allocated() / 1024**3
                vram_reserved = torch.cuda.memory_reserved() / 1024**3
                log.info(f"VRAM allocated: {vram_allocated:.2f}GB, reserved: {vram_reserved:.2f}GB")

            log.info("Model loaded successfully!")

        except ImportError as e:
            log.error(f"Failed to import required packages: {e}")
            log.error("Install with: pip install transformers accelerate bitsandbytes flash-attn")
            raise
        except Exception as e:
            log.error(f"Failed to load model: {e}")
            raise

    def process_image(
        self,
        image_input: Union[str, Path, Image.Image, bytes],
        prompt_type: str = "document_markdown",
        custom_prompt: str = None,
        max_new_tokens: int = 4096,
    ) -> Dict:
        """
        Process a single image with DeepSeek-OCR.

        Args:
            image_input: Path to image, PIL Image, or image bytes
            prompt_type: Type of prompt to use (see PROMPT_TEMPLATES)
            custom_prompt: Custom prompt (overrides prompt_type)
            max_new_tokens: Maximum tokens to generate

        Returns:
            Dict with 'text', 'format', 'metadata'
        """
        try:
            # Load image
            if isinstance(image_input, (str, Path)):
                image = Image.open(image_input).convert('RGB')
            elif isinstance(image_input, bytes):
                image = Image.open(io.BytesIO(image_input)).convert('RGB')
            elif isinstance(image_input, Image.Image):
                image = image_input.convert('RGB')
            else:
                raise ValueError(f"Unsupported image input type: {type(image_input)}")

            # Prepare prompt (use DeepSeek-OCR official format)
            base_prompt = custom_prompt or self.PROMPT_TEMPLATES.get(prompt_type, self.PROMPT_TEMPLATES["document_markdown"])

            # Format with DeepSeek-OCR special tokens
            official_prompt = f"<image>\n<|grounding|>{base_prompt}"

            # Use DeepSeek-OCR's official infer() method
            # This handles image processing, resizing, cropping internally
            # Note: infer() requires a file path, not PIL Image object
            with tempfile.TemporaryDirectory() as temp_dir:
                # Save PIL Image to temporary file (infer() expects file path)
                temp_image_path = os.path.join(temp_dir, "input_image.png")
                image.save(temp_image_path, format='PNG')

                # Suppress stdout/stderr to prevent BrokenPipeError from text streamer
                with suppress_stdout_stderr():
                    result = self.model.infer(
                        self.tokenizer,
                        prompt=official_prompt,
                        image_file=temp_image_path,  # Must be file path string
                        output_path=temp_dir,  # Temporary directory (required even with save_results=False)
                        base_size=self.config['base_size'],  # 1024 for Gundam
                        image_size=self.config['image_size'],  # 640 for Gundam
                        crop_mode=self.config['crop_mode'],  # True for Gundam
                        save_results=False,  # Don't save files
                        test_compress=False  # Don't test compression
                    )

            # Extract generated text from result
            if isinstance(result, dict):
                generated_text = result.get('text', result.get('content', str(result)))
            elif isinstance(result, str):
                generated_text = result
            else:
                generated_text = str(result)

            # Strip grounding tags (content type and bounding boxes) for clean RAG embeddings
            generated_text = strip_grounding_tags(generated_text)

            # Determine format
            has_latex = any(marker in generated_text for marker in ['$$', '\\[', '\\(', '\\frac', '\\int', '\\sum'])
            format_type = 'markdown_latex' if has_latex else 'markdown'

            # Clear GPU cache
            self._clear_cache()

            return {
                'text': generated_text,
                'format': format_type,
                'metadata': {
                    'model': self.config['model_name'],
                    'base_size': self.config['base_size'],
                    'prompt_type': prompt_type,
                    'has_latex': has_latex,
                }
            }

        except Exception as e:
            log.error(f"Failed to process image: {e}")
            raise

    def process_pdf_page(
        self,
        pdf_path: Union[str, Path],
        page_num: int,
        dpi: int = 144,
        prompt_type: str = "document_markdown",
    ) -> Dict:
        """
        Process a single PDF page.

        Args:
            pdf_path: Path to PDF file
            page_num: Page number (0-indexed)
            dpi: DPI for rendering (144 = 2x default 72)
            prompt_type: Type of prompt to use

        Returns:
            Dict with 'text', 'format', 'page_number', 'metadata'
        """
        try:
            # Open PDF
            doc = fitz.open(pdf_path)

            if page_num >= len(doc):
                raise ValueError(f"Page {page_num} out of range (PDF has {len(doc)} pages)")

            # Get page
            page = doc[page_num]

            # Render page to image
            zoom = dpi / 72  # 72 is default DPI
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, alpha=False)

            # Convert to PIL Image
            img_data = pix.tobytes("png")
            image = Image.open(io.BytesIO(img_data))

            doc.close()

            # Process image
            result = self.process_image(image, prompt_type=prompt_type)

            # Add page number
            result['page_number'] = page_num + 1  # 1-indexed for display
            result['metadata']['pdf_path'] = str(pdf_path)
            result['metadata']['dpi'] = dpi

            return result

        except Exception as e:
            log.error(f"Failed to process PDF page {page_num}: {e}")
            raise

    def batch_process_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Union[str, Path] = None,
        dpi: int = 144,
        prompt_type: str = "document_markdown",
        start_page: int = 0,
        end_page: int = None,
    ) -> List[Dict]:
        """
        Process multiple pages from a PDF.

        Args:
            pdf_path: Path to PDF file
            output_dir: Optional directory to save per-page results
            dpi: DPI for rendering
            prompt_type: Type of prompt to use
            start_page: Starting page (0-indexed)
            end_page: Ending page (exclusive, None = all pages)

        Returns:
            List of results for each page
        """
        try:
            pdf_path = Path(pdf_path)

            # Get total pages
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            doc.close()

            if end_page is None:
                end_page = total_pages
            end_page = min(end_page, total_pages)

            log.info(f"Processing {pdf_path.name}: pages {start_page+1} to {end_page}")
            log.info(f"Total pages to process: {end_page - start_page}")

            results = []

            for page_num in range(start_page, end_page):
                log.info(f"Processing page {page_num + 1}/{total_pages}...")

                try:
                    result = self.process_pdf_page(
                        pdf_path,
                        page_num,
                        dpi=dpi,
                        prompt_type=prompt_type
                    )
                    results.append(result)

                    # Save individual page result if output_dir provided
                    if output_dir:
                        output_dir = Path(output_dir)
                        output_dir.mkdir(parents=True, exist_ok=True)

                        page_file = output_dir / f"{pdf_path.stem}_page_{page_num + 1}.md"
                        with open(page_file, 'w', encoding='utf-8') as f:
                            f.write(result['text'])

                        log.info(f"Saved to {page_file}")

                except Exception as e:
                    log.error(f"Failed to process page {page_num + 1}: {e}")
                    results.append({
                        'text': '',
                        'format': 'error',
                        'page_number': page_num + 1,
                        'error': str(e),
                        'metadata': {}
                    })

            log.info(f"Completed processing {len(results)} pages")
            return results

        except Exception as e:
            log.error(f"Failed to batch process PDF: {e}")
            raise

    def _resize_image(self, image: Image.Image, target_size: int) -> Image.Image:
        """
        Resize image to target size while maintaining aspect ratio.

        Args:
            image: PIL Image
            target_size: Target size for shorter side

        Returns:
            Resized PIL Image
        """
        width, height = image.size

        # Calculate new dimensions
        if width < height:
            new_width = target_size
            new_height = int(height * (target_size / width))
        else:
            new_height = target_size
            new_width = int(width * (target_size / height))

        # Resize
        resized = image.resize((new_width, new_height), Image.LANCZOS)
        return resized

    def _clear_cache(self):
        """Clear GPU cache to free memory."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def get_vram_usage(self) -> Dict:
        """Get current VRAM usage statistics."""
        if not torch.cuda.is_available():
            return {"available": False}

        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3

        return {
            "available": True,
            "allocated_gb": allocated,
            "reserved_gb": reserved,
            "total_gb": total,
            "free_gb": total - allocated,
        }


def create_processor(
    model_name: str = "deepseek-ai/DeepSeek-OCR",
    vram_gb: int = 80,
    quantize: bool = False,
) -> DeepSeekOCRProcessor:
    """
    Factory function to create DeepSeek-OCR processor with optimal settings.

    Args:
        model_name: HuggingFace model name
        vram_gb: Available VRAM in GB (6/8/24/40/80)
        quantize: Whether to use quantization (not needed for 40GB+)

    Returns:
        Configured DeepSeekOCRProcessor
    """
    # Determine optimal settings based on VRAM
    if vram_gb <= 6:
        # Low VRAM: Use Tiny mode (native resolution)
        base_size = 512
        image_size = 512
        crop_mode = False
        max_crops = None
        log.info("Using Tiny mode (512×512) for 6GB VRAM")
        quantize_bits = 8 if quantize else 8

    elif vram_gb <= 8:
        # 8GB: Use Small mode (native resolution)
        base_size = 640
        image_size = 640
        crop_mode = False
        max_crops = None
        log.info("Using Small mode (640×640) for 8GB VRAM")
        quantize_bits = 8 if quantize else None

    elif vram_gb <= 24:
        # 24GB: Use Gundam mode with 4 crops (conservative)
        base_size = 1024
        image_size = 640
        crop_mode = True
        max_crops = 4
        log.info(f"Using Gundam mode (max 4 crops) for {vram_gb}GB VRAM")
        quantize = False
        quantize_bits = None

    elif vram_gb <= 40:
        # A100-40GB: Use Gundam mode with 6 crops (standard)
        base_size = 1024
        image_size = 640
        crop_mode = True
        max_crops = 6
        log.info(f"Using Gundam mode (max 6 crops) for {vram_gb}GB VRAM - Recommended")
        quantize = False
        quantize_bits = None

    else:
        # A100-80GB: Use Gundam mode with 9 crops (maximum quality)
        base_size = 1024
        image_size = 640
        crop_mode = True
        max_crops = 9
        log.info(f"Using Gundam mode (max 9 crops) for {vram_gb}GB VRAM - Maximum Quality")
        quantize = False
        quantize_bits = None

    return DeepSeekOCRProcessor(
        model_name=model_name,
        base_size=base_size,
        image_size=image_size,
        crop_mode=crop_mode,
        max_crops=max_crops,
        quantize=quantize,
        quantize_bits=quantize_bits,
    )


if __name__ == "__main__":
    """
    Simple test script
    Usage: python deepseek_ocr.py <pdf_path> [page_num]
    """
    import sys

    if len(sys.argv) < 2:
        print("Usage: python deepseek_ocr.py <pdf_path> [page_num]")
        print("\nExample:")
        print('  python deepseek_ocr.py "course_materials/Physics/Chapter 1.pdf" 0')
        sys.exit(1)

    pdf_path = sys.argv[1]
    page_num = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    # Create processor optimized for A100-80GB GPU (Gundam mode with 9 crops)
    processor = create_processor(vram_gb=80, quantize=False)

    # Show VRAM usage
    vram = processor.get_vram_usage()
    if vram["available"]:
        print(f"\nVRAM Usage:")
        print(f"  Allocated: {vram['allocated_gb']:.2f}GB / {vram['total_gb']:.2f}GB")
        print(f"  Free: {vram['free_gb']:.2f}GB\n")

    # Process single page
    print(f"Processing page {page_num + 1} from {pdf_path}...")
    result = processor.process_pdf_page(pdf_path, page_num)

    print("\n" + "="*70)
    print(f"PAGE {result['page_number']} RESULT")
    print("="*70)
    print(f"Format: {result['format']}")
    print(f"Has LaTeX: {result['metadata']['has_latex']}")
    print("\nContent:")
    print(result['text'])
    print("="*70)
