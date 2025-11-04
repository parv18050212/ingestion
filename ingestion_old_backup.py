#!/usr/bin/env python3
"""
Ingest pipeline (patched):
- Vision async OCR (GCS input/output) using ADC
- Selective Mathpix extraction for math-heavy pages
- Render PDF pages with PyMuPDF (no poppler)
- Gemini embeddings (genai.embed_content)
- Upsert into Supabase (embedding -> pgvector column via plain list)
- Avoid duplicate uploads, move processed files to processed/ directory
- Timeout on Vision operation polling
"""

import os
import re
import time
import json
import base64
import hashlib
from typing import List, Dict
from dotenv import load_dotenv
from supabase import create_client, Client
import google.generativeai as genai

# LangChain text splitter (modular package)
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Google clients (ADC-aware)
from google.cloud import storage, vision_v1
from google.api_core.operation import Operation

# PyMuPDF for rendering PDF pages to images
import fitz  # pymupdf

# Image preprocessing
from PIL import Image, ImageEnhance, ImageFilter
import io
try:
    import cv2
    import numpy as np
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False
    print("⚠️ OpenCV not available. Advanced preprocessing disabled.")

# HTTP for Mathpix
import requests
import math
import re
from spellchecker import SpellChecker
from rapidfuzz.distance import Levenshtein

# ----------------------------
# Load env
# ----------------------------
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/embedding-001")

GCP_PROJECT = os.getenv("GCP_PROJECT")
GCS_INPUT_BUCKET = os.getenv("GCS_INPUT_BUCKET")
GCS_OUTPUT_PREFIX = os.getenv("GCS_OUTPUT_PREFIX", "vision-output/")

COURSE_MATERIALS_DIR = os.getenv("COURSE_MATERIALS_DIR", "course_materials/Physics/")
PROCESSED_DIR = os.getenv("PROCESSED_DIR", os.path.join(COURSE_MATERIALS_DIR, "processed"))

MATHPIX_APP_ID = os.getenv("MATHPIX_APP_ID")
MATHPIX_APP_KEY = os.getenv("MATHPIX_APP_KEY")
MATHPIX_BASE_URL = os.getenv("MATHPIX_BASE_URL", "https://api.mathpix.com")

# tuning
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "10"))
POLL_INTERVAL = float(os.getenv("POLL_INTERVAL", "5"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "5"))
RETRY_BACKOFF_BASE = float(os.getenv("RETRY_BACKOFF_BASE", "1.5"))
MATH_DETECTOR_THRESHOLD = int(os.getenv("MATH_DETECTOR_THRESHOLD", "6"))
VISION_TIMEOUT_SECONDS = int(os.getenv("VISION_TIMEOUT_SECONDS", str(60 * 8)))  # default 8 minutes

# OCR Enhancement settings
OCR_QUALITY_THRESHOLD = float(os.getenv("OCR_QUALITY_THRESHOLD", "0.65"))
ENABLE_ADVANCED_PREPROCESSING = os.getenv("ENABLE_ADVANCED_PREPROCESSING", "true").lower() == "true"
MATHPIX_STRATEGY = os.getenv("MATHPIX_STRATEGY", "smart")  # always|smart|minimal
ENABLE_POST_PROCESSING = os.getenv("ENABLE_POST_PROCESSING", "true").lower() == "true"
IMAGE_PREPROCESSING_ZOOM = float(os.getenv("IMAGE_PREPROCESSING_ZOOM", "2.0"))

# Validate required env vars
if not all([SUPABASE_URL, SUPABASE_SERVICE_KEY, GOOGLE_API_KEY, GCP_PROJECT, GCS_INPUT_BUCKET, MATHPIX_APP_ID, MATHPIX_APP_KEY]):
    raise RuntimeError("Missing required env vars. See script header.")

# Ensure processed dir exists
os.makedirs(PROCESSED_DIR, exist_ok=True)

# Init clients
supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
genai.configure(api_key=GOOGLE_API_KEY)
storage_client = storage.Client(project=GCP_PROJECT)
vision_client = vision_v1.ImageAnnotatorClient()

# ----------------------------
# Helpers
# ----------------------------
def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

def retry_backoff(fn, *args, max_retries=MAX_RETRIES, base=RETRY_BACKOFF_BASE, **kwargs):
    """
    Simple exponential backoff. fn should be a callable with no args (or use lambda).
    """
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            last_exc = e
            if attempt == max_retries:
                raise
            sleep = base ** attempt
            print(f"   ⚠️ Attempt {attempt} failed: {e}. Retrying in {sleep:.1f}s...")
            time.sleep(sleep)
    raise last_exc


spell = SpellChecker(language="en")

# tokens to ignore when spellchecking (numbers, single letters, latex markers)
IGNORE_RE = re.compile(r'^\d+$|^[A-Za-z]$|^\[\[MATHPIX_LATEX\]\]$|^\[\[\/MATHPIX_LATEX\]\]$')

MATH_TOKEN_RE = re.compile(r'\\[A-Za-z]+|∑|∫|√|frac|\\frac|=|≤|≥|\^|_|\\pi|\\theta|\\alpha|\\int|\\sum|\\sin|\\cos|\\tan')

def avg_confidence_from_vision_json(resp: dict) -> float:
    """
    Walks Vision response to compute average symbol/word confidence if present.
    Returns -1.0 if not available.
    """
    confidences = []
    for r in resp.get("responses", []):
        # try pages -> blocks -> paragraphs -> words -> symbols
        fta = r.get("fullTextAnnotation", {})
        pages = fta.get("pages", [])
        if pages:
            for p in pages:
                for block in p.get("blocks", []):
                    for paragraph in block.get("paragraphs", []):
                        for word in paragraph.get("words", []):
                            # word may have confidence via symbols; average symbol confidence
                            syms = word.get("symbols", [])
                            sym_confs = [s.get("confidence") for s in syms if s.get("confidence") is not None]
                            if sym_confs:
                                confidences.extend(sym_confs)
                        # also paragraph/word may have 'confidence' (older formats)
        # fallback: some responses include textAnnotations with no confidences
    if not confidences:
        return -1.0
    return float(sum(confidences)) / len(confidences)


def spelling_ratio(text: str) -> float:
    """
    Fraction of words recognized by spellchecker (ignores numbers/single letters/latex markers).
    """
    words = re.findall(r"[A-Za-z0-9\[\]\\]+", text)
    if not words:
        return 0.0
    check_words = [w for w in words if not IGNORE_RE.match(w)]
    if not check_words:
        return 1.0
    miss = spell.unknown([w.lower() for w in check_words])
    recognized = len(check_words) - len(miss)
    return recognized / len(check_words)


def math_token_density(text: str) -> float:
    tokens = MATH_TOKEN_RE.findall(text or "")
    words = re.findall(r"\w+", text or "")
    denom = max(1, len(words))
    return len(tokens) / denom


def vision_vs_mathpix_similarity(vision_text: str, mathpix_text: str) -> float:
    """
    Returns normalized similarity [0..1] where 1 means identical; uses Levenshtein ratio.
    """
    if not vision_text or not mathpix_text:
        return 0.0
    # use rapidfuzz ratio normalized to [0..1]
    # but Levenshtein.normalized_distance gives 0..1 distance
    dist = Levenshtein.normalized_similarity(vision_text, mathpix_text)  # 0..100 maybe depending lib
    # rapidfuzz returns 0..100; convert to 0..1
    return float(dist) / 100.0

def compute_ocr_quality(vision_resp: dict, page_text: str, mathpix_text: str = None) -> Dict:
    """
    Returns a dict with individual signals and a combined score 0..1.
    Weights are tunable.
    """
    # weights
    W_CONF = 0.4
    W_SPELL = 0.35
    W_MATH = 0.15
    W_SIM = 0.10

    # signal: confidence (scale 0..1)
    conf = avg_confidence_from_vision_json(vision_resp)
    conf_signal = conf if conf >= 0 else 0.5  # if not available, neutral 0.5

    # spelling
    spell_r = spelling_ratio(page_text)

    # math density (high math density means rely more on Mathpix)
    math_density = math_token_density(page_text)

    # similarity
    sim = 0.0
    if mathpix_text:
        sim = vision_vs_mathpix_similarity(page_text, mathpix_text)

    # If math_density high and mathpix exists, boost similarity weight
    if math_density > 0.05 and mathpix_text:
        # reweight: favor sim
        W_CONF2 = 0.25
        W_SPELL2 = 0.2
        W_MATH2 = 0.05
        W_SIM2 = 0.5
        score = W_CONF2 * conf_signal + W_SPELL2 * spell_r + W_MATH2 * (1 - math_density) + W_SIM2 * sim
    else:
        score = W_CONF * conf_signal + W_SPELL * spell_r + W_MATH * (1 - math_density) + W_SIM * sim

    # clamp
    score = max(0.0, min(1.0, score))
    return {
        "confidence": conf_signal,
        "spelling_ratio": spell_r,
        "math_density": math_density,
        "vision_mathpix_similarity": sim,
        "ocr_quality_score": score
    }

def decide_ocr_strategy(vision_text: str, vision_resp: dict, page_num: int, mathpix_text: str = None) -> Dict:
    """
    Decide OCR strategy based on quality analysis.

    Returns dict with:
        - should_call_mathpix: bool
        - reason: str (explanation)
        - use_mathpix_result: bool (if mathpix already called, should we use it?)
        - quality_metrics: dict
    """
    # Compute quality metrics
    quality = compute_ocr_quality(vision_resp, vision_text, mathpix_text)
    quality_score = quality["ocr_quality_score"]
    math_density = quality["math_density"]

    decision = {
        "should_call_mathpix": False,
        "reason": "",
        "use_mathpix_result": False,
        "quality_metrics": quality
    }

    # Strategy: always (always call Mathpix)
    if MATHPIX_STRATEGY == "always":
        decision["should_call_mathpix"] = True
        decision["reason"] = "Strategy: always use Mathpix"
        return decision

    # Strategy: minimal (only high math density AND low quality)
    if MATHPIX_STRATEGY == "minimal":
        if math_density > 0.1 and quality_score < OCR_QUALITY_THRESHOLD:
            decision["should_call_mathpix"] = True
            decision["reason"] = f"Minimal strategy: high math density ({math_density:.2f}) + low quality ({quality_score:.2f})"
        else:
            decision["reason"] = f"Minimal strategy: quality acceptable ({quality_score:.2f})"
        return decision

    # Strategy: smart (default - balanced approach)
    # Decision tree:
    # 1. High quality (≥0.75): use Vision
    if quality_score >= 0.75:
        decision["reason"] = f"High quality Vision result ({quality_score:.2f})"
        return decision

    # 2. Very low quality (<threshold): always call Mathpix
    if quality_score < OCR_QUALITY_THRESHOLD:
        decision["should_call_mathpix"] = True
        decision["reason"] = f"Low quality Vision result ({quality_score:.2f} < {OCR_QUALITY_THRESHOLD})"
        return decision

    # 3. Moderate quality (0.65-0.75) + math content: call Mathpix to compare
    if quality_score >= OCR_QUALITY_THRESHOLD and quality_score < 0.75:
        if math_density > 0.05:
            decision["should_call_mathpix"] = True
            decision["reason"] = f"Moderate quality ({quality_score:.2f}) with math content ({math_density:.2f})"
        else:
            decision["reason"] = f"Moderate quality ({quality_score:.2f}) but low math density ({math_density:.2f})"
        return decision

    decision["reason"] = f"Default: use Vision (quality={quality_score:.2f}, math={math_density:.2f})"
    return decision

def merge_ocr_results(vision_text: str, vision_resp: dict, mathpix_result: dict, decision: Dict) -> Dict:
    """
    Intelligently merge or choose between Vision and Mathpix results.

    Returns dict with:
        - final_text: str (the text to use)
        - source: str ('vision', 'mathpix', or 'hybrid')
        - quality_metrics: dict
        - decision_reason: str
    """
    quality = decision["quality_metrics"]
    math_density = quality["math_density"]

    # If no Mathpix result, use Vision
    if not mathpix_result or not mathpix_result.get("text"):
        return {
            "final_text": vision_text,
            "source": "vision",
            "quality_metrics": quality,
            "decision_reason": decision["reason"]
        }

    mathpix_text = mathpix_result.get("text", "")

    # If Vision quality is very high and math density is low, prefer Vision
    if quality["ocr_quality_score"] >= 0.80 and math_density < 0.05:
        return {
            "final_text": vision_text,
            "source": "vision",
            "quality_metrics": quality,
            "decision_reason": f"High Vision quality ({quality['ocr_quality_score']:.2f}), low math content"
        }

    # If high math density, prefer Mathpix
    if math_density > 0.1:
        # Use Mathpix for math-heavy content
        return {
            "final_text": mathpix_text,
            "source": "mathpix",
            "quality_metrics": quality,
            "decision_reason": f"High math density ({math_density:.2f}), using Mathpix"
        }

    # Moderate case: compare similarity and quality
    similarity = quality.get("vision_mathpix_similarity", 0.0)

    # If results are very similar (>80% match), use Vision (cheaper)
    if similarity > 0.80:
        return {
            "final_text": vision_text,
            "source": "vision",
            "quality_metrics": quality,
            "decision_reason": f"High similarity ({similarity:.2f}), using Vision"
        }

    # If Vision quality is poor, use Mathpix
    if quality["ocr_quality_score"] < OCR_QUALITY_THRESHOLD:
        return {
            "final_text": mathpix_text,
            "source": "mathpix",
            "quality_metrics": quality,
            "decision_reason": f"Low Vision quality ({quality['ocr_quality_score']:.2f}), using Mathpix"
        }

    # Default: use Vision for prose, but include Mathpix LaTeX if available
    # This hybrid approach preserves both
    final_text = vision_text
    if mathpix_result.get("latex"):
        final_text = vision_text + "\n\n" + f"[[MATHPIX_LATEX]]\n{mathpix_result['latex']}\n[[/MATHPIX_LATEX]]"

    return {
        "final_text": final_text,
        "source": "hybrid",
        "quality_metrics": quality,
        "decision_reason": f"Hybrid: Vision for text + Mathpix LaTeX (quality={quality['ocr_quality_score']:.2f})"
    }

# ----------------------------
# Image Preprocessing
# ----------------------------
def preprocess_image(image_bytes: bytes, mode: str = 'auto', for_math: bool = False) -> bytes:
    """
    Preprocess image bytes to enhance OCR quality.

    Args:
        image_bytes: Input image as bytes (PNG, JPEG, etc.)
        mode: 'basic' (PIL only), 'advanced' (OpenCV), 'auto' (uses advanced if available)
        for_math: If True, optimize preprocessing for mathematical content

    Returns:
        Preprocessed image as PNG bytes
    """
    # Determine actual mode
    if mode == 'auto':
        mode = 'advanced' if (HAS_OPENCV and ENABLE_ADVANCED_PREPROCESSING) else 'basic'

    if mode == 'basic':
        return _preprocess_basic(image_bytes, for_math)
    elif mode == 'advanced' and HAS_OPENCV:
        return _preprocess_advanced(image_bytes, for_math)
    else:
        # Fallback to basic if advanced requested but not available
        return _preprocess_basic(image_bytes, for_math)

def _preprocess_basic(image_bytes: bytes, for_math: bool = False) -> bytes:
    """Basic preprocessing using PIL: contrast, brightness, sharpness."""
    img = Image.open(io.BytesIO(image_bytes))

    # Convert to RGB if needed
    if img.mode != 'RGB':
        img = img.convert('RGB')

    # Enhance contrast
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.3)  # 30% more contrast

    # Enhance brightness slightly
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(1.1)  # 10% brighter

    # Sharpen for better edge detection
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(1.5 if for_math else 1.3)  # More sharpness for math

    # Optional: slight denoising with filter
    if not for_math:  # Don't blur math symbols
        img = img.filter(ImageFilter.MedianFilter(size=3))

    # Convert back to bytes
    output = io.BytesIO()
    img.save(output, format='PNG', optimize=True)
    return output.getvalue()

def _preprocess_advanced(image_bytes: bytes, for_math: bool = False) -> bytes:
    """Advanced preprocessing using OpenCV: adaptive thresholding, denoising, etc."""
    # Convert bytes to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        # Fallback to basic if decode fails
        return _preprocess_basic(image_bytes, for_math)

    # Convert to grayscale for processing
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply denoising
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)

    # Adaptive thresholding for better text/math separation
    if for_math:
        # For math: use Gaussian adaptive threshold (better for formulas)
        processed = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
    else:
        # For text: use mean adaptive threshold
        processed = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY, 15, 3
        )

    # Morphological operations to clean up
    kernel = np.ones((2, 2), np.uint8)
    processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)

    # Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(processed)

    # Convert back to color (RGB) for consistency
    final = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

    # Encode back to PNG bytes
    success, encoded = cv2.imencode('.png', final)
    if not success:
        return _preprocess_basic(image_bytes, for_math)

    return encoded.tobytes()

# ----------------------------
# GCS & Vision helpers
# ----------------------------
def upload_pdf_to_gcs(local_path: str, bucket_name: str, dest_blob_name: str) -> str:
    """
    Uploads a file to GCS if not already present with same size.
    Returns the gs:// URI.
    """
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(dest_blob_name)
    gs_uri = f"gs://{bucket_name}/{dest_blob_name}"

    try:
        if blob.exists():
            try:
                blob.reload()
                local_size = os.path.getsize(local_path)
                remote_size = blob.size
                if remote_size == local_size:
                    print(f"   → Skipping upload — remote blob exists and size matches: {gs_uri}")
                    return gs_uri
                else:
                    print(f"   → Remote blob exists but size differs (remote={remote_size} local={local_size}), re-uploading.")
            except Exception:
                print("   → Could not verify remote blob size; proceeding to upload.")
    except Exception as e:
        # If exists() fails due to transient errors, retry upload below
        print(f"   → Warning checking remote blob existence: {e}. Proceeding to upload.")

    print(f"   → Uploading {local_path} -> {gs_uri}")
    retry_backoff(lambda: blob.upload_from_filename(local_path))
    return gs_uri

def start_vision_async_for_pdf(input_gs_uri: str, output_gs_prefix: str) -> Operation:
    gcs_source = vision_v1.GcsSource(uri=input_gs_uri)
    input_config = vision_v1.InputConfig(gcs_source=gcs_source, mime_type="application/pdf")
    output_config = vision_v1.OutputConfig(gcs_destination=vision_v1.GcsDestination(uri=output_gs_prefix), batch_size=2)

    # Enhanced feature with language hints
    feature = vision_v1.Feature(type=vision_v1.Feature.Type.DOCUMENT_TEXT_DETECTION)

    # Image context with language hints for better accuracy
    image_context = vision_v1.ImageContext(language_hints=["en"])

    req = vision_v1.AsyncAnnotateFileRequest(
        features=[feature],
        input_config=input_config,
        output_config=output_config,
        image_context=image_context
    )
    print(f"   → Starting Vision async operation for {input_gs_uri} -> {output_gs_prefix}")
    return vision_client.async_batch_annotate_files(requests=[req])

def wait_for_operation(op: Operation, poll_interval: float = POLL_INTERVAL, timeout_seconds: int = VISION_TIMEOUT_SECONDS):
    """
    Polls vision operation until done or timeout. Raises TimeoutError on timeout.
    """
    print("   → Waiting for Vision operation to complete...")
    start = time.time()
    while not op.done():
        elapsed = time.time() - start
        if elapsed > timeout_seconds:
            raise TimeoutError(f"Vision operation did not finish within {timeout_seconds} seconds.")
        print(f"     ... not done (elapsed {int(elapsed)}s). Sleeping {poll_interval}s.")
        time.sleep(poll_interval)
    print("   → Vision operation completed.")
    return op.result()

def list_output_json_objects(bucket_name: str, prefix: str) -> List[str]:
    blobs = list(storage_client.list_blobs(bucket_name, prefix=prefix))
    json_blobs = [b.name for b in blobs if b.name.endswith(".json")]
    print(f"   → Found {len(json_blobs)} JSON output file(s) in gs://{bucket_name}/{prefix}")
    return json_blobs

def download_json_blob(bucket_name: str, blob_name: str) -> dict:
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    content = retry_backoff(lambda: blob.download_as_string())
    return json.loads(content)

def parse_vision_json_to_pages(json_obj: dict) -> List[Dict]:
    """
    Parse Vision API JSON response to extract page texts and full responses.
    Returns list of dicts: [{"text": str, "response": dict}, ...]
    """
    pages_data = []
    responses = json_obj.get("responses", [])
    for resp in responses:
        fta = resp.get("fullTextAnnotation")
        if fta and fta.get("pages"):
            for p in fta.get("pages", []):
                page_buf = []
                for block in p.get("blocks", []):
                    for paragraph in block.get("paragraphs", []):
                        word_texts = []
                        for word in paragraph.get("words", []):
                            symbols = word.get("symbols", [])
                            word_str = "".join([s.get("text", "") for s in symbols])
                            word_texts.append(word_str)
                        if word_texts:
                            page_buf.append(" ".join(word_texts))
                text = "\n".join(page_buf).strip()
                pages_data.append({"text": text, "response": resp})
            continue
        text_annotations = resp.get("textAnnotations")
        if text_annotations and isinstance(text_annotations, list):
            text = text_annotations[0].get("description", "")
            pages_data.append({"text": text, "response": resp})
            continue
        if fta and "text" in fta:
            text = fta["text"]
            pages_data.append({"text": text, "response": resp})
    return [p for p in pages_data if p.get("text") and p["text"].strip()]

# ----------------------------
# Render PDF pages -> PNG bytes using PyMuPDF (no poppler)
# ----------------------------
def render_pdf_pages_to_images(local_pdf_path: str, zoom: float = 2.0) -> List[bytes]:
    """
    Render PDF pages to PNG bytes using PyMuPDF (fitz).
    zoom is approximate scale (2.0 ~ 200%).
    Returns list where index 0 => page 1.
    """
    images_bytes = []
    doc = fitz.open(local_pdf_path)
    mat = fitz.Matrix(zoom, zoom)
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img_bytes = pix.tobytes("png")
        images_bytes.append(img_bytes)
    doc.close()
    return images_bytes

# ----------------------------
# Math detector + Mathpix call
# ----------------------------
MATH_TOKENS_RE = re.compile(
    r'\\[A-Za-z]+|∑|∫|√|frac|\\frac|=|≤|≥|\\pi|\\theta|\\alpha|\^|_|\\int|\\sum|\\lim|\\sin|\\cos|\\tan|\\matrix|\\begin|\\end|[0-9]\s*[=+\-×÷/]'
)

# Additional patterns for physics/math content
PHYSICS_PATTERNS = re.compile(
    r'(?:equation|formula|solve|calculate|prove|derive|theorem|lemma|problem|example)\s*\d+',
    re.IGNORECASE
)

def is_math_heavy(text: str, threshold: int = MATH_DETECTOR_THRESHOLD, image_bytes: bytes = None) -> bool:
    """
    Enhanced math detection with spatial analysis and multiple signals.

    Args:
        text: OCR text to analyze
        threshold: Minimum math token count
        image_bytes: Optional image for visual analysis

    Returns:
        bool: True if page is math-heavy
    """
    if not text:
        return False

    # Signal 1: Math token count
    math_tokens = MATH_TOKENS_RE.findall(text)
    token_score = len(math_tokens)

    # Signal 2: Physics/math keywords
    physics_matches = PHYSICS_PATTERNS.findall(text)
    keyword_score = len(physics_matches) * 2  # Weight keywords higher

    # Signal 3: Ratio of special chars to words
    special_chars = len(re.findall(r'[∑∫√±×÷∂∇≈≠≤≥∞π θ α β γ]', text))
    words = len(re.findall(r'\w+', text))
    special_ratio = special_chars / max(1, words)

    # Signal 4: Presence of centered equations (multiple spaces before/after =)
    centered_equations = len(re.findall(r'\s{3,}[^=]*=\s*[^=]+\s{3,}', text))

    # Signal 5: Image-based detection (if available)
    image_score = 0
    if image_bytes and HAS_OPENCV:
        image_score = detect_math_regions(image_bytes)

    # Combine signals
    total_score = token_score + keyword_score + (special_ratio * 10) + (centered_equations * 3) + image_score

    # Debug logging
    if total_score >= threshold * 0.7:  # Close to threshold
        print(f"      Math detection: tokens={token_score}, keywords={keyword_score}, "
              f"special_ratio={special_ratio:.2f}, equations={centered_equations}, "
              f"image={image_score}, total={total_score:.1f}, threshold={threshold}")

    return total_score >= threshold

def detect_math_regions(image_bytes: bytes) -> float:
    """
    Detect mathematical content in image using visual analysis.

    Returns:
        float: Score representing amount of math content (0-10)
    """
    if not HAS_OPENCV:
        return 0.0

    try:
        # Convert to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return 0.0

        # Look for equation-like patterns
        score = 0.0

        # 1. Detect horizontal lines (often used in fractions, equations)
        edges = cv2.Canny(img, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=30, maxLineGap=10)
        if lines is not None:
            horizontal_lines = sum(1 for line in lines if abs(line[0][1] - line[0][3]) < 5)
            score += min(horizontal_lines * 0.5, 3.0)  # Cap at 3

        # 2. Detect centered content (equations often centered)
        # Find contours and check if they're centered
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            height, width = img.shape
            center_x = width // 2
            centered_contours = 0
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                contour_center = x + w // 2
                # Check if contour is near center and has reasonable size
                if abs(contour_center - center_x) < width * 0.1 and 20 < w < width * 0.6:
                    centered_contours += 1
            score += min(centered_contours * 0.3, 2.0)  # Cap at 2

        # 3. Density of small components (symbols, operators)
        small_contours = sum(1 for c in contours if 5 < cv2.contourArea(c) < 100)
        density = small_contours / max(1, len(contours))
        if density > 0.3:  # High density of small elements suggests math
            score += 2.0

        return min(score, 10.0)  # Cap at 10

    except Exception as e:
        print(f"      ⚠️ Image-based math detection failed: {e}")
        return 0.0

def call_mathpix_image_bytes(image_bytes: bytes, formats=None):
    if formats is None:
        formats = ["text", "latex", "html"]
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    payload = {
        "src": f"data:image/png;base64,{b64}",
        "formats": formats,
        "data_options": {"include_latex": True, "include_mathml": False}
    }
    headers = {
        "app_id": MATHPIX_APP_ID,
        "app_key": MATHPIX_APP_KEY,
        "Content-type": "application/json"
    }
    resp = retry_backoff(lambda: requests.post(f"{MATHPIX_BASE_URL}/v3/text", json=payload, headers=headers, timeout=60))
    resp.raise_for_status()
    return resp.json()

# ----------------------------
# Post-processing & Error Correction
# ----------------------------

# Common OCR error patterns (what_to_find: what_to_replace_with)
OCR_ERROR_PATTERNS = {
    # Common character confusions in context
    r'\brn\b': 'm',  # 'rn' often misread as 'm'
    r'\bvv\b': 'w',  # 'vv' often misread as 'w'
    r'\bl\b(?=\d)': '1',  # 'l' before digits should be '1'
    r'(?<=\d)l\b': '1',  # 'l' after digits should be '1'
    r'\bO(?=\d)': '0',  # 'O' before digits should be '0'
    r'(?<=\d)O\b': '0',  # 'O' after digits should be '0'
}

# Physics/Math vocabulary to add to spell checker
PHYSICS_VOCABULARY = {
    'kinematics', 'dynamics', 'torque', 'momentum', 'kinetic', 'potential',
    'gravitational', 'electromagnetic', 'thermodynamics', 'entropy', 'vector',
    'scalar', 'velocity', 'acceleration', 'displacement', 'wavelength', 'amplitude',
    'frequency', 'quantum', 'photon', 'electron', 'proton', 'neutron', 'nucleus',
    'joule', 'newton', 'watt', 'coulomb', 'farad', 'ohm', 'tesla', 'weber'
}

# Add physics vocabulary to spell checker
for word in PHYSICS_VOCABULARY:
    spell.word_frequency.load_words([word])

def post_process_text(text: str, preserve_math: bool = True) -> str:
    """
    Apply post-processing corrections to OCR text.

    Args:
        text: Raw OCR text
        preserve_math: If True, avoid correcting content inside math markers

    Returns:
        Corrected text
    """
    if not ENABLE_POST_PROCESSING or not text:
        return text

    # Split text into math and non-math sections
    if preserve_math:
        # Find math sections (LaTeX markers)
        math_sections = []
        pattern = r'\[\[MATHPIX_LATEX\]\](.*?)\[\[/MATHPIX_LATEX\]\]'
        for match in re.finditer(pattern, text, re.DOTALL):
            math_sections.append((match.start(), match.end(), match.group(0)))

        # Process non-math sections only
        result = []
        last_idx = 0
        for start, end, math_text in math_sections:
            # Process text before math section
            if start > last_idx:
                non_math = text[last_idx:start]
                result.append(_correct_text_section(non_math))
            # Keep math section unchanged
            result.append(math_text)
            last_idx = end

        # Process remaining text after last math section
        if last_idx < len(text):
            result.append(_correct_text_section(text[last_idx:]))

        return ''.join(result)
    else:
        return _correct_text_section(text)

def _correct_text_section(text: str) -> str:
    """Apply corrections to a non-math text section."""
    if not text.strip():
        return text

    # Apply regex pattern corrections
    corrected = text
    for pattern, replacement in OCR_ERROR_PATTERNS.items():
        corrected = re.sub(pattern, replacement, corrected)

    # Word-level spell checking (conservative)
    words = re.findall(r'\b[A-Za-z]{3,}\b', corrected)  # Only words 3+ chars
    corrections = {}

    for word in words:
        # Skip if all caps (likely acronym), mixed case, or has numbers
        if word.isupper() or not word.islower() or any(c.isdigit() for c in word):
            continue

        # Check if misspelled
        if word.lower() in spell.unknown([word.lower()]):
            # Get correction with high confidence only
            correction = spell.correction(word.lower())
            if correction and correction != word.lower():
                # Only apply if edit distance is small (avoid aggressive changes)
                if Levenshtein.distance(word.lower(), correction) <= 2:
                    corrections[word] = correction

    # Apply corrections (preserve case)
    for wrong, right in corrections.items():
        # Preserve original case pattern
        if wrong[0].isupper():
            right = right.capitalize()
        corrected = re.sub(r'\b' + re.escape(wrong) + r'\b', right, corrected)

    return corrected

# ----------------------------
# Chunking + embedding + Supabase upsert
# ----------------------------
def semantic_chunk_text(text: str, page_number: int) -> List[Dict]:
    chunks = []
    sections = re.split(r'(\n[A-Z][^\n]{0,80}\n)', text)
    for section in sections:
        if not section or not section.strip():
            continue
        paragraphs = [p.strip() for p in section.split("\n\n") if p.strip()]
        for para in paragraphs:
            if len(para) < 50:
                continue
            is_example = para.lower().startswith("example") or "solve" in para.lower()
            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80, length_function=len)
            sub_chunks = splitter.split_text(para)
            for i, sub in enumerate(sub_chunks):
                chunks.append({
                    "content": sub.strip(),
                    "metadata": {"page_number": page_number, "is_example": is_example, "chunk_index": i}
                })
    return chunks

def prepare_records_from_pages(page_texts: List[Dict], filename: str) -> List[Dict]:
    """
    page_texts: list of {
        "page_number": int,
        "text": str,
        "mathpix": optional dict,
        "quality_metrics": dict,
        "source": str,
        "decision_reason": str
    }

    Note: text has already been processed (merged and corrected)
    """
    records = []
    for p in page_texts:
        page_num = p["page_number"]
        text = p["text"]  # Already processed and merged
        mathpix = p.get("mathpix")
        quality_metrics = p.get("quality_metrics", {})
        source = p.get("source", "unknown")
        decision_reason = p.get("decision_reason", "")

        page_chunks = semantic_chunk_text(text, page_number=page_num)
        for c in page_chunks:
            rec = {
                "content": c["content"],
                "embedding": None,
                "metadata": {
                    "class": "11",
                    "subject": "Physics",
                    "chapter": filename.replace(".pdf", ""),
                    "page_number": page_num,
                    "is_example": c["metadata"]["is_example"],
                    "chunk_index": c["metadata"]["chunk_index"],
                    "file": filename,
                    "mathpix": mathpix,
                    # Quality and OCR decision metadata
                    "ocr_source": source,
                    "ocr_quality_score": quality_metrics.get("ocr_quality_score", -1),
                    "math_density": quality_metrics.get("math_density", 0),
                    "spelling_ratio": quality_metrics.get("spelling_ratio", -1),
                    "confidence": quality_metrics.get("confidence", -1),
                    "decision_reason": decision_reason
                }
            }
            records.append(rec)
    return records

def embed_text(chunk: str):
    def _call(text):
        res = genai.embed_content(model=EMBEDDING_MODEL, content=text, task_type="RETRIEVAL_DOCUMENT")
        if isinstance(res, dict):
            if "embedding" in res:
                return res["embedding"]
            if "data" in res and isinstance(res["data"], list) and "embedding" in res["data"][0]:
                return res["data"][0]["embedding"]
        try:
            return res[0]["embedding"]
        except Exception:
            raise RuntimeError(f"Unexpected embedding shape: {type(res)} - {res}")
    return retry_backoff(_call, chunk)

# ----------------------------
# Main PDF processing flow
# ----------------------------
def process_pdf(filename: str):
    local_path = os.path.join(COURSE_MATERIALS_DIR, filename)
    print(f"\n=== Processing {filename} ===")
    stamp = int(time.time())
    dest_blob = f"vision_input/{stamp}_{filename}"
    # Upload (skip if exists)
    input_gs = upload_pdf_to_gcs(local_path, GCS_INPUT_BUCKET, dest_blob)

    # Start Vision async
    unique_prefix = f"{GCS_OUTPUT_PREFIX.rstrip('/')}/{sha1_hex(filename)}/"
    output_gs_prefix = f"gs://{GCS_INPUT_BUCKET}/{unique_prefix}"
    op = start_vision_async_for_pdf(input_gs, output_gs_prefix)

    # Wait with timeout
    wait_for_operation(op, poll_interval=POLL_INTERVAL, timeout_seconds=VISION_TIMEOUT_SECONDS)

    # List & parse JSON outputs
    json_blob_names = list_output_json_objects(GCS_INPUT_BUCKET, unique_prefix)
    page_texts_raw: List[str] = []
    for blob_name in json_blob_names:
        j = download_json_blob(GCS_INPUT_BUCKET, blob_name)
        pages = parse_vision_json_to_pages(j)
        for p in pages:
            page_texts_raw.append(p)

    if not page_texts_raw:
        print("   ⚠️ No OCR text found for this PDF. Skipping.")
        # move file to processed to avoid reattempt? We will still move to processed to avoid infinite reattempts
        try:
            dst = os.path.join(PROCESSED_DIR, filename)
            os.replace(local_path, dst)
            print(f"   → Moved file to processed: {dst}")
        except Exception as e:
            print(f"   → Warning moving file to processed: {e}")
        return

    # Render pages to images using PyMuPDF
    page_images = render_pdf_pages_to_images(local_path)  # list of bytes, index 0 => page1

    # Enhanced OCR pipeline with quality-based decisions
    page_objects = []  # {"page_number": int, "text": str, "mathpix": dict | None, "quality_metrics": dict, "source": str}
    ocr_decisions_log = []  # For monitoring

    for idx, page_data in enumerate(page_texts_raw, start=1):
        # Extract text and response from new parse_vision_json_to_pages format
        vision_text = page_data["text"]
        vision_resp = page_data["response"]
        raw_image_bytes = page_images[idx - 1]

        print(f"   → Processing page {idx}")

        # Step 1: Preprocess image for better OCR (detect if math-heavy first)
        is_math = is_math_heavy(vision_text, image_bytes=raw_image_bytes)
        preprocessed_image = preprocess_image(raw_image_bytes, mode='auto', for_math=is_math)

        # Step 2: Decide OCR strategy based on Vision quality
        decision = decide_ocr_strategy(vision_text, vision_resp, idx)
        print(f"      Decision: {decision['reason']}")

        # Step 3: Call Mathpix if needed
        mathpix_result = None
        if decision["should_call_mathpix"]:
            try:
                print(f"      → Calling Mathpix for page {idx}")
                # Use preprocessed image for Mathpix
                mathpix_result = call_mathpix_image_bytes(preprocessed_image)
            except Exception as e:
                print(f"      ⚠️ Mathpix error: {e}")
                mathpix_result = None

        # Step 4: Merge/choose between Vision and Mathpix results
        if mathpix_result:
            merged = merge_ocr_results(vision_text, vision_resp, mathpix_result, decision)
            final_text = merged["final_text"]
            source = merged["source"]
            quality_metrics = merged["quality_metrics"]
            print(f"      → Using {source} result (quality: {quality_metrics['ocr_quality_score']:.2f})")
        else:
            final_text = vision_text
            source = "vision"
            quality_metrics = decision["quality_metrics"]

        # Step 5: Apply post-processing corrections
        corrected_text = post_process_text(final_text, preserve_math=True)

        # Store page object with all metadata
        page_objects.append({
            "page_number": idx,
            "text": corrected_text,
            "mathpix": mathpix_result,
            "quality_metrics": quality_metrics,
            "source": source,
            "decision_reason": decision["reason"]
        })

        # Log decision for monitoring
        ocr_decisions_log.append({
            "page": idx,
            "source": source,
            "quality": quality_metrics["ocr_quality_score"],
            "math_density": quality_metrics["math_density"],
            "reason": decision["reason"]
        })

    # Print OCR decision summary
    print(f"\n   📊 OCR Decision Summary:")
    print(f"      Vision only: {sum(1 for d in ocr_decisions_log if d['source'] == 'vision')} pages")
    print(f"      Mathpix only: {sum(1 for d in ocr_decisions_log if d['source'] == 'mathpix')} pages")
    print(f"      Hybrid: {sum(1 for d in ocr_decisions_log if d['source'] == 'hybrid')} pages")
    avg_quality = sum(d['quality'] for d in ocr_decisions_log) / len(ocr_decisions_log) if ocr_decisions_log else 0
    print(f"      Average quality score: {avg_quality:.3f}\n")

    # Write detailed OCR decisions to log file for monitoring
    try:
        log_file = os.path.join(PROCESSED_DIR, "ocr_decisions_log.jsonl")
        with open(log_file, 'a', encoding='utf-8') as f:
            log_entry = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "filename": filename,
                "total_pages": len(ocr_decisions_log),
                "strategy": MATHPIX_STRATEGY,
                "quality_threshold": OCR_QUALITY_THRESHOLD,
                "summary": {
                    "vision_only": sum(1 for d in ocr_decisions_log if d['source'] == 'vision'),
                    "mathpix_only": sum(1 for d in ocr_decisions_log if d['source'] == 'mathpix'),
                    "hybrid": sum(1 for d in ocr_decisions_log if d['source'] == 'hybrid'),
                    "avg_quality": avg_quality,
                    "avg_math_density": sum(d['math_density'] for d in ocr_decisions_log) / len(ocr_decisions_log)
                },
                "pages": ocr_decisions_log
            }
            f.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        print(f"   ⚠️ Failed to write OCR log: {e}")

    # Prepare chunk records
    records = prepare_records_from_pages(page_objects, filename)
    print(f"   → Prepared {len(records)} chunk records")

    # Generate embeddings (sequential safe)
    ready = []
    for i, rec in enumerate(records, start=1):
        try:
            rec["embedding"] = embed_text(rec["content"])
            ready.append(rec)
        except Exception as e:
            print(f"   ⚠️ Embedding failed for chunk {i}: {e}")
        if i % 50 == 0 or i == len(records):
            print(f"   → Embeddings progress: {i}/{len(records)}")

    # Upsert into Supabase in batches (embedding as list -> pgvector)
    for i in range(0, len(ready), BATCH_SIZE):
        batch = ready[i:i + BATCH_SIZE]
        payload = [{
            "content": r["content"],
            "embedding": r["embedding"],
            "metadata": r["metadata"]
        } for r in batch]
        try:
            retry_backoff(lambda p: supabase.table("course_chunks").upsert(p).execute(), payload)
            print(f"   → Uploaded batch {i // BATCH_SIZE + 1} ({len(payload)} chunks)")
        except Exception as e:
            print(f"   ⚠️ Upload error in batch {i // BATCH_SIZE + 1}: {e}")

    # Move processed local file to processed/ to avoid reprocessing
    try:
        dst = os.path.join(PROCESSED_DIR, filename)
        os.replace(local_path, dst)
        print(f"   → Moved processed file to {dst}")
    except Exception as e:
        print(f"   → Warning: failed to move processed file to {PROCESSED_DIR}: {e}")

    print(f"=== Finished {filename} ===\n")

def ingest_all_pdfs():
    files = [f for f in os.listdir(COURSE_MATERIALS_DIR) if f.lower().endswith(".pdf")]
    print(f"Found {len(files)} PDFs in {COURSE_MATERIALS_DIR}")
    for fname in files:
        # skip if already processed
        processed_path = os.path.join(PROCESSED_DIR, fname)
        if os.path.exists(processed_path):
            print(f"Skipping {fname} — already processed (exists in processed/)")
            continue
        try:
            process_pdf(fname)
        except Exception as e:
            print(f"Error processing {fname}: {e}")

if __name__ == "__main__":
    ingest_all_pdfs()
