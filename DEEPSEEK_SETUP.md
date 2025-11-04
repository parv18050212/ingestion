# DeepSeek-OCR Ingestion Pipeline Setup

Complete replacement of Vision API + Mathpix with pure DeepSeek-OCR solution.
**Uses Gundam mode (recommended)** for superior accuracy on dense documents.

## Requirements

- **GPU**: NVIDIA A100-80GB (or 40GB with reduced crops)
- **CUDA**: 11.8 or higher
- **Python**: 3.10 or higher
- **Disk Space**: ~10GB for model and dependencies
- **VRAM**: 15-20GB for Gundam mode with max crops

## Installation

### 1. Install PyTorch with CUDA

```bash
# For CUDA 11.8
pip install torch==2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch==2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Install Flash Attention (Important for speed)

```bash
pip install flash-attn --no-build-isolation
```

If flash-attn fails to install, you can proceed without it (will be slower).

### 3. Install Other Dependencies

```bash
pip install -r requirements_deepseek.txt
```

### 4. Configure Environment

Create a `.env` file:

```bash
# Supabase Configuration
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_KEY=your_service_key_here

# Google API (for embeddings only)
GOOGLE_API_KEY=your_google_api_key_here

# Google Cloud Configuration
GCP_PROJECT=your-gcp-project-id

# Google Cloud Storage (for PDF upload/download)
GCS_BUCKET_NAME=your-gcs-bucket-name
GOOGLE_APPLICATION_CREDENTIALS=path/to/service-account-key.json

# File Paths
COURSE_MATERIALS_DIR=course_materials/
PROCESSED_DIR=course_materials/Physics/processed/

# Embedding Model
EMBEDDING_MODEL=models/embedding-001

# DeepSeek-OCR Settings
DEEPSEEK_DPI=144
DEEPSEEK_PROMPT_TYPE=document_markdown
```

Note: You no longer need Mathpix or GCP credentials!

## Google Cloud Storage Upload/Download (For Rented GPU)

If you're using a rented GPU (e.g., RunPod, Vast.ai), uploading large PDFs via SSH is slow. Use GCS for fast data transfer.

### Setup Google Cloud Storage

**1. Create a GCS Bucket:**
```bash
# Using gcloud CLI
gcloud storage buckets create gs://your-bucket-name --location=us-central1
```

**2. Create Service Account & Get Credentials:**
```bash
# Create service account
gcloud iam service-accounts create gcs-upload-download \
  --display-name="GCS Upload/Download"

# Grant storage admin permissions
gcloud projects add-iam-policy-binding your-project-id \
  --member="serviceAccount:gcs-upload-download@your-project-id.iam.gserviceaccount.com" \
  --role="roles/storage.objectAdmin"

# Create and download key
gcloud iam service-accounts keys create ~/gcs-key.json \
  --iam-account=gcs-upload-download@your-project-id.iam.gserviceaccount.com
```

**3. Alternative: Use Application Default Credentials (ADC):**
```bash
# Simpler method - uses your gcloud login
gcloud auth application-default login
```

### Upload PDFs from Local Machine

**Upload all PDFs:**
```bash
python gcs_upload.py
```

**Upload specific subject:**
```bash
python gcs_upload.py --subject Physics
python gcs_upload.py --subject Chemistry
```

**Preview uploads (dry-run):**
```bash
python gcs_upload.py --dry-run
```

**Force re-upload:**
```bash
python gcs_upload.py --force
```

**Expected GCS Structure:**
```
gs://your-bucket-name/
  Physics/
    Chapter 1.pdf
    Chapter 2.pdf
    ...
  Chemistry/
    Chapter 1.pdf
    Chapter 2.pdf
    ...
```

### Download PDFs on Rented GPU

**On your rented GPU instance:**

**1. Install dependencies:**
```bash
pip install google-cloud-storage python-dotenv
```

**2. Upload service account key (if using):**
```bash
# Upload gcs-key.json to GPU instance
scp ~/gcs-key.json user@gpu-instance:~/gcs-key.json
```

**3. Configure .env:**
```bash
# Set GCS credentials
nano .env
# Add: GOOGLE_APPLICATION_CREDENTIALS=/root/gcs-key.json
```

**4. Or use ADC (simpler):**
```bash
# On GPU instance, authenticate with gcloud
gcloud auth application-default login
```

**5. Download all PDFs:**
```bash
python gcs_download.py
```

**6. Download specific subject:**
```bash
python gcs_download.py --subject Physics
python gcs_download.py --subject Chemistry
```

**7. Preview downloads:**
```bash
python gcs_download.py --dry-run
```

### Complete Workflow (Local → GCS → GPU)

**On local machine:**
```bash
# 1. Upload PDFs to GCS
python gcs_upload.py

# Output:
# [INFO] Found 80 PDF files
# [INFO] Uploading: Chapter1.pdf (5.2 MB) -> gs://bucket/Physics/Chapter1.pdf
# ...
# [INFO] Uploaded: 80, Skipped: 0, Failed: 0
```

**On rented GPU:**
```bash
# 1. Clone repository
git clone https://github.com/your-repo/ingestion.git
cd ingestion

# 2. Install dependencies
pip install -r requirements_deepseek.txt

# 3. Authenticate with Google Cloud
gcloud auth application-default login
# Or upload service account key and set GOOGLE_APPLICATION_CREDENTIALS

# 4. Configure .env
nano .env
# Add: GCS_BUCKET_NAME=your-bucket-name

# 5. Download PDFs from GCS
python gcs_download.py
# Output: Downloads all PDFs to course_materials/

# 6. Process with DeepSeek
python ingestion_deepseek.py --folder course_materials/Physics/
```

### Benefits of GCS Approach

✅ **Fast**: Google datacenter → GPU provider = high bandwidth
✅ **Reliable**: Automatic retry on failures
✅ **Smart**: Skips already uploaded/downloaded files
✅ **Cost-Effective**: GCS storage ~$0.020/GB/month
✅ **Reusable**: Keep PDFs in GCS for future GPU rentals
✅ **Integrated**: Already using Google for Gemini embeddings

### GCS Cost Estimate

**For your 80 PDFs (~700 MB total):**
- Storage: $0.020/GB × 0.7GB = **$0.014/month** (Standard storage)
- Upload: Free (egress within same region)
- Download: $0.12/GB × 0.7GB = **$0.084** (if different region)
- **Total**: ~$0.10 for full workflow

Much cheaper than slow SSH uploads on expensive GPU time!

## Usage

### Test Single PDF

Test on one PDF to verify everything works:

```bash
python deepseek_ocr.py "course_materials/Physics/Chapter 1.pdf" 0
```

This will process page 0 and show the OCR result.

### Process Single PDF (with upload)

Process a single PDF and upload to Supabase:

```bash
python ingestion_deepseek.py --pdf "course_materials/Physics/Chapter 1.pdf"
```

### Process Entire Folder

Process all PDFs in the Physics folder:

```bash
python ingestion_deepseek.py --folder course_materials/Physics/
```

This will:
- Process all PDFs in the folder
- Skip already processed files (tracked in `processed/deepseek_processed.json`)
- Upload chunks to Supabase

### Process Without Upload

If you want to test without uploading:

```bash
python ingestion_deepseek.py --pdf "test.pdf" --no-upload
```

### Process All Files (including previously processed)

```bash
python ingestion_deepseek.py --folder course_materials/Physics/ --no-skip
```

## Resolution Modes

DeepSeek-OCR supports multiple resolution modes:

### Gundam Mode (Recommended - Default)
- **Configuration**: `base_size=1024, image_size=640, crop_mode=True`
- **How it works**: Combines 1×1024×1024 global view + n×640×640 local tile crops
- **Tiles**: 2-9 adaptive tiles based on image complexity (9 max on 80GB VRAM)
- **Vision tokens**: 456-1,156 (adaptive)
- **Best for**: Dense documents, textbooks with formulas, newspapers, complex layouts
- **Performance**: 5× better than Base mode on dense documents (0.122 vs 0.645 edit distance)

### Native Resolution Modes
- **Tiny**: 512×512, 64 tokens - For simple slides
- **Small**: 640×640, 100 tokens - For basic documents
- **Base**: 1024×1024, 256 tokens - For standard documents
- **Large**: 1280×1280, 400 tokens - For high-resolution needs

**Our setup uses Gundam mode** for optimal quality on physics textbooks.

## Performance

### Expected Performance on A100-80GB (Gundam Mode)

- **Mode**: Gundam (1024×1024 global + up to 9×640×640 tiles)
- **Speed**: ~1.5-3 seconds per page (adaptive based on complexity)
- **Quality**: 97% OCR accuracy, ~95% formula recognition
- **VRAM Usage**: ~15-20GB (with 9 crops max)
- **Throughput**: ~1,200-2,400 pages/hour

### Your Dataset

- 80 PDFs × 35 pages = 2,800 pages
- **Estimated Time**: 70-140 minutes total (with Gundam mode)
- **Estimated Cost**: A100-80GB rental @ $1-2/hour = $1.20-$4.70 total

## Architecture

The pipeline has been simplified:

### Old Pipeline
```
PDF → Vision API → Quality Check → Mathpix (if low quality) → Merge → Chunk → Embed → Upload
```

### New Pipeline (DeepSeek-Only)
```
PDF → DeepSeek-OCR → Chunk → Embed → Upload
```

## Configuration Options

### VRAM Optimization

The pipeline automatically selects the best mode based on VRAM:

```bash
# For 6GB VRAM - Tiny mode (512×512, no crops)
python ingestion_deepseek.py --vram 6

# For 8GB VRAM - Small mode (640×640, no crops)
python ingestion_deepseek.py --vram 8

# For 24GB VRAM - Gundam mode (max 4 crops)
python ingestion_deepseek.py --vram 24

# For 40GB VRAM - Gundam mode (max 6 crops, recommended)
python ingestion_deepseek.py --vram 40

# For 80GB VRAM - Gundam mode (max 9 crops, maximum quality) - DEFAULT
python ingestion_deepseek.py --vram 80
```

**Default is 80GB** for A100-80GB with maximum quality.

### DPI Settings

Higher DPI = better quality but slower:

```bash
# In .env file:
DEEPSEEK_DPI=144  # Default (2x)
DEEPSEEK_DPI=216  # 3x (higher quality, slower)
DEEPSEEK_DPI=288  # 4x (best quality, much slower)
```

### Prompt Types

Different prompts for different content:

- `document_markdown` - Default, best for mixed content
- `document_latex` - Focus on LaTeX formulas
- `math_focus` - Prioritize mathematical accuracy
- `table_focus` - Preserve table structure

Set in `.env`:
```bash
DEEPSEEK_PROMPT_TYPE=document_markdown
```

## Monitoring

### Check VRAM Usage

```bash
nvidia-smi -l 1
```

Or in Python:
```python
from deepseek_ocr import create_processor

processor = create_processor(vram_gb=40)
print(processor.get_vram_usage())
```

### Track Progress

The pipeline logs progress in real-time:
```
[INFO] Processing page 1/35...
[INFO] Page 1: 2456 chars, format=markdown_latex, latex=True
[INFO] Page 1: Split into 3 chunks
[INFO] Embedding progress: 3/105
...
```

Processed files are tracked in `processed/deepseek_processed.json`.

## Troubleshooting

### CUDA Out of Memory

Reduce base size:
```bash
python ingestion_deepseek.py --vram 8
```

Or enable quantization in `deepseek_ocr.py`:
```python
processor = create_processor(vram_gb=40, quantize=True)
```

### Flash Attention Not Working

Flash-attn is optional. If it fails to install:
1. The pipeline will still work (slightly slower)
2. Or try: `pip install flash-attn==2.7.3 --no-build-isolation`

### Model Download Fails

The model is ~7GB. If download fails:
1. Check internet connection
2. Use a mirror: `HF_ENDPOINT=https://hf-mirror.com python ...`
3. Or download manually from HuggingFace

### Slow Processing

If processing is very slow:
1. Verify GPU is being used: Check VRAM with `nvidia-smi`
2. Reduce DPI: Set `DEEPSEEK_DPI=72` in `.env`
3. Check flash-attn is installed: `pip list | grep flash`

## Comparison with Old Pipeline

| Metric | Old (Vision+Mathpix) | New (DeepSeek Gundam) |
|--------|---------------------|----------------|
| **Quality Score** | 0.67 | ~0.90-0.97 |
| **Formula Accuracy** | ~85% (Mathpix) | ~95% |
| **Dense Document Performance** | 0.645 edit distance | 0.122 edit distance (5× better) |
| **Vision Tokens** | N/A | 456-1,156 (adaptive) |
| **Resolution** | Fixed | Adaptive multi-view |
| **Cost** | $5-7/month | $0 (after rental) |
| **Speed** | ~3-5 sec/page | ~1.5-3 sec/page |
| **Setup Complexity** | High (3 APIs) | Low (1 model) |
| **Dependencies** | Vision, Mathpix, GCS | DeepSeek only |

## Next Steps

1. **Test on sample PDF**:
   ```bash
   python deepseek_ocr.py "course_materials/Physics/Chapter 1.pdf" 0
   ```

2. **Process one full PDF** (without upload):
   ```bash
   python ingestion_deepseek.py --pdf "course_materials/Physics/Chapter 1.pdf" --no-upload
   ```

3. **Verify quality**: Check the output quality and adjust settings if needed

4. **Process all files**:
   ```bash
   python ingestion_deepseek.py --folder course_materials/Physics/
   ```

5. **Monitor costs**: Track your A100 rental time to optimize costs

## Support

For issues:
1. Check logs for error messages
2. Verify CUDA and GPU are working: `python -c "import torch; print(torch.cuda.is_available())"`
3. Check VRAM usage: `nvidia-smi`
4. Review the troubleshooting section above
