# DeepSeek-OCR Ingestion Pipeline

Pure DeepSeek-OCR solution for processing physics PDFs with mathematical formulas.
**Uses Gundam mode (recommended)** - adaptive multi-view resolution for superior accuracy.

## Quick Start

### For Rented GPU (Recommended Workflow)

**On local machine:**
```bash
# Upload PDFs to Google Cloud Storage
python gcs_upload.py
```

**On rented A100 GPU:**
```bash
# 1. Install dependencies
pip install -r requirements_deepseek.txt

# 2. Authenticate with Google Cloud
gcloud auth application-default login

# 3. Download PDFs from GCS
python gcs_download.py

# 4. Verify setup
python test_deepseek_setup.py

# 5. Process PDFs
python ingestion_deepseek.py --folder course_materials/Physics/
```

### For Local GPU

```bash
# 1. Install dependencies
pip install -r requirements_deepseek.txt

# 2. Test single page
python deepseek_ocr.py "course_materials/Physics/Chapter 1.pdf" 0

# 3. Process all PDFs
python ingestion_deepseek.py --folder course_materials/Physics/
```

## Files

### Active Files (DeepSeek Pipeline)
- **`deepseek_ocr.py`** - Core DeepSeek-OCR processor
- **`ingestion_deepseek.py`** - Main ingestion pipeline
- **`gcs_upload.py`** - Upload PDFs to Google Cloud Storage
- **`gcs_download.py`** - Download PDFs from Google Cloud Storage
- **`test_deepseek_setup.py`** - Setup verification script
- **`requirements_deepseek.txt`** - Python dependencies
- **`DEEPSEEK_SETUP.md`** - Complete setup guide
- **`.env.example`** - Environment configuration template
- **`README.md`** - This file

### Backup Files
- **`ingestion_old_backup.py`** - Old Vision+Mathpix pipeline (backup reference)

## Documentation

See [DEEPSEEK_SETUP.md](DEEPSEEK_SETUP.md) for complete setup instructions, usage examples, and troubleshooting.

## Performance (A100-80GB GPU - Gundam Mode)

- **Mode**: Gundam (1024×1024 global + up to 9×640×640 adaptive tiles)
- **Speed**: 1.5-3 seconds per page
- **Quality**: ~95% formula recognition, 97% OCR accuracy
- **Dense Documents**: 5× better than Base mode (0.122 vs 0.645 edit distance)
- **Dataset**: 80 PDFs × 35 pages = 2,800 pages
- **Total Time**: ~70-140 minutes
- **VRAM**: 15-20GB / 80GB

## Architecture

```
PDF → DeepSeek-OCR (Gundam Mode) → Chunk → Embed (Gemini) → Upload (Supabase)
```

Simple, fast, and accurate - no complex API orchestration needed!

### Gundam Mode Details

- **Global View**: 1×1024×1024 for overall context
- **Local Tiles**: 2-9×640×640 adaptive crops for detailed recognition
- **Adaptive**: Automatically adjusts tile count based on image complexity
- **Tokens**: 456-1,156 vision tokens per page (vs 256 in Base mode)
- **Best For**: Dense documents with formulas, tables, and small text
