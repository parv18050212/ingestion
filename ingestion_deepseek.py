#!/usr/bin/env python3
"""
DeepSeek-OCR Ingestion Pipeline
Replaces Vision API + Mathpix with pure DeepSeek-OCR solution
Optimized for A100 GPU processing
"""

import os
import json
import time
import logging
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
import google.generativeai as genai
from supabase import create_client, Client

from deepseek_ocr import create_processor

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# Configuration from environment
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/embedding-001")
COURSE_MATERIALS_DIR = os.getenv("COURSE_MATERIALS_DIR", "course_materials/Physics/")
PROCESSED_DIR = os.getenv("PROCESSED_DIR", "course_materials/Physics/processed/")

# DeepSeek-OCR settings
DEEPSEEK_DPI = int(os.getenv("DEEPSEEK_DPI", "144"))  # 2x default 72 DPI
DEEPSEEK_PROMPT_TYPE = os.getenv("DEEPSEEK_PROMPT_TYPE", "document_markdown")

# Initialize clients
supabase: Optional[Client] = None
deepseek_processor = None


def init_supabase():
    """Initialize Supabase client."""
    global supabase
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        log.error("Supabase credentials not found in environment")
        return False

    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
        log.info("Supabase client initialized")
        return True
    except Exception as e:
        log.error(f"Failed to initialize Supabase: {e}")
        return False


def init_gemini():
    """Initialize Gemini API for embeddings."""
    if not GOOGLE_API_KEY:
        log.error("Google API key not found in environment")
        return False

    try:
        genai.configure(api_key=GOOGLE_API_KEY)
        log.info("Gemini API initialized")
        return True
    except Exception as e:
        log.error(f"Failed to initialize Gemini: {e}")
        return False


def init_deepseek(vram_gb: int = 80):
    """Initialize DeepSeek-OCR processor with Gundam mode."""
    global deepseek_processor
    try:
        log.info("Initializing DeepSeek-OCR processor (Gundam mode)...")
        deepseek_processor = create_processor(vram_gb=vram_gb, quantize=False)
        log.info("DeepSeek-OCR processor initialized")

        # Show VRAM usage
        vram = deepseek_processor.get_vram_usage()
        if vram["available"]:
            log.info(f"VRAM: {vram['allocated_gb']:.2f}GB / {vram['total_gb']:.2f}GB allocated")

        return True
    except Exception as e:
        log.error(f"Failed to initialize DeepSeek-OCR: {e}")
        return False


def embed_text(text: str) -> List[float]:
    """
    Generate embeddings using Gemini API.

    Args:
        text: Text to embed

    Returns:
        List of embedding values
    """
    try:
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=text,
            task_type="retrieval_document"
        )
        return result['embedding']
    except Exception as e:
        log.error(f"Failed to generate embedding: {e}")
        raise


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    """
    Split text into chunks for embedding.

    Args:
        text: Text to chunk
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between chunks

    Returns:
        List of text chunks
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
    )

    chunks = splitter.split_text(text)
    return chunks


def process_pdf(
    pdf_path: str,
    subject: str = "Physics",
    start_page: int = 0,
    end_page: Optional[int] = None
) -> List[Dict]:
    """
    Process a PDF file using DeepSeek-OCR.

    Args:
        pdf_path: Path to PDF file
        subject: Subject name (e.g., "Physics")
        start_page: Starting page (0-indexed)
        end_page: Ending page (exclusive, None = all pages)

    Returns:
        List of processed chunks with embeddings
    """
    if not deepseek_processor:
        raise RuntimeError("DeepSeek-OCR processor not initialized")

    pdf_path = Path(pdf_path)
    log.info(f"Processing PDF: {pdf_path.name}")

    # Process PDF pages with DeepSeek-OCR
    page_results = deepseek_processor.batch_process_pdf(
        pdf_path,
        output_dir=None,  # Don't save individual pages
        dpi=DEEPSEEK_DPI,
        prompt_type=DEEPSEEK_PROMPT_TYPE,
        start_page=start_page,
        end_page=end_page
    )

    # Create chunks from all pages
    all_chunks = []

    for page_result in page_results:
        if page_result.get('error'):
            log.warning(f"Skipping page {page_result['page_number']} due to error")
            continue

        page_num = page_result['page_number']
        page_text = page_result['text']
        page_format = page_result['format']
        has_latex = page_result['metadata'].get('has_latex', False)

        if not page_text.strip():
            log.warning(f"Page {page_num} has no text content")
            continue

        log.info(f"Page {page_num}: {len(page_text)} chars, format={page_format}, latex={has_latex}")

        # Chunk the page text
        chunks = chunk_text(page_text)
        log.info(f"Page {page_num}: Split into {len(chunks)} chunks")

        # Create chunk records
        for chunk_idx, chunk in enumerate(chunks):
            chunk_record = {
                'content': chunk,  # DeepSeek outputs clean markdown
                'metadata': {
                    'source': pdf_path.name,
                    'subject': subject,
                    'page_number': page_num,
                    'chunk_index': chunk_idx,
                    'total_chunks_in_page': len(chunks),
                    'format': page_format,
                    'has_latex': has_latex,
                    'ocr_source': 'deepseek',
                    'model': 'deepseek-ai/DeepSeek-OCR',
                    'base_size': deepseek_processor.config['base_size'],
                    'processed_at': datetime.utcnow().isoformat()
                }
            }

            all_chunks.append(chunk_record)

    log.info(f"Total chunks created: {len(all_chunks)}")

    # Generate embeddings for all chunks
    log.info("Generating embeddings...")
    for i, chunk in enumerate(all_chunks):
        if (i + 1) % 10 == 0:
            log.info(f"Embedding progress: {i+1}/{len(all_chunks)}")

        try:
            chunk['embedding'] = embed_text(chunk['content'])
        except Exception as e:
            log.error(f"Failed to embed chunk {i}: {e}")
            chunk['embedding'] = None

    log.info(f"Successfully processed {pdf_path.name}")
    return all_chunks


def upload_to_supabase(chunks: List[Dict], table_name: str = "course_chunks") -> bool:
    """
    Upload chunks to Supabase.

    Args:
        chunks: List of chunk records with embeddings
        table_name: Supabase table name

    Returns:
        True if successful
    """
    if not supabase:
        log.error("Supabase client not initialized")
        return False

    # Filter out chunks with no embedding
    valid_chunks = [c for c in chunks if c.get('embedding') is not None]

    if len(valid_chunks) != len(chunks):
        log.warning(f"Filtered out {len(chunks) - len(valid_chunks)} chunks with no embedding")

    if not valid_chunks:
        log.error("No valid chunks to upload")
        return False

    # Prepare records for upload
    records = []
    for chunk in valid_chunks:
        record = {
            'content': chunk['content'],
            'metadata': chunk['metadata'],
            'embedding': chunk['embedding']
        }
        records.append(record)

    # Upload in batches
    batch_size = 100
    total_batches = (len(records) + batch_size - 1) // batch_size

    log.info(f"Uploading {len(records)} records in {total_batches} batches...")

    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        batch_num = i // batch_size + 1

        try:
            response = supabase.table(table_name).insert(batch).execute()
            log.info(f"Batch {batch_num}/{total_batches} uploaded ({len(batch)} records)")
        except Exception as e:
            log.error(f"Failed to upload batch {batch_num}: {e}")
            return False

    log.info("Upload completed successfully")
    return True


def process_folder(
    folder_path: str = None,
    subject: str = "Physics",
    skip_processed: bool = True,
    upload: bool = True
) -> Dict:
    """
    Process all PDFs in a folder.

    Args:
        folder_path: Path to folder containing PDFs
        subject: Subject name
        skip_processed: Whether to skip already processed files
        upload: Whether to upload to Supabase

    Returns:
        Summary statistics
    """
    if folder_path is None:
        folder_path = COURSE_MATERIALS_DIR

    folder_path = Path(folder_path)

    if not folder_path.exists():
        log.error(f"Folder not found: {folder_path}")
        return {}

    # Find all PDFs
    pdf_files = list(folder_path.glob("*.pdf"))
    log.info(f"Found {len(pdf_files)} PDF files in {folder_path}")

    # Track processed files
    processed_dir = Path(PROCESSED_DIR)
    processed_dir.mkdir(parents=True, exist_ok=True)

    processed_log = processed_dir / "deepseek_processed.json"
    if processed_log.exists() and skip_processed:
        with open(processed_log, 'r') as f:
            processed_files = set(json.load(f))
        log.info(f"Loaded {len(processed_files)} previously processed files")
    else:
        processed_files = set()

    # Process each PDF
    stats = {
        'total_files': len(pdf_files),
        'processed': 0,
        'skipped': 0,
        'failed': 0,
        'total_chunks': 0,
        'total_time': 0
    }

    for pdf_file in pdf_files:
        if skip_processed and pdf_file.name in processed_files:
            log.info(f"Skipping already processed: {pdf_file.name}")
            stats['skipped'] += 1
            continue

        try:
            start_time = time.time()

            # Process PDF
            chunks = process_pdf(str(pdf_file), subject=subject)

            # Upload to Supabase
            if upload and chunks:
                success = upload_to_supabase(chunks)
                if not success:
                    log.error(f"Failed to upload {pdf_file.name}")
                    stats['failed'] += 1
                    continue

            elapsed = time.time() - start_time

            # Update stats
            stats['processed'] += 1
            stats['total_chunks'] += len(chunks)
            stats['total_time'] += elapsed

            log.info(f"Completed {pdf_file.name} in {elapsed:.1f}s ({len(chunks)} chunks)")

            # Mark as processed
            processed_files.add(pdf_file.name)
            with open(processed_log, 'w') as f:
                json.dump(list(processed_files), f, indent=2)

        except Exception as e:
            log.error(f"Failed to process {pdf_file.name}: {e}", exc_info=True)
            stats['failed'] += 1

    # Print summary
    log.info("\n" + "="*70)
    log.info("PROCESSING SUMMARY")
    log.info("="*70)
    log.info(f"Total files: {stats['total_files']}")
    log.info(f"Processed: {stats['processed']}")
    log.info(f"Skipped: {stats['skipped']}")
    log.info(f"Failed: {stats['failed']}")
    log.info(f"Total chunks: {stats['total_chunks']}")
    log.info(f"Total time: {stats['total_time']:.1f}s")
    if stats['processed'] > 0:
        log.info(f"Avg time per file: {stats['total_time']/stats['processed']:.1f}s")
        log.info(f"Avg chunks per file: {stats['total_chunks']/stats['processed']:.1f}")
    log.info("="*70)

    return stats


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="DeepSeek-OCR Ingestion Pipeline")
    parser.add_argument("--pdf", type=str, help="Process a single PDF file")
    parser.add_argument("--folder", type=str, help="Process all PDFs in folder")
    parser.add_argument("--subject", type=str, default="Physics", help="Subject name")
    parser.add_argument("--no-upload", action="store_true", help="Skip Supabase upload")
    parser.add_argument("--no-skip", action="store_true", help="Don't skip processed files")
    parser.add_argument("--vram", type=int, default=80, help="VRAM in GB (default: 80 for A100-80GB)")

    args = parser.parse_args()

    # Initialize services
    log.info("Initializing services...")

    if not init_gemini():
        log.error("Failed to initialize Gemini API")
        return 1

    if not args.no_upload and not init_supabase():
        log.error("Failed to initialize Supabase")
        return 1

    if not init_deepseek(vram_gb=args.vram):
        log.error("Failed to initialize DeepSeek-OCR")
        return 1

    # Process files
    if args.pdf:
        # Process single PDF
        log.info(f"Processing single PDF: {args.pdf}")
        chunks = process_pdf(args.pdf, subject=args.subject)

        if chunks and not args.no_upload:
            upload_to_supabase(chunks)

        log.info(f"Generated {len(chunks)} chunks")

    elif args.folder:
        # Process folder
        process_folder(
            folder_path=args.folder,
            subject=args.subject,
            skip_processed=not args.no_skip,
            upload=not args.no_upload
        )

    else:
        # Process default folder
        log.info(f"Processing default folder: {COURSE_MATERIALS_DIR}")
        process_folder(
            folder_path=COURSE_MATERIALS_DIR,
            subject=args.subject,
            skip_processed=not args.no_skip,
            upload=not args.no_upload
        )

    log.info("Done!")
    return 0


if __name__ == "__main__":
    exit(main())
