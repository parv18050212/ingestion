#!/usr/bin/env python3
"""
Google Cloud Storage Upload Script for Course Materials
Uploads PDFs from local course_materials/ folder to GCS bucket
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Dict, Optional
import argparse

from google.cloud import storage
from google.cloud.exceptions import NotFound, Forbidden
from google.api_core import exceptions
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# GCS Configuration from environment
GCP_PROJECT = os.getenv("GCP_PROJECT")
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME")
GCS_BUCKET_PREFIX = os.getenv("GCS_BUCKET_PREFIX", "")  # Optional root prefix
GOOGLE_APPLICATION_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

# Local paths
COURSE_MATERIALS_DIR = os.getenv("COURSE_MATERIALS_DIR", "course_materials/")


def init_gcs_client():
    """Initialize Google Cloud Storage client."""
    try:
        if GOOGLE_APPLICATION_CREDENTIALS and not os.path.exists(GOOGLE_APPLICATION_CREDENTIALS):
            log.error(f"Service account key file not found: {GOOGLE_APPLICATION_CREDENTIALS}")
            return None

        if not GCS_BUCKET_NAME:
            log.error("GCS_BUCKET_NAME not set in environment")
            return None

        # Initialize client (uses ADC or service account key from env)
        if GOOGLE_APPLICATION_CREDENTIALS:
            client = storage.Client.from_service_account_json(
                GOOGLE_APPLICATION_CREDENTIALS,
                project=GCP_PROJECT
            )
            log.info("Using service account credentials")
        else:
            client = storage.Client(project=GCP_PROJECT)
            log.info("Using Application Default Credentials")

        # Test connection by getting bucket
        try:
            bucket = client.get_bucket(GCS_BUCKET_NAME)
            log.info(f"Successfully connected to GCS bucket: {GCS_BUCKET_NAME}")
            return client
        except NotFound:
            log.error(f"Bucket '{GCS_BUCKET_NAME}' does not exist")
            return None
        except Forbidden:
            log.error(f"Access denied to bucket '{GCS_BUCKET_NAME}'")
            return None

    except Exception as e:
        log.error(f"Failed to initialize GCS client: {e}")
        log.error("Make sure you have:")
        log.error("  1. Set GOOGLE_APPLICATION_CREDENTIALS to your service account key file")
        log.error("  2. Or run: gcloud auth application-default login")
        return None


def get_local_pdfs(subject: Optional[str] = None) -> List[Dict]:
    """
    Find all PDF files in local course_materials directory.

    Args:
        subject: Filter by subject (e.g., "Physics", "Chemistry")

    Returns:
        List of dicts with file info
    """
    materials_dir = Path(COURSE_MATERIALS_DIR)

    if not materials_dir.exists():
        log.error(f"Course materials directory not found: {materials_dir}")
        return []

    # Find PDFs
    pdfs = []

    if subject:
        # Search in specific subject folder
        subject_dir = materials_dir / subject
        if not subject_dir.exists():
            log.warning(f"Subject directory not found: {subject_dir}")
            return []

        for pdf_file in subject_dir.glob("*.pdf"):
            pdfs.append({
                'local_path': pdf_file,
                'relative_path': pdf_file.relative_to(materials_dir),
                'subject': subject,
                'size': pdf_file.stat().st_size
            })
    else:
        # Search all subject folders
        for subject_dir in materials_dir.iterdir():
            if subject_dir.is_dir():
                for pdf_file in subject_dir.glob("*.pdf"):
                    pdfs.append({
                        'local_path': pdf_file,
                        'relative_path': pdf_file.relative_to(materials_dir),
                        'subject': subject_dir.name,
                        'size': pdf_file.stat().st_size
                    })

    return pdfs


def check_blob_exists(bucket, blob_name: str, local_size: int) -> bool:
    """
    Check if blob exists in GCS with same size.

    Args:
        bucket: GCS bucket object
        blob_name: Blob name in bucket
        local_size: Local file size in bytes

    Returns:
        True if blob exists in GCS with same size
    """
    try:
        blob = bucket.blob(blob_name)
        if blob.exists():
            blob.reload()  # Get metadata
            gcs_size = blob.size

            if gcs_size == local_size:
                return True
            else:
                log.debug(f"Blob exists but size differs: {blob_name} (local: {local_size}, GCS: {gcs_size})")
                return False
        return False

    except Exception as e:
        log.warning(f"Error checking blob in GCS: {e}")
        return False


def upload_file_to_gcs(
    bucket,
    local_path: Path,
    blob_name: str,
    dry_run: bool = False
) -> bool:
    """
    Upload a single file to GCS.

    Args:
        bucket: GCS bucket object
        local_path: Path to local file
        blob_name: Blob name in bucket
        dry_run: If True, don't actually upload

    Returns:
        True if successful
    """
    if dry_run:
        log.info(f"[DRY RUN] Would upload: {local_path} -> gs://{GCS_BUCKET_NAME}/{blob_name}")
        return True

    try:
        file_size = local_path.stat().st_size
        file_size_mb = file_size / (1024 * 1024)

        log.info(f"Uploading: {local_path.name} ({file_size_mb:.1f} MB) -> gs://{GCS_BUCKET_NAME}/{blob_name}")

        # Create blob and upload
        blob = bucket.blob(blob_name)

        # Upload with progress for large files
        if file_size > 10 * 1024 * 1024:  # > 10MB
            # Use resumable upload for large files
            blob.upload_from_filename(
                str(local_path),
                timeout=300  # 5 minutes timeout
            )
        else:
            # Simple upload for small files
            blob.upload_from_filename(str(local_path))

        log.info(f"Successfully uploaded: {blob_name}")
        return True

    except Exception as e:
        log.error(f"Failed to upload {local_path}: {e}")
        return False


def upload_pdfs(
    subject: Optional[str] = None,
    force: bool = False,
    dry_run: bool = False
) -> Dict:
    """
    Upload PDFs to GCS bucket.

    Args:
        subject: Filter by subject (None = all subjects)
        force: Re-upload even if file exists in GCS
        dry_run: Preview uploads without actually uploading

    Returns:
        Summary statistics
    """
    # Initialize GCS client
    gcs_client = init_gcs_client()
    if not gcs_client:
        return {'error': 'Failed to initialize GCS client'}

    # Get bucket
    bucket = gcs_client.bucket(GCS_BUCKET_NAME)

    # Find local PDFs
    log.info(f"Scanning local PDFs{' for ' + subject if subject else ''}...")
    pdfs = get_local_pdfs(subject)

    if not pdfs:
        log.warning("No PDF files found")
        return {
            'total': 0,
            'uploaded': 0,
            'skipped': 0,
            'failed': 0,
            'total_size': 0
        }

    log.info(f"Found {len(pdfs)} PDF files")

    # Upload each file
    stats = {
        'total': len(pdfs),
        'uploaded': 0,
        'skipped': 0,
        'failed': 0,
        'total_size': 0
    }

    for pdf_info in pdfs:
        local_path = pdf_info['local_path']
        relative_path = pdf_info['relative_path']
        file_size = pdf_info['size']

        # Construct blob name
        if GCS_BUCKET_PREFIX:
            blob_name = f"{GCS_BUCKET_PREFIX.rstrip('/')}/{relative_path}".replace('\\', '/')
        else:
            blob_name = str(relative_path).replace('\\', '/')

        # Check if blob exists in GCS
        if not force:
            if check_blob_exists(bucket, blob_name, file_size):
                log.info(f"Skipping (already exists): {relative_path}")
                stats['skipped'] += 1
                continue

        # Upload file
        success = upload_file_to_gcs(bucket, local_path, blob_name, dry_run)

        if success:
            stats['uploaded'] += 1
            stats['total_size'] += file_size
        else:
            stats['failed'] += 1

    # Print summary
    log.info("\n" + "="*70)
    log.info("UPLOAD SUMMARY")
    log.info("="*70)
    log.info(f"Total files: {stats['total']}")
    log.info(f"Uploaded: {stats['uploaded']}")
    log.info(f"Skipped (already exists): {stats['skipped']}")
    log.info(f"Failed: {stats['failed']}")
    log.info(f"Total uploaded: {stats['total_size'] / (1024*1024):.1f} MB")
    log.info("="*70)

    return stats


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Upload course materials to Google Cloud Storage",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Upload all PDFs
  python gcs_upload.py

  # Upload only Physics PDFs
  python gcs_upload.py --subject Physics

  # Force re-upload all files
  python gcs_upload.py --force

  # Preview uploads without actually uploading
  python gcs_upload.py --dry-run
        """
    )

    parser.add_argument(
        "--subject",
        type=str,
        help="Upload only PDFs for specific subject (e.g., Physics, Chemistry)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-upload files even if they exist in GCS"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview uploads without actually uploading"
    )

    args = parser.parse_args()

    # Check environment
    if not GOOGLE_APPLICATION_CREDENTIALS and not os.getenv("GOOGLE_CLOUD_PROJECT"):
        log.warning("GOOGLE_APPLICATION_CREDENTIALS not set")
        log.warning("Will try to use Application Default Credentials")
        log.warning("Run: gcloud auth application-default login")

    if not GCS_BUCKET_NAME:
        log.error("GCS_BUCKET_NAME not configured!")
        log.error("Set GCS_BUCKET_NAME in .env file")
        return 1

    # Upload PDFs
    stats = upload_pdfs(
        subject=args.subject,
        force=args.force,
        dry_run=args.dry_run
    )

    if 'error' in stats:
        return 1

    return 0 if stats['failed'] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
