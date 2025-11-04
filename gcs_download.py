#!/usr/bin/env python3
"""
Google Cloud Storage Download Script for Course Materials
Downloads PDFs from GCS bucket to local course_materials/ folder
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Dict, Optional
import argparse

from google.cloud import storage
from google.cloud.exceptions import NotFound, Forbidden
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


def list_gcs_pdfs(bucket, subject: Optional[str] = None) -> List[Dict]:
    """
    List all PDF files in GCS bucket.

    Args:
        bucket: GCS bucket object
        subject: Filter by subject (e.g., "Physics", "Chemistry")

    Returns:
        List of dicts with blob info
    """
    pdfs = []

    try:
        # Determine prefix to search
        if subject:
            # Search in specific subject folder
            if GCS_BUCKET_PREFIX:
                prefix = f"{GCS_BUCKET_PREFIX.rstrip('/')}/{subject}/"
            else:
                prefix = f"{subject}/"
        else:
            # Search all PDFs under root prefix
            prefix = GCS_BUCKET_PREFIX.rstrip('/') + '/' if GCS_BUCKET_PREFIX else ""

        log.info(f"Listing PDFs from gs://{GCS_BUCKET_NAME}/{prefix}")

        # List blobs
        blobs = bucket.list_blobs(prefix=prefix)

        for blob in blobs:
            # Filter for PDF files
            if not blob.name.lower().endswith('.pdf'):
                continue

            # Extract relative path (remove prefix)
            if GCS_BUCKET_PREFIX:
                relative_name = blob.name.replace(GCS_BUCKET_PREFIX.rstrip('/') + '/', '', 1)
            else:
                relative_name = blob.name

            # Extract subject from path (e.g., "Physics/Chapter1.pdf" -> "Physics")
            path_parts = relative_name.split('/')
            if len(path_parts) >= 2:
                pdf_subject = path_parts[0]
                filename = '/'.join(path_parts[1:])
            else:
                pdf_subject = "unknown"
                filename = relative_name

            pdfs.append({
                'blob_name': blob.name,
                'relative_path': relative_name,
                'subject': pdf_subject,
                'filename': filename,
                'size': blob.size,
                'updated': blob.updated
            })

        log.info(f"Found {len(pdfs)} PDF files in GCS")
        return pdfs

    except Exception as e:
        log.error(f"Failed to list GCS blobs: {e}")
        return []


def check_local_file_exists(local_path: Path, gcs_size: int) -> bool:
    """
    Check if local file exists with same size.

    Args:
        local_path: Path to local file
        gcs_size: GCS blob size in bytes

    Returns:
        True if file exists locally with same size
    """
    if not local_path.exists():
        return False

    local_size = local_path.stat().st_size
    return local_size == gcs_size


def download_file_from_gcs(
    bucket,
    blob_name: str,
    local_path: Path,
    dry_run: bool = False
) -> bool:
    """
    Download a single file from GCS.

    Args:
        bucket: GCS bucket object
        blob_name: Blob name in bucket
        local_path: Path to save locally
        dry_run: If True, don't actually download

    Returns:
        True if successful
    """
    if dry_run:
        log.info(f"[DRY RUN] Would download: gs://{GCS_BUCKET_NAME}/{blob_name} -> {local_path}")
        return True

    try:
        blob = bucket.blob(blob_name)

        # Get file size
        blob.reload()  # Get metadata
        file_size = blob.size
        file_size_mb = file_size / (1024 * 1024)

        log.info(f"Downloading: {local_path.name} ({file_size_mb:.1f} MB)")

        # Create parent directory if needed
        local_path.parent.mkdir(parents=True, exist_ok=True)

        # Download file
        blob.download_to_filename(str(local_path))

        # Verify download
        if not local_path.exists():
            log.error(f"Downloaded file does not exist: {local_path}")
            return False

        downloaded_size = local_path.stat().st_size
        if downloaded_size != file_size:
            log.error(f"Size mismatch: expected {file_size}, got {downloaded_size}")
            return False

        log.info(f"Successfully downloaded: {local_path.name}")
        return True

    except Exception as e:
        log.error(f"Failed to download {blob_name}: {e}")
        return False


def download_pdfs(
    subject: Optional[str] = None,
    force: bool = False,
    dry_run: bool = False
) -> Dict:
    """
    Download PDFs from GCS bucket.

    Args:
        subject: Filter by subject (None = all subjects)
        force: Re-download even if file exists locally
        dry_run: Preview downloads without actually downloading

    Returns:
        Summary statistics
    """
    # Initialize GCS client
    gcs_client = init_gcs_client()
    if not gcs_client:
        return {'error': 'Failed to initialize GCS client'}

    # Get bucket
    bucket = gcs_client.bucket(GCS_BUCKET_NAME)

    # List PDFs in GCS
    log.info(f"Listing PDFs in GCS{' for ' + subject if subject else ''}...")
    pdfs = list_gcs_pdfs(bucket, subject)

    if not pdfs:
        log.warning("No PDF files found in GCS")
        return {
            'total': 0,
            'downloaded': 0,
            'skipped': 0,
            'failed': 0,
            'total_size': 0
        }

    log.info(f"Found {len(pdfs)} PDF files in GCS")

    # Prepare local directory
    materials_dir = Path(COURSE_MATERIALS_DIR)
    materials_dir.mkdir(parents=True, exist_ok=True)

    # Download each file
    stats = {
        'total': len(pdfs),
        'downloaded': 0,
        'skipped': 0,
        'failed': 0,
        'total_size': 0
    }

    for pdf_info in pdfs:
        blob_name = pdf_info['blob_name']
        relative_path = pdf_info['relative_path']
        file_size = pdf_info['size']

        # Construct local path
        local_path = materials_dir / relative_path

        # Check if file exists locally
        if not force:
            if check_local_file_exists(local_path, file_size):
                log.info(f"Skipping (already exists): {relative_path}")
                stats['skipped'] += 1
                continue

        # Download file
        success = download_file_from_gcs(bucket, blob_name, local_path, dry_run)

        if success:
            stats['downloaded'] += 1
            stats['total_size'] += file_size
        else:
            stats['failed'] += 1

    # Print summary
    log.info("\n" + "="*70)
    log.info("DOWNLOAD SUMMARY")
    log.info("="*70)
    log.info(f"Total files: {stats['total']}")
    log.info(f"Downloaded: {stats['downloaded']}")
    log.info(f"Skipped (already exists): {stats['skipped']}")
    log.info(f"Failed: {stats['failed']}")
    log.info(f"Total downloaded: {stats['total_size'] / (1024*1024):.1f} MB")
    log.info("="*70)

    return stats


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Download course materials from Google Cloud Storage",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download all PDFs
  python gcs_download.py

  # Download only Physics PDFs
  python gcs_download.py --subject Physics

  # Force re-download all files
  python gcs_download.py --force

  # Preview downloads without actually downloading
  python gcs_download.py --dry-run

  # Download Chemistry PDFs
  python gcs_download.py --subject Chemistry
        """
    )

    parser.add_argument(
        "--subject",
        type=str,
        help="Download only PDFs for specific subject (e.g., Physics, Chemistry)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they exist locally"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview downloads without actually downloading"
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

    # Download PDFs
    stats = download_pdfs(
        subject=args.subject,
        force=args.force,
        dry_run=args.dry_run
    )

    if 'error' in stats:
        return 1

    return 0 if stats['failed'] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
