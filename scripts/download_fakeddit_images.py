"""Threaded image downloader for Fakeddit dataset.

Features:
- ThreadPoolExecutor with configurable workers (default 32).
- 5-second timeout with 1 retry.
- Writes only successfully downloaded and validated images.
- Logs failure reasons (HTTP error, timeout, corrupted image) to data/download_failures.csv.
- Accepts --n-request with ~33% overhead padding to compensate for broken Reddit links.
"""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from io import BytesIO
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import pandas as pd
from PIL import Image
import requests


def download_single_image(
    post_id: str,
    url: str,
    out_dir: Path,
    timeout: float = 5.0,
    retries: int = 1,
) -> Tuple[bool, str, str]:
    """Download, validate, and write a single image.

    Args:
        post_id: Post identifier.
        url: Direct image URL.
        out_dir: Destination folder.
        timeout: Request timeout in seconds.
        retries: Number of retry attempts.

    Returns:
        tuple[bool, str, str]: (success, post_id, message_or_path).
    """
    if not url or not isinstance(url, str) or not url.startswith("http"):
        return False, post_id, "invalid_or_missing_url"

    ext = ".jpg"
    if ".png" in url.lower():
        ext = ".png"
    target_file = out_dir / f"{post_id}{ext}"

    if target_file.exists():
        return True, post_id, str(target_file)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    last_error = ""
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                # Validate image bytes
                img_data = BytesIO(resp.content)
                with Image.open(img_data) as img:
                    img.verify()

                # Re-open and save valid image
                with Image.open(BytesIO(resp.content)) as img:
                    img.convert("RGB").save(target_file, "JPEG", quality=95)
                return True, post_id, str(target_file)
            else:
                last_error = f"http_status_{resp.status_code}"
        except Exception as e:
            last_error = f"{type(e).__name__}: {str(e)}"
        time.sleep(0.2)

    return False, post_id, last_error


def download_images(
    tsv_path: str | Path,
    output_dir: str | Path = "data/raw/fakeddit/images",
    failure_log: str | Path = "data/download_failures.csv",
    n_request: Optional[int] = None,
    workers: int = 32,
    timeout: float = 5.0,
    retries: int = 1,
) -> None:
    """Download images for posts listed in a Fakeddit TSV file.

    Args:
        tsv_path: Path to the Fakeddit TSV file.
        output_dir: Directory where successful images will be saved.
        failure_log: CSV file to record failed downloads.
        n_request: Total number of records to request (defaults to all).
        workers: Number of concurrent threads.
        timeout: Request timeout in seconds.
        retries: Retries per URL.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fail_path = Path(failure_log)
    fail_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(tsv_path, sep="\t", low_memory=False)
    # Check for image URL column
    url_col = "image_url" if "image_url" in df.columns else None
    if not url_col:
        for c in df.columns:
            if "url" in c.lower() or "image" in c.lower():
                url_col = c
                break

    if not url_col:
        raise ValueError(f"Could not find image URL column in {tsv_path}")

    # Request padding of ~33% extra if target count specified
    if n_request is not None:
        padded_request = int(n_request * 1.33)
        df = df.head(padded_request)

    tasks: List[Tuple[str, str]] = []
    for _, row in df.iterrows():
        p_id = str(row.get("id", f"post_{_}"))
        u = str(row.get(url_col, ""))
        if u and u.startswith("http"):
            tasks.append((p_id, u))

    print(f"Submitting {len(tasks)} image download tasks using {workers} workers...")
    success_count = 0
    failures: List[Dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                download_single_image, p_id, u, out_path, timeout, retries
            ): (p_id, u)
            for p_id, u in tasks
        }

        for fut in as_completed(futures):
            p_id, u = futures[fut]
            try:
                success, post_id, detail = fut.result()
                if success:
                    success_count += 1
                else:
                    failures.append({"id": post_id, "url": u, "error": detail})
            except Exception as exc:
                failures.append({"id": p_id, "url": u, "error": str(exc)})

    # Log failures
    if failures:
        fail_df = pd.DataFrame(failures)
        fail_df.to_csv(fail_path, index=False)
        print(f"Logged {len(failures)} failed downloads to {fail_path}")

    print(f"Download complete: {success_count} succeeded, {len(failures)} failed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Fakeddit dataset images")
    parser.add_argument("--tsv", type=str, default="data/raw/fakeddit/multimodal_validate.tsv", help="Source TSV file")
    parser.add_argument("--out-dir", type=str, default="data/raw/fakeddit/images", help="Target output directory")
    parser.add_argument("--fail-log", type=str, default="data/download_failures.csv", help="Failure log CSV")
    parser.add_argument("--n-request", type=int, default=None, help="Number of images to request (adds 33% padding)")
    parser.add_argument("--workers", type=int, default=32, help="Number of worker threads")
    parser.add_argument("--timeout", type=float, default=5.0, help="HTTP request timeout in seconds")
    parser.add_argument("--retries", type=int, default=1, help="Download retries per URL")
    args = parser.parse_args()

    download_images(
        tsv_path=args.tsv,
        output_dir=args.out_dir,
        failure_log=args.fail_log,
        n_request=args.n_request,
        workers=args.workers,
        timeout=args.timeout,
        retries=args.retries,
    )
