from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

from _pipeline_common import ensure_dir, first_image_url


SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_file_name(product_id: str) -> str:
    safe_id = SAFE_NAME_RE.sub("_", str(product_id)).strip("._")
    return f"{safe_id}.jpg"


def validate_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
        return width > 0 and height > 0
    except Exception:
        return False


def download_image(url: str, output_path: Path, timeout: int, max_retries: int) -> bool:
    headers = {"User-Agent": "Mozilla/5.0"}
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, timeout=timeout, headers=headers)
            response.raise_for_status()
            output_path.write_bytes(response.content)

            with Image.open(output_path) as image:
                rgb = image.convert("RGB")
                rgb.save(output_path, format="JPEG", quality=92)
            return validate_image(output_path)
        except Exception:
            if output_path.exists():
                output_path.unlink()
            if attempt < max_retries:
                time.sleep(min(2 * attempt, 5))
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download product images and write products_with_images.csv.")
    parser.add_argument("--products", default="data/processed/products.csv")
    parser.add_argument("--image-dir", default="data/images")
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--max-retries", type=int, default=3)
    args = parser.parse_args()

    products_path = Path(args.products)
    image_dir = ensure_dir(args.image_dir)
    output_path = products_path.with_name("products_with_images.csv")

    products = pd.read_csv(products_path)
    kept_rows = []
    downloaded = 0
    reused = 0
    skipped = 0

    for row in products.to_dict("records"):
        product_id = str(row.get("product_id", "")).strip()
        url = first_image_url(row.get("image_url"))
        image_path = image_dir / safe_file_name(product_id)

        if image_path.exists() and validate_image(image_path):
            ok = True
            reused += 1
        elif url:
            ok = download_image(url, image_path, args.timeout, args.max_retries)
            if ok:
                downloaded += 1
        else:
            ok = False

        if ok:
            row["image_path"] = image_path.as_posix()
            kept_rows.append(row)
        else:
            skipped += 1

    pd.DataFrame(kept_rows, columns=products.columns).to_csv(output_path, index=False)

    print("Image download/validation completed.")
    print(f"Input products: {len(products)}")
    print(f"Products with valid images: {len(kept_rows)} -> {output_path}")
    print(f"Downloaded: {downloaded}")
    print(f"Reused existing: {reused}")
    print(f"Skipped: {skipped}")


if __name__ == "__main__":
    main()
