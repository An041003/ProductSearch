from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path


FILES_TO_REMOVE = [
    "product_metadata.json",
    "category_mapping.json",
    "image_features.npy",
    "text_features.npy",
    "faiss_index.bin",
    "faiss_index.index",
]

DIRS_TO_REMOVE = [
    "data/raw",
    "data/processed",
    "data/images",
    "data/indexes",
    "indexes",
    "features",
]

BACKUP_TARGETS = FILES_TO_REMOVE + ["images", "indexes", "features"]


def copy_if_exists(source: Path, backup_dir: Path) -> bool:
    if not source.exists():
        return False
    target = backup_dir / source.name
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)
    return True


def remove_path(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    return True


def recreate_data_dirs(root: Path) -> None:
    for directory in [
        "data/raw/amazon_reviews_2023",
        "data/processed",
        "data/images",
        "data/indexes",
    ]:
        (root / directory).mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely clear old generated dataset files.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--backup", action="store_true", help="Back up old generated files first.")
    group.add_argument("--no-backup", action="store_true", help="Delete old generated files without backup.")
    args = parser.parse_args()

    root = Path.cwd()
    backup_dir: Path | None = None
    backed_up: list[str] = []

    if args.backup:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = root / "backups" / f"old_dataset_{timestamp}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        for target in BACKUP_TARGETS:
            if copy_if_exists(root / target, backup_dir):
                backed_up.append(target)

    removed: list[str] = []
    for directory in DIRS_TO_REMOVE:
        if remove_path(root / directory):
            removed.append(directory)

    for file_name in FILES_TO_REMOVE:
        if remove_path(root / file_name):
            removed.append(file_name)

    for faiss_file in root.glob("*.faiss"):
        if remove_path(faiss_file):
            removed.append(faiss_file.name)

    recreate_data_dirs(root)

    print("Old dataset cleanup completed.")
    print(f"Removed: {', '.join(removed) if removed else 'nothing found'}")
    if backup_dir:
        print(f"Created backup: {backup_dir}")
        print(f"Backed up: {', '.join(backed_up) if backed_up else 'nothing found'}")
    else:
        print("Created backup: no")
    print("Recreated: data/raw/amazon_reviews_2023, data/processed, data/images, data/indexes")


if __name__ == "__main__":
    main()
