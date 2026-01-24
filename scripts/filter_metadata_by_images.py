"""Filter metadata splits so they only reference images that actually exist.

Usage example:
    python scripts/filter_metadata_by_images.py \
        --input data/metadata/train_finetune_v2.txt \
        --output data/metadata/train_local.txt \
        --images-root data/images
"""
from __future__ import annotations

import argparse
import os
from typing import Iterable, Tuple


def parse_metadata_line(line: str) -> Tuple[str, str]:
    """Split a metadata line into (relative_path, class_id)."""
    parts = line.strip().split()
    if len(parts) != 2:
        raise ValueError(f"Malformed metadata entry: {line!r}")
    return parts[0], parts[1]


def iter_metadata_entries(path: str) -> Iterable[Tuple[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            yield parse_metadata_line(raw)


def filter_metadata(input_path: str, output_path: str, images_root: str, limit: int | None) -> None:
    images_root = os.path.abspath(images_root)
    kept = 0
    missing = 0

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as dst:
        for rel_path, class_id in iter_metadata_entries(input_path):
            full_path = os.path.join(images_root, rel_path)
            if os.path.exists(full_path):
                dst.write(f"{rel_path} {class_id}\n")
                kept += 1
                if limit is not None and kept >= limit:
                    break
            else:
                missing += 1

    print(
        f"Completed filtering: kept={kept} entries, missing={missing} missing files. "
        f"Output -> {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter metadata by available images")
    parser.add_argument("--input", required=True, help="Original metadata txt file")
    parser.add_argument("--output", required=True, help="Path for filtered metadata")
    parser.add_argument(
        "--images-root",
        default="data/images",
        help="Directory that contains the actual images (default: data/images)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of samples to keep (after filtering)",
    )

    args = parser.parse_args()
    filter_metadata(args.input, args.output, args.images_root, args.limit)


if __name__ == "__main__":
    main()
