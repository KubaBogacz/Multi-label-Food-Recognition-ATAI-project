"""Report which critical allergens are present in the currently referenced metadata splits."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config


def load_metadata_class_ids(files: Iterable[str]) -> Set[int]:
    class_ids: Set[int] = set()
    for path in files:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as handle:
            for raw in handle:
                parts = raw.strip().split()
                if len(parts) == 2:
                    class_ids.add(int(parts[1]))
    return class_ids


def load_class_names(path: str) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            parts = raw.strip().split('\t')
            if len(parts) == 2:
                name, class_id = parts
                mapping[int(class_id)] = name
    return mapping


def load_class_ingredients(path: str) -> Dict[str, List[int]]:
    mapping: Dict[str, List[int]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            parts = raw.strip().split()
            if len(parts) > 1:
                class_name = parts[0]
                ingredient_flags = [int(x) for x in parts[1:]]
                mapping[class_name] = ingredient_flags
    return mapping


def load_ingredient_names(path: str) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            parts = raw.strip().split('\t')
            if len(parts) == 2:
                idx, name = parts
                mapping[int(idx)] = name
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="List critical allergens present in metadata")
    parser.add_argument(
        "--metadata",
        nargs="*",
        default=[config.TRAIN_FILE, config.VAL_FILE, config.TEST_FILE],
        help="Metadata txt files to analyse (default: current config splits)",
    )
    args = parser.parse_args()

    metadata_paths = [os.path.abspath(p) for p in args.metadata if os.path.exists(p)]
    if not metadata_paths:
        raise SystemExit("No metadata files found. Provide --metadata paths.")

    class_ids = load_metadata_class_ids(metadata_paths)
    class_names = load_class_names(config.CLASS_LIST)
    class_ingredients = load_class_ingredients(config.CLASS_INGREDIENT)
    ingredient_names = load_ingredient_names(config.INGREDIENT_LIST)

    present: Dict[int, Set[str]] = {}
    for class_id in class_ids:
        class_name = class_names.get(class_id)
        if not class_name:
            continue
        ingredient_flags = class_ingredients.get(class_name)
        if not ingredient_flags:
            continue
        for allergen_id in config.CRITICAL_ALLERGEN_IDS:
            if allergen_id < len(ingredient_flags) and ingredient_flags[allergen_id] == 1:
                present.setdefault(allergen_id, set()).add(class_name)

    missing_ids = [aid for aid in config.CRITICAL_ALLERGEN_IDS if aid not in present]

    print(f"Analysed {len(metadata_paths)} metadata files.")
    print(f"Unique classes in scope: {len(class_ids)}")
    print("\nCritical allergens present:")
    for allergen_id, class_set in sorted(present.items()):
        name = config.CRITICAL_ALLERGEN_IDS[allergen_id]
        print(f"  - {allergen_id:>3} | {name:<20} | classes={len(class_set)}")

    if missing_ids:
        print("\nCritical allergens missing in local data:")
        for allergen_id in missing_ids:
            print(f"  - {allergen_id:>3} | {config.CRITICAL_ALLERGEN_IDS[allergen_id]}")

    print("\nSuggested config dictionary (local-only):")
    print("CRITICAL_ALLERGEN_IDS = {")
    for allergen_id in sorted(present):
        name = ingredient_names.get(allergen_id, config.CRITICAL_ALLERGEN_IDS[allergen_id])
        print(f"    {allergen_id}: '{name}',")
    print("}")


if __name__ == "__main__":
    main()
