"""
MRMUR Formatter Fine-Tuning - Setup Verification

Runs fully offline. Checks the data pipeline first, then (optionally) the
training environment:

  1. Seed files in data/seeds/ load and have the required fields.
  2. Splits build in memory with prepare_data.py and have the right schema.
  3. Splits on disk in data/splits/ (if present) have the right schema and
     match a fresh build (otherwise: re-run prepare_data.py).
  4. Counts per split and per bucket.
  5. Cross-split exact duplicate (input, output) pairs (informational only).
  6. Optional: tinker / tinker_cookbook installed, TINKER_API_KEY set.
     These only warn; they never fail the check.

Usage:
  python3 verify_setup.py
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from prepare_data import (
    EXCLUDED_FROM_TRAIN,
    SEED_DIR,
    SPLIT_DIR,
    build_test,
    build_train,
    build_val,
    load_jsonl,
)


SCRIPT_DIR = Path(__file__).parent
SPLITS = ["train", "val", "test"]
TRAIN_VAL_KEYS = {"messages"}
TEST_KEYS = {"messages", "bucket", "app_category"}
EXPECTED_ROLES = ["system", "user", "assistant"]


def load_dotenv() -> None:
    env_path = SCRIPT_DIR / ".env"
    if not env_path.exists():
        return
    with env_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())


def validate_row(split: str, row: dict[str, Any], line_no: int) -> list[str]:
    """Check one split row against the schema prepare_data.py writes."""
    errors: list[str] = []
    expected_keys = TEST_KEYS if split == "test" else TRAIN_VAL_KEYS
    if set(row) != expected_keys:
        errors.append(
            f"{split}: row {line_no}: expected keys {sorted(expected_keys)}, got {sorted(row)}"
        )

    messages = row.get("messages")
    if not isinstance(messages, list):
        errors.append(f"{split}: row {line_no}: messages must be a list")
        return errors

    roles = [m.get("role") if isinstance(m, dict) else None for m in messages]
    if roles != EXPECTED_ROLES:
        errors.append(f"{split}: row {line_no}: wrong roles {roles}")
        return errors

    for idx, message in enumerate(messages):
        if not isinstance(message.get("content"), str):
            errors.append(f"{split}: row {line_no}: message {idx} content must be a string")
    return errors


def validate_split(split: str, rows: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    for line_no, row in enumerate(rows, 1):
        errors.extend(validate_row(split, row, line_no))
    return errors


def io_pairs(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """(user input, assistant output) pairs of a split."""
    return {(row["messages"][1]["content"], row["messages"][2]["content"]) for row in rows}


def print_errors(errors: list[str], limit: int = 5) -> None:
    for err in errors[:limit]:
        print(f"    ERROR: {err}")
    if len(errors) > limit:
        print(f"    ... {len(errors) - limit} more errors")


def main() -> int:
    load_dotenv()
    errors: list[str] = []
    warnings: list[str] = []

    print("=" * 60)
    print("MRMUR Formatter Fine-Tuning - Setup Verification")
    print("=" * 60)

    # 1. Python version (training needs 3.11+; data checks work on older versions)
    print(f"\n[1/6] Python version: {sys.version.split()[0]}")
    if sys.version_info < (3, 11):
        warnings.append("Python 3.11+ is required for training (tinker / tinker_cookbook)")
        print("  WARNING: Python 3.11+ required for training")
    else:
        print("  OK")

    # 2. Build splits in memory from the seed files
    print(f"\n[2/6] Building splits in memory from {SEED_DIR} ...")
    built: dict[str, list[dict[str, Any]]] = {}
    try:
        built["train"] = build_train()
        built["val"] = build_val()
        built["test"] = build_test()
    except Exception as exc:  # seed file missing, bad JSON, missing keys
        errors.append(f"could not build splits from seeds: {exc}")
        print(f"  FAIL: {exc}")

    if len(built) == len(SPLITS):
        for split in SPLITS:
            split_errors = validate_split(split, built[split])
            status = "OK" if not split_errors else "BAD SCHEMA"
            print(f"  {split}: {len(built[split])} rows built - {status}")
            print_errors(split_errors)
            errors.extend(split_errors)

    # 3. Splits on disk
    print(f"\n[3/6] Splits on disk in {SPLIT_DIR} ...")
    on_disk: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        path = SPLIT_DIR / f"{split}.jsonl"
        if not path.exists():
            warnings.append(f"{path.name} not found - run: python3 prepare_data.py")
            print(f"  {split}: NOT FOUND (run: python3 prepare_data.py)")
            continue
        rows = load_jsonl(path)
        on_disk[split] = rows
        split_errors = validate_split(split, rows)
        if split in built and rows != built[split]:
            split_errors.append(
                f"{split}: file on disk does not match a fresh build from data/seeds "
                "- re-run: python3 prepare_data.py"
            )
        status = "OK" if not split_errors else "PROBLEM"
        print(f"  {split}: {len(rows)} rows - {status}")
        print_errors(split_errors)
        errors.extend(split_errors)

    # 4. Counts per split and per bucket
    print("\n[4/6] Counts per split and per bucket")
    splits = built if len(built) == len(SPLITS) else on_disk
    try:
        train_files = sorted(
            p for p in SEED_DIR.glob("*.jsonl") if p.name not in EXCLUDED_FROM_TRAIN
        )
        # Train rows carry no bucket field; the bucket is the seed file name.
        train_buckets = Counter({p.stem: len(load_jsonl(p)) for p in train_files})
        val_buckets = Counter(
            str(row.get("bucket")) for row in load_jsonl(SEED_DIR / "validation.jsonl")
        )
    except Exception as exc:
        train_buckets, val_buckets = Counter(), Counter()
        warnings.append(f"bucket counts skipped: {exc}")
    test_buckets = Counter(str(row.get("bucket")) for row in splits.get("test", []))

    for split, buckets in [("train", train_buckets), ("val", val_buckets), ("test", test_buckets)]:
        total = len(splits[split]) if split in splits else sum(buckets.values())
        print(f"  {split}: {total} rows")
        for bucket in sorted(buckets):
            print(f"    {bucket:22s} {buckets[bucket]:5d}")

    # 5. Cross-split exact duplicates (informational, not a failure)
    print("\n[5/6] Cross-split exact duplicate (input, output) pairs (informational)")
    if all(split in splits for split in SPLITS):
        pairs = {split: io_pairs(splits[split]) for split in SPLITS}
        for left, right in [("train", "val"), ("train", "test"), ("val", "test")]:
            print(f"  {left}/{right}: {len(pairs[left] & pairs[right])}")
    else:
        print("  skipped (splits not available)")

    # 6. Optional training environment
    print("\n[6/6] Training environment (optional, warnings only)")
    try:
        import tinker  # noqa: F401

        print(f"  tinker: OK ({getattr(tinker, '__version__', 'installed')})")
    except Exception as exc:
        warnings.append(f"tinker not importable ({exc}) - run: bash setup.sh")
        print("  tinker: NOT INSTALLED (needed only for train.py / evaluate.py)")
    try:
        import tinker_cookbook  # noqa: F401

        print("  tinker_cookbook: OK")
    except Exception as exc:
        warnings.append(f"tinker_cookbook not importable ({exc}) - run: bash setup.sh")
        print("  tinker_cookbook: NOT INSTALLED (needed only for train.py / evaluate.py)")
    api_key = os.environ.get("TINKER_API_KEY")
    if api_key and api_key not in {"your-key-here", "your-api-key-here"}:
        print("  TINKER_API_KEY: set")
    else:
        warnings.append("TINKER_API_KEY not set or still a placeholder (needed only for training)")
        print("  TINKER_API_KEY: NOT SET (needed only for train.py / evaluate.py)")

    # Summary
    print("\n" + "=" * 60)
    if errors:
        print(f"FAIL - {len(errors)} error(s):")
        for err in errors:
            print(f"  - {err}")
    elif warnings:
        print(f"Data checks passed, with {len(warnings)} warning(s):")
        for warning in warnings:
            print(f"  - {warning}")
    else:
        print("ALL CHECKS PASSED - ready for fine-tuning")
    print("=" * 60)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
