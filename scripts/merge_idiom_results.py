#!/usr/bin/env python3
"""Merge the completed idiom batch into validated JSONL and CSV datasets.

Only manifest-eligible checkpoint labels and the four MIDAS language sets are
included. Other JSONL files under the input root (for example, a stale partial
smoke-test output) are ignored.
"""
import argparse
import csv
import json
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "configs/checkpoints_olmo2_13b.yaml"
DEFAULT_INPUT_ROOT = PROJECT_ROOT / "outputs/idiom_results"
DEFAULT_JSONL = PROJECT_ROOT / "outputs/idiom_results_merged.jsonl"
DEFAULT_CSV = PROJECT_ROOT / "outputs/idiom_results_merged.csv"
LANGUAGE_SETS = ("midas_ar", "midas_en", "midas_ko", "midas_zh")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--jsonl-output", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--csv-output", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--sample-size", type=int, default=50)
    args = parser.parse_args()

    with MANIFEST_PATH.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    default_repo = config["model"]["repository"]
    checkpoints = [
        checkpoint
        for checkpoint in config["checkpoints"]
        if checkpoint.get("evaluation_eligible") is True
    ]

    rows = []
    seen = set()
    expected_paths = set()
    for checkpoint in checkpoints:
        repo = checkpoint.get("repository", default_repo)
        model_slug = repo.rsplit("/", 1)[-1]
        for language_set in LANGUAGE_SETS:
            path = (
                args.input_root
                / model_slug
                / checkpoint["id"]
                / f"{language_set}.jsonl"
            )
            expected_paths.add(path.resolve())
            if not path.is_file():
                raise FileNotFoundError(f"Missing expected results file: {path}")

            file_rows = []
            with path.open(encoding="utf-8") as f:
                for line_number, line in enumerate(f, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
                    if row.get("checkpoint_id") != checkpoint["id"]:
                        raise ValueError(f"Unexpected checkpoint ID at {path}:{line_number}")
                    if row.get("language_set") != language_set:
                        raise ValueError(f"Unexpected language set at {path}:{line_number}")
                    key = (checkpoint["id"], language_set, row.get("idiom_id"))
                    if key in seen:
                        raise ValueError(f"Duplicate result {key} at {path}:{line_number}")
                    seen.add(key)
                    file_rows.append(row)

            if len(file_rows) != args.sample_size:
                raise ValueError(
                    f"{path} has {len(file_rows)} rows; expected {args.sample_size}"
                )
            rows.extend(file_rows)

    extras = sorted(
        path for path in args.input_root.rglob("*.jsonl")
        if path.resolve() not in expected_paths
    )

    args.jsonl_output.parent.mkdir(parents=True, exist_ok=True)
    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    with args.jsonl_output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with args.csv_output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Merged {len(rows)} results from {len(expected_paths)} expected files.")
    print(f"JSONL: {args.jsonl_output}")
    print(f"CSV:   {args.csv_output}")
    if extras:
        print("Ignored unexpected JSONL files:")
        for path in extras:
            print(f"  {path}")


if __name__ == "__main__":
    main()
