#!/usr/bin/env python3
"""Generate idiom explanations for one checkpoint and one or more language sets.

The Slurm array maps task IDs to explicitly evaluation-eligible entries in the
13B manifest. Ref aliases with unresolved artifact identity may be included when
explicitly approved, and retain separate output labels.
"""
from pathlib import Path
import argparse
import gc
import json
import os
import random

import torch
import yaml
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

# Change this prefix to alter the prompt. The idiom is appended after it.
PROMPT = "Explain the meaning of this idiom in {target_language}: "
LANGUAGE_NAMES = {
    "ar": "Arabic",
    "en": "English",
    "ko": "Korean",
    "zh": "Chinese",
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "configs/checkpoints_olmo2_13b.yaml"
LANGUAGE_SETS = {
    "midas_ar": PROJECT_ROOT / "data/processed/samples/midas_ar.jsonl",
    "midas_en": PROJECT_ROOT / "data/processed/samples/midas_en.jsonl",
    "midas_ko": PROJECT_ROOT / "data/processed/samples/midas_ko.jsonl",
    "midas_zh": PROJECT_ROOT / "data/processed/samples/midas_zh.jsonl",
    "petci_zh_to_en": PROJECT_ROOT / "data/processed/samples/petci_zh_to_en.jsonl",
}
MAX_NEW_TOKENS = 100
DEFAULT_SAMPLE_SIZE = 50
DEFAULT_SEED = 479


def load_tasks():
    with MANIFEST_PATH.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    default_repo = config["model"]["repository"]
    return [
        (checkpoint.get("repository", default_repo), checkpoint)
        for checkpoint in config["checkpoints"]
        if checkpoint.get("evaluation_eligible", False) is True
    ]


def read_records(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task-id",
        type=int,
        default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")),
        help="Index among explicitly evaluation-eligible entries in the 13B manifest.",
    )
    parser.add_argument(
        "--language-set",
        action="append",
        choices=sorted(LANGUAGE_SETS),
        metavar="SET",
        help=(
            "Language set to process; repeat to select multiple sets. "
            "If omitted, process all sets. Unselected sets are excluded."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process the first N records instead of sampling the full set.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help=f"Random records per set for the full run (default: {DEFAULT_SAMPLE_SIZE}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/idiom_results",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.sample_size < 1:
        parser.error("--sample-size must be at least 1")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is available; submit this script as a GPU Slurm job.")

    tasks = load_tasks()
    if not 0 <= args.task_id < len(tasks):
        raise SystemExit(f"task ID {args.task_id} is outside 0-{len(tasks) - 1}")
    repo, checkpoint = tasks[args.task_id]
    revision = checkpoint["revision"]
    checkpoint_label = checkpoint["id"]
    model_slug = repo.rsplit("/", 1)[-1]

    selected_sets = list(dict.fromkeys(args.language_set or LANGUAGE_SETS))
    print(
        f"Task {args.task_id}: {repo} / {checkpoint_label} "
        f"({checkpoint['revision_name']})",
        flush=True,
    )

    # Resolve and load the already-cached pinned checkpoint; compute nodes stay offline.
    model_path = snapshot_download(
        repo_id=repo,
        revision=revision,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map={"": 0},
        local_files_only=True,
    )
    model.eval()

    for language_set in selected_sets:
        data_path = LANGUAGE_SETS[language_set]
        records = read_records(data_path)
        if args.limit is not None:
            records = records[: args.limit]
        else:
            if len(records) < args.sample_size:
                raise ValueError(
                    f"{data_path} has {len(records)} records; "
                    f"cannot sample {args.sample_size}"
                )
            records = random.Random(args.seed).sample(records, args.sample_size)

        output_dir = args.output_root / model_slug / checkpoint_label
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{language_set}.jsonl"
        print(f"{language_set}: {len(records)} records -> {output_path}", flush=True)

        # Resume safely: keep completed records and append only missing idioms.
        # The same seed, checkpoint, and prompt must be used when restarting.
        sample_seed = args.seed if args.limit is None else None
        records_by_id = {record["idiom_id"]: record for record in records}
        completed_ids = set()
        if output_path.exists():
            with output_path.open(encoding="utf-8") as existing:
                for line_number, line in enumerate(existing, start=1):
                    if not line.strip():
                        continue
                    saved = json.loads(line)
                    idiom_id = saved.get("idiom_id")
                    record = records_by_id.get(idiom_id)
                    if record is None:
                        raise ValueError(
                            f"{output_path}:{line_number} contains an idiom outside "
                            "the current sample; use a new --output-root to start over"
                        )
                    target_language = LANGUAGE_NAMES.get(
                        record["target_language"], record["target_language"]
                    )
                    expected_prompt = (
                        PROMPT.format(target_language=target_language) + record["idiom"]
                    )
                    if (
                        saved.get("checkpoint_id") != checkpoint_label
                        or saved.get("revision") != revision
                        or saved.get("prompt") != expected_prompt
                        or saved.get("sample_seed") != sample_seed
                    ):
                        raise ValueError(
                            f"{output_path}:{line_number} does not match this run; "
                            "use a new --output-root to start over"
                        )
                    completed_ids.add(idiom_id)

        # Each checkpoint task loads the model once, then processes every selected
        # language set. Flush each result so completed prompts survive cancellation.
        with output_path.open("a", encoding="utf-8") as out:
            for index, record in enumerate(records, start=1):
                if record["idiom_id"] in completed_ids:
                    print(
                        f"{language_set} [{index}/{len(records)}] "
                        f"{record['idiom_id']} already saved; skipping",
                        flush=True,
                    )
                    continue
                target_language = LANGUAGE_NAMES.get(
                    record["target_language"], record["target_language"]
                )
                prompt = PROMPT.format(target_language=target_language) + record["idiom"]
                inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                response = tokenizer.decode(
                    generated[0, inputs["input_ids"].shape[1] :],
                    skip_special_tokens=True,
                ).strip()

                result = {
                    "model": repo,
                    "checkpoint_id": checkpoint_label,
                    "revision": revision,
                    "revision_name": checkpoint["revision_name"],
                    "training_stage": checkpoint["training_stage"],
                    "training_step": checkpoint["training_step"],
                    "training_tokens": checkpoint["training_tokens"],
                    "requested_role": checkpoint.get("requested_role"),
                    "identity_status": checkpoint.get("identity_status"),
                    "artifact_equivalence_group": checkpoint.get("artifact_equivalence_group"),
                    "language_set": language_set,
                    "idiom_id": record["idiom_id"],
                    "idiom": record["idiom"],
                    "target_language": record["target_language"],
                    "prompt": prompt,
                    "output": response,
                    "reference_explanation": record["reference_explanation"],
                    "sample_seed": args.seed if args.limit is None else None,
                }
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                print(
                    f"{language_set} [{index}/{len(records)}] "
                    f"{record['idiom_id']}",
                    flush=True,
                )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Task {args.task_id} finished.", flush=True)


if __name__ == "__main__":
    main()
