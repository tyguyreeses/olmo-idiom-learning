from pathlib import Path
import csv
import gc
import yaml
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

# Evaluate explicitly eligible entries, including approved refs with unresolved identity.
manifest_path = Path("configs/checkpoints_olmo2_13b.yaml")
prompt = "write me a poem about beans"
output_file = Path("outputs/bean_poem_comparison_v2.csv")
output_file.parent.mkdir(parents=True, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU is available. Submit this script as a GPU Slurm job.")

fieldnames = [
    "model",
    "checkpoint_id",
    "revision_name",
    "revision",
    "training_stage",
    "training_step",
    "training_tokens",
    "requested_role",
    "identity_status",
    "artifact_equivalence_group",
    "prompt",
    "max_new_tokens",
    "do_sample",
    "output",
]
max_new_tokens = 100
do_sample = False

with manifest_path.open(encoding="utf-8") as config_file:
    config = yaml.safe_load(config_file)
default_repo = config["model"]["repository"]

with output_file.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    f.flush()

    for checkpoint in config["checkpoints"]:
        if checkpoint.get("evaluation_eligible", False) is not True:
            print(f"Skipping ineligible entry {checkpoint['id']}", flush=True)
            continue

        repo = checkpoint.get("repository", default_repo)
        revision = checkpoint["revision"]
        model_label = f"{repo}@{checkpoint['revision_name']}"

        print(f"Loading {model_label}", flush=True)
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

        inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(
            generated[0, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

        writer.writerow({
            "model": repo,
            "checkpoint_id": checkpoint["id"],
            "revision_name": checkpoint["revision_name"],
            "revision": revision,
            "training_stage": checkpoint["training_stage"],
            "training_step": checkpoint.get("training_step"),
            "training_tokens": checkpoint.get("training_tokens"),
            "requested_role": checkpoint.get("requested_role"),
            "identity_status": checkpoint.get("identity_status"),
            "artifact_equivalence_group": checkpoint.get("artifact_equivalence_group"),
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "output": response,
        })
        f.flush()
        print(f"Generated output for {model_label}", flush=True)

        del model, tokenizer, inputs, generated
        gc.collect()
        torch.cuda.empty_cache()

print(f"Saved comparison CSV to {output_file}")
