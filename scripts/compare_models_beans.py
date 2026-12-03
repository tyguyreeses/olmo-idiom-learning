from pathlib import Path
import csv
import gc
import yaml
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

# Compare the terminal Stage 1 checkpoint for each model. The 7B manifest's
# last entry is checkpoint_7; the 13B manifest's last entry is checkpoint_8.
manifest_paths = [
    Path("configs/checkpoints.yaml"),
    Path("configs/checkpoints_olmo2_13b.yaml"),
]
prompt = "write me a poem about beans"
output_file = Path("outputs/bean_poem_comparison.csv")
output_file.parent.mkdir(parents=True, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU is available. Submit this script as a GPU Slurm job.")

with output_file.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["model", "output"])
    writer.writeheader()
    f.flush()

    for manifest_path in manifest_paths:
        with manifest_path.open() as config_file:
            config = yaml.safe_load(config_file)

        repo = config["model"]["repository"]
        checkpoint = config["checkpoints"][-1]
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
            local_files_only=True,
        ).to("cuda")
        model.eval()

        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(
            generated[0, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

        writer.writerow({"model": model_label, "output": response})
        f.flush()
        print(f"Generated output for {model_label}", flush=True)

        del model, tokenizer, inputs, generated
        gc.collect()
        torch.cuda.empty_cache()

print(f"Saved comparison CSV to {output_file}")
