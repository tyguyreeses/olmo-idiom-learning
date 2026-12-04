from pathlib import Path
import yaml
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

with Path("configs/checkpoints_olmo2_13b.yaml").open() as f:
    config = yaml.safe_load(f)
checkpoint = config["checkpoints"][0]
repo = checkpoint.get("repository", config["model"]["repository"])
revision = checkpoint["revision"]

prompts = [
    "Write a short poem about beans.",
    "Explain the idiom 'spill the beans' in one sentence.",
    "Why do leaves change color in autumn?",
    "Describe a sunrise in one vivid sentence.",
    "Write a two-sentence story about a helpful robot.",
]
output_file = Path("outputs/responses.txt")
output_file.parent.mkdir(parents=True, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU is available. Submit this script as a GPU Slurm job.")

# Resolve the already-cached checkpoint to a local directory. Compute nodes
# have no direct internet access, so load both tokenizer and model from this path.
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

results = [f"Model: {repo}\nRevision: {revision}\n"]
for index, prompt in enumerate(prompts, start=1):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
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
    results.append(f"Prompt {index}: {prompt}\nResponse: {response}\n")
    print(f"[{index}/{len(prompts)}] {response}")

output_file.write_text("\n".join(results), encoding="utf-8")
print(f"Saved all {len(prompts)} responses to {output_file}")
