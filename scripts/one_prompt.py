from pathlib import Path
import yaml
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

with Path("configs/checkpoints_olmo2_13b.yaml").open() as f:
    config = yaml.safe_load(f)
checkpoint = config["checkpoints"][0]
repo = checkpoint.get("repository", config["model"]["repository"])
revision = checkpoint["revision"]

prompt = "Write a short poem about beans."
output_file = Path("outputs/response.txt")
output_file.parent.mkdir(parents=True, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU is available. Submit this script as a GPU Slurm job.")

# local_files_only ensures the compute job uses the already-downloaded cache.
tokenizer = AutoTokenizer.from_pretrained(
    repo, revision=revision, local_files_only=True
)
model = AutoModelForCausalLM.from_pretrained(
    repo,
    revision=revision,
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
        max_new_tokens=100,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
response = tokenizer.decode(
    generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
).strip()

output_file.write_text(response + "\n", encoding="utf-8")
print(f"Saved response to {output_file}")
print(response)
