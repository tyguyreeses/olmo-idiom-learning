#!/usr/bin/env bash
set -euo pipefail

# Use the same persistent Hugging Face cache as checkpoint_0.
export HF_HOME="$HOME/.cache/huggingface"
mkdir -p "$HF_HOME"

# Resolve the project root from this script's location, so it can be launched
# from any current working directory.
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

python - <<'PY'
from pathlib import Path
import yaml
from huggingface_hub import snapshot_download

config_path = Path("configs/checkpoints.yaml")
if not config_path.is_file():
    raise SystemExit(f"Missing checkpoint config: {config_path}")

with config_path.open() as f:
    config = yaml.safe_load(f)

repo = config["model"]["repository"]
checkpoints = config["checkpoints"]
print(f"Downloading {len(checkpoints)} checkpoints from {repo}")

for index, checkpoint in enumerate(checkpoints, start=1):
    checkpoint_id = checkpoint["id"]
    revision_name = checkpoint["revision_name"]
    revision = checkpoint["revision"]
    print(f"\n[{index}/{len(checkpoints)}] {checkpoint_id} ({revision_name})")
    print(f"Pinned revision: {revision}", flush=True)
    path = snapshot_download(repo_id=repo, revision=revision)
    print(f"Cached at: {path}", flush=True)

print("\nAll configured checkpoints are cached.")
PY
