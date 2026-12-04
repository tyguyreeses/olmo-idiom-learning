#!/usr/bin/env bash
set -euo pipefail

# Use ORC user scratch for the active model cache. It is not backed up and
# unused files are auto-deleted after 12 weeks; retain important results in home.
export HF_HOME="$HOME/nobackup/autodelete/huggingface"
mkdir -p "$HF_HOME"

# Resolve the project root from this script's location, so it can be launched
# from any current working directory.
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
CONFIG_PATH="${1:-configs/checkpoints_olmo2_13b.yaml}"
if [[ "$CONFIG_PATH" != /* ]]; then
    CONFIG_PATH="$PROJECT_ROOT/$CONFIG_PATH"
fi
export CHECKPOINT_CONFIG_PATH="$CONFIG_PATH"

python - <<'PY'
import os
from pathlib import Path
import yaml
from huggingface_hub import snapshot_download

config_path = Path(os.environ["CHECKPOINT_CONFIG_PATH"])
if not config_path.is_file():
    raise SystemExit(f"Missing checkpoint config: {config_path}")

with config_path.open() as f:
    config = yaml.safe_load(f)

default_repo = config["model"]["repository"]
checkpoints = [
    checkpoint for checkpoint in config["checkpoints"]
    if checkpoint.get("evaluation_eligible", False) is True
]
print(f"Downloading {len(checkpoints)} explicitly evaluation-eligible manifest entries")

for index, checkpoint in enumerate(checkpoints, start=1):
    repo = checkpoint.get("repository", default_repo)
    checkpoint_id = checkpoint["id"]
    revision_name = checkpoint["revision_name"]
    revision = checkpoint["revision"]
    print(f"\n[{index}/{len(checkpoints)}] {repo} / {checkpoint_id} ({revision_name})")
    print(f"Pinned revision: {revision}", flush=True)
    path = snapshot_download(repo_id=repo, revision=revision)
    print(f"Cached at: {path}", flush=True)

print("\nAll explicitly evaluation-eligible manifest entries are cached.")
PY
