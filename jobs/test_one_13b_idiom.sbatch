#!/bin/bash
#SBATCH --job-name=olmo-13b-idiom-test
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --gpus=l40s:1
#SBATCH --output=logs/idiom-13b-test-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tbreese@byu.edu

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniforge3
conda activate olmo-test
export HF_HOME="$HOME/nobackup/autodelete/huggingface"
export HF_HUB_OFFLINE=1

# One idiom on the verified 13B Stage 1 endpoint (manifest task ID 1).
python scripts/run_idiom_batch.py \
  --task-id 1 \
  --language-set midas_en \
  --limit 1 \
  --output-root outputs/idiom_test_13b_endpoint
