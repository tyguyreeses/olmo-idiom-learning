#!/bin/bash
#SBATCH --job-name=olmo-bean-compare
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --gpus=l40s:1
#SBATCH --output=logs/bean-compare-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=tbreese@byu.edu

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniforge3
conda activate olmo-test
export HF_HOME="$HOME/nobackup/autodelete/huggingface"
export HF_HUB_OFFLINE=1
python scripts/compare_models_beans.py
