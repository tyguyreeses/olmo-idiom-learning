#!/bin/bash
#SBATCH --job-name=olmo-idioms
#SBATCH --array=0-7%1
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gpus=l40s:1
#SBATCH --output=logs/idiom-%A_%a.out
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=tbreese@byu.edu

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniforge3
conda activate olmo-test
export HF_HOME="$HOME/nobackup/autodelete/huggingface"
export HF_HUB_OFFLINE=1

# Each array task selects one checkpoint and processes 50 idioms from each
# of the five separate language-set files.
python scripts/run_idiom_batch.py \
  --sample-size 50 \
  --seed 479 \
  --output-root outputs/idiom_results
