#!/bin/bash
#SBATCH --job-name=olmo-13b-idioms
#SBATCH --array=0-10%1
#SBATCH --partition=m13l,m13h
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH --output=logs/idiom-13b-%A_%a.out
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=tbreese@byu.edu

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniforge3
conda activate olmo-test
export HF_HOME="$HOME/nobackup/autodelete/huggingface"
export HF_HUB_OFFLINE=1

# Optional script arguments select language sets; with none, all sets run.
LANGUAGE_SET_ARGS=()
for language_set in "$@"; do
  LANGUAGE_SET_ARGS+=(--language-set "$language_set")
done

# Each task (IDs 0-10) selects one explicitly eligible 13B manifest label and
# processes 50 idioms from each selected language-set file. Two labels share a SHA.
python scripts/run_idiom_batch.py "${LANGUAGE_SET_ARGS[@]}" \
  --sample-size 50 \
  --seed 479 \
  --output-root outputs/idiom_results
