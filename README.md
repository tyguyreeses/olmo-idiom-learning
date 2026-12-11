# OLMo Idiom Comprehension Study

This project studies how idiom understanding changes across OLMo-2 13B training. It generates explanations for the same sampled idioms at multiple checkpoints, scores the explanations, and compares performance by checkpoint and language.

## Research goals

The main question is when idiom comprehension becomes reliable during training. The analysis also compares language-level performance and looks for changes across pretraining, Stage 2 mid-training, and post-training. Scores across languages should be interpreted cautiously: reference-free judge calibration may differ by language, so compare checkpoints within each language first.

## Study design and current status

- **Model:** OLMo-2 13B, with checkpoints listed in `configs/checkpoints_olmo2_13b.yaml`.
- **Active data:** 200 MIDAS idioms—50 each in English, Arabic, Korean, and Chinese.
- **Checkpoint coverage:** 11 evaluation labels and 2,200 ratings (11 per idiom).
- **Score-based evaluation:** Reference-free scoring with `gpt-4o-mini`; one API call scores all checkpoint explanations for an idiom. Scores are 0–10, and derived score ranks may tie.
- **Direct-ranking evaluations:** Separate reference-free and reference-based runs rank all 11 candidates uniquely (rank 1 is best) in one API call per idiom and condition.
- **Completed evaluations:** The score source is `outputs/score_based/idiom_evaluations_reference_free.jsonl`. The two ranking sources are under `outputs/rank_based/`; analysis outputs are stored separately by condition.
- **PETCI:** The normalizer and sampling utilities support PETCI, but it is not part of this completed evaluation.

## Checkpoint relationships

The YAML manifest records immutable revisions and defines the plotting order. Stage 2 ingredient runs are parallel branches from the Stage 1 endpoint, not consecutive steps on a single trajectory. SFT, DPO, and RLVR Instruct are post-training stages and should not be treated as further Stage 1 pretraining checkpoints.

`stage2_main_average_candidate` has unresolved identity: its revision is shared with the nominal `stage2_ingredient2_step4000_ref` label. Numeric tables retain both labels; plots omit the duplicate alias. The branch graphs show the four ingredient endpoints at one shared “Ingredients” category and converge at the candidate for visualization, not as confirmation that it is the official average model. See `reports/olmo2_13b_checkpoint_verification.md` for details.

## End-to-end workflow

### 1. Normalize source datasets

Place the supplied MIDAS and PETCI source files in the expected `data/` locations, then run:

```bash
python scripts/normalize_datasets.py
```

The script writes normalized JSONL files, rejected-record details, and a summary under `data/processed/`. Source files are not modified. Text is trimmed and Unicode-normalized; invalid records are reported rather than silently discarded.

### 2. Make reproducible samples

```bash
python scripts/sample.py
```

This creates equally sized language/task cohorts under `data/processed/samples/` and records the seed and selected IDs in `summary.json`. The completed checkpoint batch used 50 idioms per MIDAS language with seed `479`.

### 3. Generate checkpoint explanations

On the BYU cluster, the Slurm array in `jobs/idiom_array_13b.sbatch` maps task IDs to eligible checkpoints in the YAML manifest:

```bash
sbatch jobs/idiom_array_13b.sbatch
```

The job runs `scripts/run_idiom_batch.py`, uses the same prompt and generation settings across checkpoints, and writes JSONL results under `outputs/idiom_results/`. Each row includes the idiom, generated explanation, language, and checkpoint metadata. For local testing or options, use:

```bash
python scripts/run_idiom_batch.py --help
```

Cluster setup and usage notes are in `BYU_SUPERCOMPUTER_GUIDE.md`.

### 4. Merge and score outputs

Merge and validate the per-checkpoint generation files:

```bash
python scripts/merge_idiom_results.py
```

This writes `outputs/idiom_results_merged.jsonl` and `.csv`. The completed reference-free evaluation can be resumed or reproduced with an OpenAI API key available in the environment:

```bash
python scripts/evaluate_idiom_outputs.py \
  --input outputs/idiom_results_merged.jsonl \
  --output outputs/score_based/idiom_evaluations_reference_free.jsonl \
  --model gpt-4o-mini
```

Completed idioms in the output are skipped. Keep different evaluation modes or judge models in separate output files. Use `--language-set` to restrict a run and `--limit` for a small test; see the script's `--help` for all options.

Direct rankings can be evaluated in either condition, with separate resumable outputs:

```bash
python scripts/evaluate_idiom_rankings.py --mode reference_free
python scripts/evaluate_idiom_rankings.py --mode reference_based
```

### 5. Analyze and visualize

```bash
python scripts/generate_graphs.py --no-show
```

The analyzer validates the score-based evaluation JSONL, reports coverage and descriptive statistics, creates plots under `outputs/score_based/analysis/figures/`, and writes tables and embedded figures to `outputs/score_based/analysis/results.md`. Plot filenames and the report are overwritten on each run. Omit `--no-show` to display plots interactively.

To create the same plot types using mean ranks for both ranking modes, run:

```bash
python scripts/generate_graphs.py --measure rank --ranking-mode both --no-show
```

Reference-free and reference-based ranking reports and figures are kept separately under `outputs/rank_based/analysis/reference_free/` and `outputs/rank_based/analysis/reference_based/`. Rank 1 is best; lower mean rank is better. Since each idiom receives a complete 1–11 ranking, averaging ranks over all checkpoints for an idiom always yields 6; those fixed aggregates are not informative language comparisons.

Each score or ranking analysis produces 14 plot types. Some rank plots are fixed by the complete-ranking design and should not be interpreted as performance differences. Language colors are **blue** (English), **orange** (Arabic), **green** (Korean), and **red** (Chinese); branch-graph colors identify ingredients instead.

### 6. Prepare figures used in the paper

After generating the score and ranking analyses, create compact main-text figures and copy the supplementary figures into `useful_figures/`:

```bash
python scripts/create_paper_figures.py
```

The script is optional for compiling the paper; `reports/paper.tex` uses the PNGs it creates. The Results section uses compact, single-column figures, while additional checkpoint and branch plots appear in the appendix. Compile from `reports/` so the bibliography and `../useful_figures/` image paths resolve correctly (ACL style files are also required), for example:

```bash
cd reports
latexmk -pdf paper.tex
```

## Data and scoring notes

- The idiom language and the requested explanation language are distinct fields in the normalized data; this matters especially for PETCI's Chinese-idiom-to-English task.
- Reference definitions are retained in the evaluation records for later analysis, but are withheld from the reference-free judge.
- The score-based judge returns structured scores without rationales; its derived ranks are separate from the rank-only evaluations. Rank-only results use a unique 1–11 ordering and are stored under `outputs/rank_based/`.
- Pooled scores are descriptive and can combine language differences with checkpoint differences. Language-specific comparisons are the primary interpretation.
- The checkpoint YAML—not alphabetical order—sets the checkpoint order in plots.

## Key files

| Path | Purpose |
|---|---|
| `scripts/normalize_datasets.py`, `scripts/sample.py` | Dataset normalization and reproducible sampling |
| `configs/checkpoints_olmo2_13b.yaml` | Checkpoint inventory, revisions, eligibility, and order |
| `scripts/run_idiom_batch.py` | Checkpoint explanation generation |
| `jobs/idiom_array_13b.sbatch` | Slurm array for generation |
| `scripts/merge_idiom_results.py` | Generation-output validation and merge |
| `scripts/evaluate_idiom_outputs.py` | Resumable reference-free scoring |
| `scripts/evaluate_idiom_rankings.py` | Resumable reference-free or reference-based unique rankings |
| `scripts/generate_graphs.py` | Score- and rank-based evaluation validation, statistics, and plots |
| `scripts/create_paper_figures.py` | Creates compact paper figures and copies appendix figures |
| `outputs/score_based/idiom_evaluations_reference_free.jsonl` | Completed score-based evaluation data |
| `outputs/score_based/analysis/results.md` | Score-based statistical summary and embedded plots |
| `outputs/rank_based/` | Separate rank-only evaluation and analysis files |
| `reports/paper.tex`, `reports/references.bib` | Paper draft and bibliography |
| `useful_figures/` | Curated main-text and appendix figures referenced by `reports/paper.tex` |
| `reports/olmo2_13b_checkpoint_verification.md` | Checkpoint verification notes |
