# Evaluation analysis

- Input: `/Users/tylerreese/Desktop/CS479/olmo-idiom-learning/outputs/rank_based/idiom_rankings_reference_free.jsonl`
- Checkpoint order: `/Users/tylerreese/Desktop/CS479/olmo-idiom-learning/configs/checkpoints_olmo2_13b.yaml`
- Evaluation mode: `reference_free_ranking`; judge: `gpt-4o-mini`
- Coverage: 200 idioms, 2,200 evaluations, 11 checkpoints, 4 languages.

Rank 1 is best; lower mean rank indicates better relative performance. Each idiom is a separate complete ranking. Since ranks 1–11 are assigned once per idiom, the mean rank averaged across all checkpoints is fixed at 6; interpret checkpoint-level means instead.

Best checkpoint by mean rank: `rlvr_instruct_final` (3.205).

## Mean rank by checkpoint

| Checkpoint | N | Mean | Median | SD |
|---|---|---|---|---|
| stage1_mid_2500B | 200 | 9.625 | 10.50 | 2.082 |
| stage1_endpoint_5001B | 200 | 7.810 | 8.00 | 2.744 |
| stage2_ingredient1_endpoint | 200 | 5.950 | 6.00 | 2.727 |
| stage2_ingredient2_endpoint | 200 | 6.365 | 6.00 | 2.576 |
| stage2_ingredient3_endpoint | 200 | 6.610 | 7.00 | 2.730 |
| stage2_ingredient4_endpoint | 200 | 6.610 | 7.00 | 2.863 |
| stage2_main_average_candidate | 200 | 5.935 | 6.00 | 2.554 |
| stage2_ingredient2_step4000_ref | 200 | 6.035 | 6.00 | 2.706 |
| sft_final | 200 | 4.470 | 4.00 | 2.801 |
| dpo_final | 200 | 3.385 | 2.00 | 2.617 |
| rlvr_instruct_final | 200 | 3.205 | 2.00 | 2.440 |

## Mean rank by checkpoint and language

| Language | stage1_mid_2500B | stage1_endpoint_5001B | stage2_ingredient1_endpoint | stage2_ingredient2_endpoint | stage2_ingredient3_endpoint | stage2_ingredient4_endpoint | stage2_main_average_candidate | stage2_ingredient2_step4000_ref | sft_final | dpo_final | rlvr_instruct_final |
|---|---|---|---|---|---|---|---|---|---|---|---|
| English | 8.960 | 7.900 | 5.980 | 6.520 | 5.800 | 7.840 | 7.080 | 7.100 | 3.260 | 3.040 | 2.520 |
| Arabic | 9.640 | 9.160 | 5.480 | 5.160 | 6.040 | 5.800 | 5.120 | 5.320 | 6.180 | 4.160 | 3.940 |
| Korean | 9.700 | 6.640 | 6.340 | 7.060 | 7.520 | 6.460 | 6.040 | 5.780 | 4.320 | 3.080 | 3.060 |
| Chinese | 10.200 | 7.540 | 6.000 | 6.720 | 7.080 | 6.340 | 5.500 | 5.940 | 4.120 | 3.260 | 3.300 |

## Mean rank by language

| Language | N | Mean | Median | SD |
|---|---|---|---|---|
| English | 550 | 6.000 | 6.00 | 3.165 |
| Arabic | 550 | 6.000 | 6.00 | 3.165 |
| Korean | 550 | 6.000 | 6.00 | 3.165 |
| Chinese | 550 | 6.000 | 6.00 | 3.165 |

## Figures

The duplicate alias `stage2_ingredient2_step4000_ref` is retained in tables but omitted from plots. Stage 2 ingredient runs are parallel branches, not sequential checkpoints.

### Average rank by checkpoint, all languages

![Average rank by checkpoint, all languages](figures/average_rank_by_checkpoint_all_languages.png)

### Average rank by checkpoint — English

![Average rank by checkpoint — English](figures/average_rank_by_checkpoint_midas_en.png)

### Average rank by checkpoint — Arabic

![Average rank by checkpoint — Arabic](figures/average_rank_by_checkpoint_midas_ar.png)

### Average rank by checkpoint — Korean

![Average rank by checkpoint — Korean](figures/average_rank_by_checkpoint_midas_ko.png)

### Average rank by checkpoint — Chinese

![Average rank by checkpoint — Chinese](figures/average_rank_by_checkpoint_midas_zh.png)

### Average rank by language, non-aliased checkpoints

![Average rank by language, non-aliased checkpoints](figures/average_rank_by_language_all_checkpoints.png)

### Distribution of per-idiom average ranks by language

![Distribution of per-idiom average ranks by language](figures/idiom_average_rank_boxplot_by_language.png)

### Average rank progression by checkpoint, one line per language

![Average rank progression by checkpoint, one line per language](figures/average_rank_progression_by_language.png)

### Average rank progression, all languages

![Average rank progression, all languages](figures/average_rank_progression_all_languages.png)

### Pooled ranks with parallel Stage 2 ingredient branches

![Pooled ranks with parallel Stage 2 ingredient branches](figures/average_rank_stage2_ingredient_branches_all_languages.png)

### English ranks with parallel Stage 2 ingredient branches

![English ranks with parallel Stage 2 ingredient branches](figures/average_rank_stage2_ingredient_branches_midas_en.png)

### Arabic ranks with parallel Stage 2 ingredient branches

![Arabic ranks with parallel Stage 2 ingredient branches](figures/average_rank_stage2_ingredient_branches_midas_ar.png)

### Korean ranks with parallel Stage 2 ingredient branches

![Korean ranks with parallel Stage 2 ingredient branches](figures/average_rank_stage2_ingredient_branches_midas_ko.png)

### Chinese ranks with parallel Stage 2 ingredient branches

![Chinese ranks with parallel Stage 2 ingredient branches](figures/average_rank_stage2_ingredient_branches_midas_zh.png)
