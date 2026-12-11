# Evaluation analysis

- Input: `/Users/tylerreese/Desktop/CS479/olmo-idiom-learning/outputs/rank_based/idiom_rankings_reference_based.jsonl`
- Checkpoint order: `/Users/tylerreese/Desktop/CS479/olmo-idiom-learning/configs/checkpoints_olmo2_13b.yaml`
- Evaluation mode: `reference_based_ranking`; judge: `gpt-4o-mini`
- Coverage: 200 idioms, 2,200 evaluations, 11 checkpoints, 4 languages.

Rank 1 is best; lower mean rank indicates better relative performance. Each idiom is a separate complete ranking. Since ranks 1–11 are assigned once per idiom, the mean rank averaged across all checkpoints is fixed at 6; interpret checkpoint-level means instead.

Best checkpoint by mean rank: `dpo_final` (3.375).

## Mean rank by checkpoint

| Checkpoint | N | Mean | Median | SD |
|---|---|---|---|---|
| stage1_mid_2500B | 200 | 9.610 | 11.00 | 2.166 |
| stage1_endpoint_5001B | 200 | 7.650 | 8.00 | 2.719 |
| stage2_ingredient1_endpoint | 200 | 6.075 | 6.00 | 2.628 |
| stage2_ingredient2_endpoint | 200 | 6.155 | 6.00 | 2.522 |
| stage2_ingredient3_endpoint | 200 | 6.680 | 7.00 | 2.697 |
| stage2_ingredient4_endpoint | 200 | 6.535 | 7.00 | 2.982 |
| stage2_main_average_candidate | 200 | 6.040 | 6.00 | 2.581 |
| stage2_ingredient2_step4000_ref | 200 | 6.185 | 6.00 | 2.690 |
| sft_final | 200 | 4.215 | 3.00 | 2.774 |
| dpo_final | 200 | 3.375 | 2.00 | 2.600 |
| rlvr_instruct_final | 200 | 3.480 | 3.00 | 2.742 |

## Mean rank by checkpoint and language

| Language | stage1_mid_2500B | stage1_endpoint_5001B | stage2_ingredient1_endpoint | stage2_ingredient2_endpoint | stage2_ingredient3_endpoint | stage2_ingredient4_endpoint | stage2_main_average_candidate | stage2_ingredient2_step4000_ref | sft_final | dpo_final | rlvr_instruct_final |
|---|---|---|---|---|---|---|---|---|---|---|---|
| English | 9.400 | 7.660 | 6.260 | 6.620 | 6.140 | 7.420 | 6.920 | 6.860 | 3.140 | 3.080 | 2.500 |
| Arabic | 9.220 | 9.220 | 5.500 | 5.220 | 5.740 | 6.000 | 5.560 | 5.400 | 5.420 | 4.080 | 4.640 |
| Korean | 9.640 | 6.480 | 6.560 | 6.500 | 7.700 | 6.160 | 5.960 | 6.160 | 4.340 | 3.040 | 3.460 |
| Chinese | 10.180 | 7.240 | 5.980 | 6.280 | 7.140 | 6.560 | 5.720 | 6.320 | 3.960 | 3.300 | 3.320 |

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
