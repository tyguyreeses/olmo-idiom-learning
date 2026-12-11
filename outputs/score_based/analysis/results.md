

---

## Evaluation analysis

- Input: `/Users/tylerreese/Desktop/CS479/olmo-idiom-learning/outputs/score_based/idiom_evaluations_reference_free.jsonl`  
- Checkpoint order: `/Users/tylerreese/Desktop/CS479/olmo-idiom-learning/configs/checkpoints_olmo2_13b.yaml` (configuration order, not alphabetical)  
- Evaluation mode: `reference_free`; judge: `gpt-4o-mini`  
- Coverage: 200 idioms, 2,200 ratings, 11 checkpoints, 4 languages.  
- Idioms per language: English: 50; Arabic: 50; Korean: 50; Chinese: 50.

Across these data, `dpo_final` has the highest pooled mean score (7.715/10). Among language-level averages across all checkpoints, English is highest (6.005/10).

### Average score by checkpoint, pooled across languages

Scores are descriptive means; pooled scores can reflect language-specific judge calibration as well as model differences.

> **Checkpoint-order note:** Checkpoint order follows the YAML inventory. It includes parallel Stage 2 branches, so the line graphs connect ordered categories for comparison and do not represent one continuous training trajectory. Configured labels sharing a revision: stage2_main_average_candidate, stage2_ingredient2_step4000_ref. These are retained as separate labels.

| Checkpoint | N ratings | Mean | Median | SD |
|---|---|---|---|---|
| stage1_mid_2500B | 200 | 1.310 | 0.00 | 2.271 |
| stage1_endpoint_5001B | 200 | 3.460 | 4.00 | 3.138 |
| stage2_ingredient1_endpoint | 200 | 5.350 | 6.00 | 2.840 |
| stage2_ingredient2_endpoint | 200 | 5.150 | 6.00 | 2.931 |
| stage2_ingredient3_endpoint | 200 | 4.945 | 6.00 | 3.084 |
| stage2_ingredient4_endpoint | 200 | 4.595 | 5.00 | 3.188 |
| stage2_main_average_candidate | 200 | 5.750 | 7.00 | 2.994 |
| stage2_ingredient2_step4000_ref | 200 | 5.755 | 7.00 | 3.002 |
| sft_final | 200 | 6.700 | 8.00 | 2.716 |
| dpo_final | 200 | 7.715 | 8.00 | 2.053 |
| rlvr_instruct_final | 200 | 7.665 | 8.00 | 2.176 |

### Average score by checkpoint and language

| Language | stage1_mid_2500B | stage1_endpoint_5001B | stage2_ingredient1_endpoint | stage2_ingredient2_endpoint | stage2_ingredient3_endpoint | stage2_ingredient4_endpoint | stage2_main_average_candidate | stage2_ingredient2_step4000_ref | sft_final | dpo_final | rlvr_instruct_final |
|---|---|---|---|---|---|---|---|---|---|---|---|
| English | 2.560 | 3.700 | 6.000 | 5.160 | 7.340 | 3.520 | 5.680 | 5.680 | 8.440 | 8.960 | 9.020 |
| Arabic | 1.100 | 1.820 | 5.680 | 6.120 | 5.000 | 5.260 | 6.460 | 6.460 | 5.280 | 6.980 | 7.160 |
| Korean | 0.620 | 3.300 | 3.780 | 3.540 | 2.440 | 3.960 | 4.620 | 4.660 | 5.920 | 7.200 | 6.840 |
| Chinese | 0.960 | 5.020 | 5.940 | 5.780 | 5.000 | 5.640 | 6.240 | 6.220 | 7.160 | 7.720 | 7.640 |

### Average score by language across all checkpoints

| Language | N ratings | Mean | Median | SD |
|---|---|---|---|---|
| English | 550 | 6.005 | 8.00 | 3.595 |
| Arabic | 550 | 5.211 | 6.00 | 3.254 |
| Korean | 550 | 4.262 | 4.00 | 3.154 |
| Chinese | 550 | 5.756 | 6.00 | 2.842 |

### Figures

The figures omit `stage2_ingredient2_step4000_ref` because it shares a revision with `stage2_main_average_candidate`. The numeric tables above retain both evaluation labels; checkpoint plots show the other 10 labels, and language-level figures average over those 10 plotted checkpoints.

#### Average score by checkpoint, all languages

![Average score by checkpoint, all languages](figures/average_score_by_checkpoint_all_languages.png)

#### Average score by checkpoint — English

![Average score by checkpoint — English](figures/average_score_by_checkpoint_midas_en.png)

#### Average score by checkpoint — Arabic

![Average score by checkpoint — Arabic](figures/average_score_by_checkpoint_midas_ar.png)

#### Average score by checkpoint — Korean

![Average score by checkpoint — Korean](figures/average_score_by_checkpoint_midas_ko.png)

#### Average score by checkpoint — Chinese

![Average score by checkpoint — Chinese](figures/average_score_by_checkpoint_midas_zh.png)

#### Average score by language, non-aliased checkpoints

![Average score by language, non-aliased checkpoints](figures/average_score_by_language_all_checkpoints.png)

#### Distribution of per-idiom average scores by language (non-aliased checkpoints)

![Distribution of per-idiom average scores by language (non-aliased checkpoints)](figures/idiom_average_score_boxplot_by_language.png)

#### Average score by configured checkpoint order, one line per language

![Average score by configured checkpoint order, one line per language](figures/average_score_progression_by_language.png)

#### Average score by configured checkpoint order, all languages

![Average score by configured checkpoint order, all languages](figures/average_score_progression_all_languages.png)

#### Pooled scores with parallel Stage 2 ingredient branches

This graph pools scores across all four languages. The four ingredient branches share one x-axis category and converge on the unresolved `stage2_main_average_candidate`; the convergence represents the requested visualization, not confirmation that the published artifact is the official average.

![Pooled scores with parallel Stage 2 ingredient branches](figures/average_score_stage2_ingredient_branches_all_languages.png)

#### English scores with parallel Stage 2 ingredient branches

This graph shows scores for English only. The four ingredient branches share one x-axis category and converge on the unresolved `stage2_main_average_candidate`; the convergence represents the requested visualization, not confirmation that the published artifact is the official average.

![English scores with parallel Stage 2 ingredient branches](figures/average_score_stage2_ingredient_branches_midas_en.png)

#### Arabic scores with parallel Stage 2 ingredient branches

This graph shows scores for Arabic only. The four ingredient branches share one x-axis category and converge on the unresolved `stage2_main_average_candidate`; the convergence represents the requested visualization, not confirmation that the published artifact is the official average.

![Arabic scores with parallel Stage 2 ingredient branches](figures/average_score_stage2_ingredient_branches_midas_ar.png)

#### Korean scores with parallel Stage 2 ingredient branches

This graph shows scores for Korean only. The four ingredient branches share one x-axis category and converge on the unresolved `stage2_main_average_candidate`; the convergence represents the requested visualization, not confirmation that the published artifact is the official average.

![Korean scores with parallel Stage 2 ingredient branches](figures/average_score_stage2_ingredient_branches_midas_ko.png)

#### Chinese scores with parallel Stage 2 ingredient branches

This graph shows scores for Chinese only. The four ingredient branches share one x-axis category and converge on the unresolved `stage2_main_average_candidate`; the convergence represents the requested visualization, not confirmation that the published artifact is the official average.

![Chinese scores with parallel Stage 2 ingredient branches](figures/average_score_stage2_ingredient_branches_midas_zh.png)
