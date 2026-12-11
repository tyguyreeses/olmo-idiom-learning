#!/usr/bin/env python3
"""Create compact main-text and copy supplementary figures used in paper.tex."""
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/checkpoints_olmo2_13b.yaml"
SCORES = ROOT / "outputs/score_based/idiom_evaluations_reference_free.jsonl"
RANK_FREE = ROOT / "outputs/rank_based/idiom_rankings_reference_free.jsonl"
RANK_REF = ROOT / "outputs/rank_based/idiom_rankings_reference_based.jsonl"
OUT = ROOT / "useful_figures"
LANGS = ["midas_en", "midas_ar", "midas_ko", "midas_zh"]
LANG_NAMES = {"midas_en": "English", "midas_ar": "Arabic", "midas_ko": "Korean", "midas_zh": "Chinese"}
LANG_COLORS = {"midas_en": "#0072B2", "midas_ar": "#D55E00", "midas_ko": "#009E73", "midas_zh": "#CC79A7"}
ALIASED = "stage2_ingredient2_step4000_ref"
SHORT = {
    "stage1_mid_2500B": "S1\n2.5T",
    "stage1_endpoint_5001B": "S1\n5.0T",
    "stage2_ingredient1_endpoint": "Ing. 1",
    "stage2_ingredient2_endpoint": "Ing. 2",
    "stage2_ingredient3_endpoint": "Ing. 3",
    "stage2_ingredient4_endpoint": "Ing. 4",
    "stage2_main_average_candidate": "Avg.\ncandidate",
    "sft_final": "SFT",
    "dpo_final": "DPO",
    "rlvr_instruct_final": "RLVR",
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def checkpoint_order():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return [item["id"] for item in config["checkpoints"] if item.get("evaluation_eligible", False)]


def get_score_frame():
    rows = []
    for group in read_jsonl(SCORES):
        for item in group["ratings"]:
            if item["checkpoint_id"] == ALIASED:
                continue
            rows.append({"language": group["language_set"], "idiom_id": group["idiom_id"],
                         "checkpoint": item["checkpoint_id"], "score": item["score"]})
    return pd.DataFrame(rows)


def get_rank_means(order):
    by_mode = {}
    for label, path in (("Reference-free", RANK_FREE), ("Reference-based", RANK_REF)):
        rows = []
        for group in read_jsonl(path):
            for item in group["rankings"]:
                if item["checkpoint_id"] != ALIASED:
                    rows.append({"checkpoint": item["checkpoint_id"], "rank": item["rank"]})
        by_mode[label] = pd.DataFrame(rows).groupby("checkpoint")["rank"].mean().reindex(order)
    return by_mode


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    order = [cp for cp in checkpoint_order() if cp != ALIASED]
    labels = [SHORT[cp] for cp in order]
    x = range(len(order))
    scores = get_score_frame()

    # Compact language-specific score trajectory.
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    markers = ["o", "s", "^", "D"]
    for i, lang in enumerate(LANGS):
        means = (scores[scores.language == lang].groupby("checkpoint").score.mean().reindex(order))
        ax.plot(x, means, color=LANG_COLORS[lang], marker=markers[i], linewidth=1.4,
                markersize=3.2, label=LANG_NAMES[lang])
    ax.set_xticks(list(x), labels, fontsize=6)
    ax.set_ylabel("Mean score (0–10)", fontsize=7)
    ax.set_ylim(0, 10)
    ax.tick_params(axis="y", labelsize=6, length=2)
    ax.grid(axis="y", alpha=.25, linewidth=.5)
    ax.legend(ncol=2, fontsize=6, frameon=False, loc="upper left", handlelength=1.4,
              columnspacing=.8, handletextpad=.35)
    fig.tight_layout(pad=.4)
    fig.savefig(OUT / "score_checkpoint_trends_column.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Distribution of idiom-level averages across the plotted checkpoints.
    idiom_means = scores.groupby(["language", "idiom_id"]).score.mean().reset_index()
    fig, ax = plt.subplots(figsize=(3.35, 2.45))
    data = [idiom_means.loc[idiom_means.language == lang, "score"].values for lang in LANGS]
    boxes = ax.boxplot(data, patch_artist=True, showmeans=True,
                       meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 3.5},
                       medianprops={"color": "black", "linewidth": 1.2},
                       flierprops={"markersize": 2.2, "alpha": .45})
    for box, lang in zip(boxes["boxes"], LANGS):
        box.set_facecolor(LANG_COLORS[lang]); box.set_alpha(.72)
    ax.set_xticks(range(1, 5), [LANG_NAMES[lang] for lang in LANGS], fontsize=6)
    ax.set_ylabel("Mean score per idiom", fontsize=7)
    ax.set_ylim(0, 10)
    ax.tick_params(axis="y", labelsize=6, length=2)
    ax.grid(axis="y", alpha=.25, linewidth=.5)
    fig.tight_layout(pad=.4)
    fig.savefig(OUT / "idiom_score_distribution_column.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Paired comparison of mean checkpoint ranks in the two reference conditions.
    rank_means = get_rank_means(order)
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    for label, color, marker in (("Reference-free", "#0072B2", "o"),
                                 ("Reference-based", "#D55E00", "s")):
        ax.plot(x, rank_means[label], color=color, marker=marker, linewidth=1.5,
                markersize=3.2, label=label)
    ax.set_xticks(list(x), labels, fontsize=6)
    ax.set_ylabel("Mean rank (1 = best)", fontsize=7)
    ax.set_ylim(11, 1)
    ax.tick_params(axis="y", labelsize=6, length=2)
    ax.grid(axis="y", alpha=.25, linewidth=.5)
    ax.legend(fontsize=6, frameon=False, loc="lower left", handlelength=1.4,
              columnspacing=.8, handletextpad=.35)
    fig.tight_layout(pad=.4)
    fig.savefig(OUT / "rank_mode_comparison_column.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    appendix_copies = {
        ROOT / "outputs/score_based/analysis/figures/average_score_progression_by_language.png": OUT / "score_progression_by_language_appendix.png",
        ROOT / "outputs/score_based/analysis/figures/average_score_stage2_ingredient_branches_all_languages.png": OUT / "score_stage2_branches_appendix.png",
        ROOT / "outputs/rank_based/analysis/reference_free/figures/average_rank_progression_by_language.png": OUT / "rank_progression_reference_free_appendix.png",
        ROOT / "outputs/rank_based/analysis/reference_based/figures/average_rank_progression_by_language.png": OUT / "rank_progression_reference_based_appendix.png",
    }
    for source, destination in appendix_copies.items():
        if not source.is_file():
            raise FileNotFoundError(f"Run the relevant analysis first; missing {source}")
        shutil.copy2(source, destination)

    print(f"Wrote main-text and appendix figures to {OUT}")


if __name__ == "__main__":
    main()
