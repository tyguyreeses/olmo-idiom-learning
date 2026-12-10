#!/usr/bin/env python3
"""Append descriptive score statistics to Markdown and create checkpoint plots."""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_ROOT / "outputs/idiom_evaluations_reference_free.jsonl"
DEFAULT_CONFIG = PROJECT_ROOT / "configs/checkpoints_olmo2_13b.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/idiom_analysis"
ENGLISH = "blue"
ARABIC = "orange"
KOREAN = "green"
CHINESE = "red"
LANGUAGE_COLORS = {
    "midas_en": ENGLISH,
    "midas_ar": ARABIC,
    "midas_ko": KOREAN,
    "midas_zh": CHINESE,
}
LANGUAGE_ORDER = ["midas_en", "midas_ar", "midas_ko", "midas_zh"]
PLOT_EXCLUDED_CHECKPOINT_IDS = {"stage2_ingredient2_step4000_ref"}
LANGUAGE_NAMES = {
    "midas_en": "English",
    "midas_ar": "Arabic",
    "midas_ko": "Korean",
    "midas_zh": "Chinese",
}


def checkpoint_order_from_config(config_path: Path) -> list[str]:
    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    checkpoints = [
        checkpoint["id"]
        for checkpoint in config["checkpoints"]
        if checkpoint.get("evaluation_eligible", False)
    ]
    if not checkpoints or len(checkpoints) != len(set(checkpoints)):
        raise ValueError(f"No eligible checkpoints or duplicate IDs in {config_path}")
    return checkpoints


def load_ratings(input_path: Path, checkpoint_order: list[str]) -> tuple[pd.DataFrame, str, str]:
    records = []
    seen_idioms = set()
    modes = set()
    judges = set()
    with input_path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {input_path}:{line_number}") from exc

            language_set = result["language_set"]
            idiom_id = result["idiom_id"]
            idiom_key = (language_set, idiom_id)
            if idiom_key in seen_idioms:
                raise ValueError(f"Duplicate idiom evaluation: {idiom_key}")
            seen_idioms.add(idiom_key)
            modes.add(result.get("evaluation_mode", "unknown"))
            judges.add(result.get("judge_model", "unknown"))

            for rating in result["ratings"]:
                records.append({
                    "language_set": language_set,
                    "language": LANGUAGE_NAMES.get(language_set, language_set),
                    "idiom_id": idiom_id,
                    "idiom": result.get("idiom", ""),
                    "checkpoint_id": rating["checkpoint_id"],
                    "score": float(rating["score"]),
                })

    if not records:
        raise ValueError(f"No ratings found in {input_path}")
    if len(modes) != 1 or len(judges) != 1:
        raise ValueError(f"Input mixes evaluation modes or judge models: modes={modes}, judges={judges}")

    df = pd.DataFrame(records)
    if df.duplicated(["language_set", "idiom_id", "checkpoint_id"]).any():
        raise ValueError("Duplicate checkpoint rating found for an idiom")
    if not df["score"].between(0, 10).all():
        raise ValueError("All scores must be numeric values between 0 and 10")

    data_checkpoints = set(df["checkpoint_id"])
    expected_checkpoints = set(checkpoint_order)
    if data_checkpoints != expected_checkpoints:
        raise ValueError(
            "Checkpoint IDs in evaluations do not match eligible IDs in config. "
            f"Missing from data: {sorted(expected_checkpoints - data_checkpoints)}; "
            f"not in config: {sorted(data_checkpoints - expected_checkpoints)}"
        )
    counts = df.groupby(["language_set", "idiom_id"])["checkpoint_id"].agg(list)
    incomplete = counts[counts.map(lambda ids: len(ids) != len(checkpoint_order) or set(ids) != expected_checkpoints)]
    if not incomplete.empty:
        raise ValueError(f"Found idioms without exactly one rating for every configured checkpoint: {incomplete.index.tolist()[:5]}")

    df["checkpoint_id"] = pd.Categorical(df["checkpoint_id"], categories=checkpoint_order, ordered=True)
    return df, next(iter(modes)), next(iter(judges))


def ordered_languages(df: pd.DataFrame) -> list[str]:
    found = set(df["language_set"])
    return [lang for lang in LANGUAGE_ORDER if lang in found] + sorted(found - set(LANGUAGE_ORDER))


def plot_checkpoint_bars(summary: pd.DataFrame, checkpoint_order: list[str],
                         title: str, output_path: Path,
                         color: str = "#4D4D4D") -> None:
    values = summary.set_index("checkpoint_id")["mean_score"].reindex(checkpoint_order)
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.bar(range(len(checkpoint_order)), values.values, color=color, edgecolor="white")
    ax.set_xticks(range(len(checkpoint_order)), checkpoint_order, rotation=55, ha="right")
    ax.set_ylim(0, 10)
    ax.set_ylabel("Average score (0–10)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")


def plot_language_idiom_average_boxplot(df: pd.DataFrame, output_path: Path) -> None:
    # Average across checkpoints within each idiom, then show the distribution
    # of those idiom-level averages for each language.
    idiom_means = df.groupby(["language_set", "idiom_id"])["score"].mean().reset_index()
    language_order = ordered_languages(df)
    distributions = [
        idiom_means.loc[idiom_means["language_set"] == language, "score"].values
        for language in language_order
    ]
    labels = [LANGUAGE_NAMES.get(language, language) for language in language_order]
    colors = [LANGUAGE_COLORS.get(language, "#E69F00") for language in language_order]

    fig, ax = plt.subplots(figsize=(8, 6))
    boxes = ax.boxplot(
        distributions,
        patch_artist=True,
        showmeans=True,
        meanprops={
            "marker": "o",
            "markerfacecolor": "white",
            "markeredgecolor": "black",
            "markersize": 7,
        },
        medianprops={"color": "black", "linewidth": 2.5},
    )
    for i, box in enumerate(boxes["boxes"]):
        box.set_facecolor(colors[i % len(colors)])
        box.set_alpha(0.7)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_ylim(0, 10)
    ax.set_ylabel("Mean score per idiom across checkpoints (0–10)")
    ax.set_title("Distribution of idiom-average scores by language")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")


def plot_stage2_branch_graph(overall: pd.Series, output_path: Path,
                             language_name: str | None = None) -> None:
    """Plot pooled or language-specific means with a four-way Stage 2 branch."""
    stage1_mid = "stage1_mid_2500B"
    stage1_endpoint = "stage1_endpoint_5001B"
    ingredient_ids = [
        "stage2_ingredient1_endpoint",
        "stage2_ingredient2_endpoint",
        "stage2_ingredient3_endpoint",
        "stage2_ingredient4_endpoint",
    ]
    average_candidate = "stage2_main_average_candidate"
    posttraining_ids = ["sft_final", "dpo_final", "rlvr_instruct_final"]
    needed = [stage1_mid, stage1_endpoint, *ingredient_ids, average_candidate, *posttraining_ids]
    missing = [checkpoint for checkpoint in needed if checkpoint not in overall.index]
    if missing:
        raise ValueError(f"Cannot build Stage 2 branch graph; missing scores for: {missing}")

    x_stage1_mid, x_stage1_endpoint, x_ingredients = 0, 1, 2
    x_average, x_sft, x_dpo, x_rlvr = 3, 4, 5, 6
    x_by_checkpoint = {
        stage1_mid: x_stage1_mid,
        stage1_endpoint: x_stage1_endpoint,
        **{checkpoint: x_ingredients for checkpoint in ingredient_ids},
        average_candidate: x_average,
        "sft_final": x_sft,
        "dpo_final": x_dpo,
        "rlvr_instruct_final": x_rlvr,
    }

    fig, ax = plt.subplots(figsize=(12, 7))
    sequence_color = "#4D4D4D"
    ax.plot(
        [x_stage1_mid, x_stage1_endpoint],
        [overall.loc[stage1_mid], overall.loc[stage1_endpoint]],
        color=sequence_color, marker="o", linewidth=2.5, markersize=8,
        label="Stage 1",
    )
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    markers = ["o", "s", "^", "D"]
    legend_handles = []
    for i, checkpoint in enumerate(ingredient_ids):
        color, marker = colors[i], markers[i]
        ax.plot(
            [x_stage1_endpoint, x_ingredients, x_average],
            [overall.loc[stage1_endpoint], overall.loc[checkpoint], overall.loc[average_candidate]],
            color=color, linewidth=2.5, alpha=0.9, zorder=2,
        )
        ax.scatter([x_ingredients], [overall.loc[checkpoint]], color=color,
                   marker=marker, s=90, zorder=4)
        legend_handles.append(Line2D([0], [0], color=color, marker=marker,
                                     linewidth=2.5, label=f"Ingredient {i + 1}"))

    # Show the average candidate and later post-training sequence as one trunk.
    trunk_ids = [average_candidate, *posttraining_ids]
    trunk_x = [x_by_checkpoint[checkpoint] for checkpoint in trunk_ids]
    trunk_y = [overall.loc[checkpoint] for checkpoint in trunk_ids]
    ax.plot(trunk_x, trunk_y, color=sequence_color, marker="o", linewidth=2.5,
            markersize=8, label="Average candidate and post-training")
    ax.scatter([x_average], [overall.loc[average_candidate]], marker="D", s=100,
               facecolor="white", edgecolor=sequence_color, linewidth=2, zorder=5)

    tick_positions = [x_stage1_mid, x_stage1_endpoint, x_ingredients,
                      x_average, x_sft, x_dpo, x_rlvr]
    tick_labels = ["Stage 1\n2.5T", "Stage 1\nendpoint", "Ingredients",
                   "Ingredient\naverage candidate", "SFT", "DPO", "RLVR Instruct"]
    ax.set_xticks(tick_positions, tick_labels)
    ax.set_xlim(-0.35, 6.35)
    ax.set_ylim(0, 10)
    if language_name is None:
        ax.set_ylabel("Average score across all languages (0–10)")
        ax.set_title("Pooled scores with parallel Stage 2 ingredient branches")
    else:
        ax.set_ylabel(f"Average score ({language_name}, 0–10)")
        ax.set_title(f"{language_name} scores with parallel Stage 2 ingredient branches")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(handles=[
        Line2D([0], [0], color=sequence_color, marker="o", linewidth=2.5,
               label="Stage 1 / post-training"),
        *legend_handles,
        Line2D([0], [0], marker="D", markerfacecolor="white",
               markeredgecolor=sequence_color, color=sequence_color,
               linestyle="None", markersize=8, label="Ingredient average candidate"),
    ], loc="best", ncols=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")


def create_plots(df: pd.DataFrame, checkpoint_order: list[str], output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    plot_order = [checkpoint for checkpoint in checkpoint_order
                  if checkpoint not in PLOT_EXCLUDED_CHECKPOINT_IDS]
    plot_df = df[~df["checkpoint_id"].isin(PLOT_EXCLUDED_CHECKPOINT_IDS)]
    if not plot_order:
        raise ValueError("Excluding duplicate checkpoint labels left no checkpoints to plot")

    overall = plot_df.groupby("checkpoint_id", observed=False)["score"].mean().reindex(plot_order)
    overall_summary = overall.rename("mean_score").reset_index()
    path = output_dir / "average_score_by_checkpoint_all_languages.png"
    plot_checkpoint_bars(overall_summary, plot_order,
                         "Average score by checkpoint — all languages", path)
    paths["Average score by checkpoint, all languages"] = path

    language_order = ordered_languages(plot_df)
    for language_set in language_order:
        language_name = LANGUAGE_NAMES.get(language_set, language_set)
        summary = (plot_df[plot_df["language_set"] == language_set]
                   .groupby("checkpoint_id", observed=False)["score"].mean()
                   .reindex(plot_order).rename("mean_score").reset_index())
        path = output_dir / f"average_score_by_checkpoint_{language_set}.png"
        plot_checkpoint_bars(summary, plot_order,
                             f"Average score by checkpoint — {language_name}", path,
                             color=LANGUAGE_COLORS.get(language_set, "#E69F00"))
        paths[f"Average score by checkpoint — {language_name}"] = path

    language_means = (plot_df.groupby("language_set")["score"].mean()
                      .reindex(language_order))
    fig, ax = plt.subplots(figsize=(8, 6))
    labels = [LANGUAGE_NAMES.get(lang, lang) for lang in language_order]
    ax.bar(labels, language_means.values,
           color=[LANGUAGE_COLORS.get(lang, "#E69F00") for lang in language_order],
           edgecolor="white")
    ax.set_ylim(0, 10)
    ax.set_ylabel("Average score (0–10)")
    ax.set_title("Average score by language — non-aliased checkpoints")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = output_dir / "average_score_by_language_all_checkpoints.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    paths["Average score by language, non-aliased checkpoints"] = path

    path = output_dir / "idiom_average_score_boxplot_by_language.png"
    plot_language_idiom_average_boxplot(plot_df, path)
    paths["Distribution of per-idiom average scores by language (non-aliased checkpoints)"] = path

    # Language-specific checkpoint values follow the YAML order, minus the duplicate alias.
    fig, ax = plt.subplots(figsize=(15, 8))
    x = range(len(plot_order))
    markers = ["o", "s", "^", "D", "v"]
    linestyles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    for i, language_set in enumerate(language_order):
        language_name = LANGUAGE_NAMES.get(language_set, language_set)
        means = (plot_df[plot_df["language_set"] == language_set]
                 .groupby("checkpoint_id", observed=False)["score"].mean()
                 .reindex(plot_order))
        ax.plot(list(x), means.values, label=language_name,
                color=LANGUAGE_COLORS.get(language_set, "#E69F00"),
                marker=markers[i % len(markers)], linestyle=linestyles[i % len(linestyles)],
                linewidth=2, markersize=6)
    ax.set_xticks(list(x), plot_order, rotation=55, ha="right")
    ax.set_ylim(0, 10)
    ax.set_ylabel("Average score (0–10)")
    ax.set_title("Average score by configured checkpoint order and language")
    ax.grid(alpha=0.25)
    ax.legend(title="Language")
    fig.tight_layout()
    path = output_dir / "average_score_progression_by_language.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    paths["Average score by configured checkpoint order, one line per language"] = path

    # Pooled values follow the YAML order, minus the duplicate alias.
    fig, ax = plt.subplots(figsize=(15, 7))
    ax.plot(list(x), overall.values, color="#7A3E9D", marker="o", linestyle="-",
            linewidth=2.5, markersize=7)
    ax.set_xticks(list(x), plot_order, rotation=55, ha="right")
    ax.set_ylim(0, 10)
    ax.set_ylabel("Average score (0–10)")
    ax.set_title("Average score by configured checkpoint order — all languages")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = output_dir / "average_score_progression_all_languages.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    paths["Average score by configured checkpoint order, all languages"] = path

    path = output_dir / "average_score_stage2_ingredient_branches_all_languages.png"
    plot_stage2_branch_graph(overall, path)
    paths["Pooled scores with parallel Stage 2 ingredient branches"] = path

    for language_set in language_order:
        language_name = LANGUAGE_NAMES.get(language_set, language_set)
        language_scores = (plot_df[plot_df["language_set"] == language_set]
                           .groupby("checkpoint_id", observed=False)["score"].mean()
                           .reindex(plot_order))
        path = output_dir / f"average_score_stage2_ingredient_branches_{language_set}.png"
        plot_stage2_branch_graph(language_scores, path, language_name=language_name)
        paths[f"{language_name} scores with parallel Stage 2 ingredient branches"] = path

    return paths


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    def cell(value: object) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")
    output = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    output.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in rows)
    return "\n".join(output)


def append_markdown(markdown_path: Path, run_id: str, input_path: Path, config_path: Path,
                    df: pd.DataFrame, checkpoint_order: list[str], mode: str, judge: str,
                    figure_paths: dict[str, Path]) -> None:
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_summary = (df.groupby("checkpoint_id", observed=False)["score"]
                          .agg(n="count", mean="mean", median="median", sd="std")
                          .reindex(checkpoint_order))
    lang_checkpoint = (df.groupby(["language_set", "checkpoint_id"], observed=False)["score"]
                       .mean().unstack("checkpoint_id").reindex(index=ordered_languages(df), columns=checkpoint_order))
    language_summary = df.groupby("language_set")["score"].agg(n="count", mean="mean", median="median", sd="std")
    language_summary = language_summary.reindex(ordered_languages(df))

    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    revision_groups: dict[str, list[str]] = {}
    for checkpoint in config["checkpoints"]:
        revision = checkpoint.get("revision")
        if revision:
            revision_groups.setdefault(revision, []).append(checkpoint["id"])
    shared_revisions = [ids for ids in revision_groups.values() if len(ids) > 1]
    order_note = (
        "Checkpoint order follows the YAML inventory. It includes parallel Stage 2 branches, "
        "so the line graphs connect ordered categories for comparison and do not represent "
        "one continuous training trajectory."
    )
    if shared_revisions:
        order_note += " Configured labels sharing a revision: " + "; ".join(
            ", ".join(ids) for ids in shared_revisions
        ) + ". These are retained as separate labels."

    total_idioms = df[["language_set", "idiom_id"]].drop_duplicates().shape[0]
    per_language_idioms = df.groupby("language_set")["idiom_id"].nunique().reindex(ordered_languages(df))
    best_checkpoint = checkpoint_summary["mean"].idxmax()
    best_language = language_summary["mean"].idxmax()
    language_names = [LANGUAGE_NAMES.get(lang, lang) for lang in ordered_languages(df)]

    cp_rows = []
    for checkpoint in checkpoint_order:
        row = checkpoint_summary.loc[checkpoint]
        cp_rows.append([checkpoint, int(row["n"]), f"{row['mean']:.3f}",
                        f"{row['median']:.2f}", f"{row['sd']:.3f}"])
    lang_rows = []
    for language_set, row in language_summary.iterrows():
        lang_rows.append([LANGUAGE_NAMES.get(language_set, language_set), int(row["n"]),
                          f"{row['mean']:.3f}", f"{row['median']:.2f}", f"{row['sd']:.3f}"])
    matrix_rows = []
    for language_set, row in lang_checkpoint.iterrows():
        matrix_rows.append([LANGUAGE_NAMES.get(language_set, language_set)] +
                           [f"{row[checkpoint]:.3f}" for checkpoint in checkpoint_order])

    content = [
        f"\n\n---\n\n## Evaluation analysis run {run_id}\n",
        f"- Input: `{input_path}`  ",
        f"- Checkpoint order: `{config_path}` (configuration order, not alphabetical)  ",
        f"- Evaluation mode: `{mode}`; judge: `{judge}`  ",
        f"- Coverage: {total_idioms} idioms, {len(df):,} ratings, "
        f"{len(checkpoint_order)} checkpoints, {len(language_summary)} languages.  ",
        f"- Idioms per language: " + "; ".join(
            f"{LANGUAGE_NAMES.get(lang, lang)}: {int(per_language_idioms.loc[lang])}"
            for lang in ordered_languages(df)
        ) + ".",
        "",
        f"Across these data, `{best_checkpoint}` has the highest pooled mean score "
        f"({checkpoint_summary.loc[best_checkpoint, 'mean']:.3f}/10). "
        f"Among language-level averages across all checkpoints, {LANGUAGE_NAMES.get(best_language, best_language)} "
        f"is highest ({language_summary.loc[best_language, 'mean']:.3f}/10).",
        "",
        "### Average score by checkpoint, pooled across languages",
        "",
        "Scores are descriptive means; pooled scores can reflect language-specific judge calibration as well as model differences.",
        "",
        f"> **Checkpoint-order note:** {order_note}",
        "",
        md_table(["Checkpoint", "N ratings", "Mean", "Median", "SD"], cp_rows),
        "",
        "### Average score by checkpoint and language",
        "",
        md_table(["Language"] + checkpoint_order, matrix_rows),
        "",
        "### Average score by language across all checkpoints",
        "",
        md_table(["Language", "N ratings", "Mean", "Median", "SD"], lang_rows),
        "",
        "### Figures",
        "",
        "The figures omit `stage2_ingredient2_step4000_ref` because it shares a revision with `stage2_main_average_candidate`. The numeric tables above retain both evaluation labels; checkpoint plots show the other 10 labels, and language-level figures average over those 10 plotted checkpoints.",
        "",
    ]
    for title, image_path in figure_paths.items():
        relative_path = Path(os.path.relpath(image_path, start=markdown_path.parent)).as_posix()
        content.extend([f"#### {title}", ""])
        if "with parallel Stage 2 ingredient branches" in title:
            scope = ("pools scores across all four languages" if title.startswith("Pooled")
                     else f"shows scores for {title.split(' scores', 1)[0]} only")
            content.extend([
                f"This graph {scope}. The four ingredient branches share one x-axis category and converge on the unresolved `stage2_main_average_candidate`; the convergence represents the requested visualization, not confirmation that the published artifact is the official average.",
                "",
            ])
        content.extend([f"![{title}]({relative_path})", ""])
    with markdown_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(content))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Evaluation JSONL input")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Checkpoint YAML; defines plot order")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--markdown", type=Path, default=None, help="Markdown log (default: <output-dir>/results.md)")
    parser.add_argument("--no-show", action="store_true", help="Save plots without opening plot windows")
    args = parser.parse_args()

    checkpoint_order = checkpoint_order_from_config(args.config)
    df, mode, judge = load_ratings(args.input, checkpoint_order)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    figures_dir = args.output_dir / "figures" / run_id
    figure_paths = create_plots(df, checkpoint_order, figures_dir)
    markdown_path = args.markdown or (args.output_dir / "results.md")
    append_markdown(markdown_path, run_id, args.input, args.config, df,
                    checkpoint_order, mode, judge, figure_paths)

    print(f"Processed {len(df):,} ratings for {df[['language_set', 'idiom_id']].drop_duplicates().shape[0]} idioms.")
    print(f"Appended statistics and figure links to: {markdown_path}")
    print(f"Saved {len(figure_paths)} plots under: {figures_dir}")
    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
