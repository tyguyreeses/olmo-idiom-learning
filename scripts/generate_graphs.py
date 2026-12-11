#!/usr/bin/env python3
"""Validate score/ranking evaluations and create their statistics and plots."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORE_INPUT = PROJECT_ROOT / "outputs/score_based/idiom_evaluations_reference_free.jsonl"
DEFAULT_RANK_INPUTS = {
    "reference_free": PROJECT_ROOT / "outputs/rank_based/idiom_rankings_reference_free.jsonl",
    "reference_based": PROJECT_ROOT / "outputs/rank_based/idiom_rankings_reference_based.jsonl",
}
DEFAULT_CONFIG = PROJECT_ROOT / "configs/checkpoints_olmo2_13b.yaml"
DEFAULT_SCORE_OUTPUT = PROJECT_ROOT / "outputs/score_based/analysis"
DEFAULT_RANK_OUTPUT = PROJECT_ROOT / "outputs/rank_based/analysis"
LANGUAGE_COLORS = {"midas_en": "blue", "midas_ar": "orange", "midas_ko": "green", "midas_zh": "red"}
LANGUAGE_ORDER = ["midas_en", "midas_ar", "midas_ko", "midas_zh"]
LANGUAGE_NAMES = {"midas_en": "English", "midas_ar": "Arabic", "midas_ko": "Korean", "midas_zh": "Chinese"}
PLOT_EXCLUDED_CHECKPOINT_IDS = {"stage2_ingredient2_step4000_ref"}


def checkpoint_order_from_config(config_path: Path) -> list[str]:
    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    checkpoints = [c["id"] for c in config["checkpoints"] if c.get("evaluation_eligible", False)]
    if not checkpoints or len(checkpoints) != len(set(checkpoints)):
        raise ValueError(f"No eligible checkpoints or duplicate IDs in {config_path}")
    return checkpoints


def load_evaluations(input_path: Path, checkpoint_order: list[str], measure: str):
    key = "ratings" if measure == "score" else "rankings"
    value_key = "score" if measure == "score" else "rank"
    records, seen, modes, judges = [], set(), set(), set()
    with input_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {input_path}:{line_number}") from exc
            idiom_key = (result["language_set"], result["idiom_id"])
            if idiom_key in seen:
                raise ValueError(f"Duplicate idiom evaluation: {idiom_key}")
            seen.add(idiom_key)
            modes.add(result.get("evaluation_mode", "unknown"))
            judges.add(result.get("judge_model", "unknown"))
            candidates = result.get(key)
            if not isinstance(candidates, list):
                raise ValueError(f"Expected '{key}' records at {input_path}:{line_number}")
            ids = [item["checkpoint_id"] for item in candidates]
            if len(ids) != len(checkpoint_order) or set(ids) != set(checkpoint_order):
                raise ValueError(f"Incorrect checkpoint coverage for idiom {idiom_key}")
            vals = [item[value_key] for item in candidates]
            if measure == "rank" and sorted(vals) != list(range(1, len(checkpoint_order) + 1)):
                raise ValueError(f"Ranks for {idiom_key} must be unique integers 1–{len(checkpoint_order)}")
            if measure == "score" and any(not isinstance(v, (int, float)) or not 0 <= v <= 10 for v in vals):
                raise ValueError(f"Scores for {idiom_key} must be numeric values between 0 and 10")
            for item in candidates:
                records.append({
                    "language_set": result["language_set"],
                    "idiom_id": result["idiom_id"],
                    "idiom": result.get("idiom", ""),
                    "checkpoint_id": item["checkpoint_id"],
                    "value": float(item[value_key]),
                })
    if not records:
        raise ValueError(f"No {measure} evaluations found in {input_path}")
    if len(modes) != 1 or len(judges) != 1:
        raise ValueError(f"Input mixes evaluation modes or judge models: {modes}, {judges}")
    df = pd.DataFrame(records)
    if df.duplicated(["language_set", "idiom_id", "checkpoint_id"]).any():
        raise ValueError("Duplicate checkpoint evaluation found for an idiom")
    df["checkpoint_id"] = pd.Categorical(df["checkpoint_id"], categories=checkpoint_order, ordered=True)
    return df, next(iter(modes)), next(iter(judges))


def ordered_languages(df):
    found = set(df["language_set"])
    return [lang for lang in LANGUAGE_ORDER if lang in found] + sorted(found - set(LANGUAGE_ORDER))


def metric_text(measure: str):
    if measure == "rank":
        return "rank", "Average rank (1 = best; lower is better)", "rank"
    return "score", "Average score (0–10)", "score"


def plot_checkpoint_bars(summary, checkpoint_order, title, output_path, measure, color="#4D4D4D"):
    metric, ylabel, _ = metric_text(measure)
    values = summary.set_index("checkpoint_id")["mean_value"].reindex(checkpoint_order)
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.bar(range(len(checkpoint_order)), values.values, color=color, edgecolor="white")
    ax.set_xticks(range(len(checkpoint_order)), checkpoint_order, rotation=55, ha="right")
    ax.set_ylim(0, 10 if measure == "score" else 11)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_idiom_boxplot(df, output_path, measure):
    # For strict complete rankings this mean is necessarily 6 for every idiom;
    # retain the corresponding score plot for parity, but flag its limitation.
    means = df.groupby(["language_set", "idiom_id"], observed=False)["value"].mean().reset_index()
    languages = ordered_languages(df)
    data = [means.loc[means.language_set == lang, "value"].values for lang in languages]
    labels = [LANGUAGE_NAMES.get(lang, lang) for lang in languages]
    colors = [LANGUAGE_COLORS.get(lang, "#E69F00") for lang in languages]
    fig, ax = plt.subplots(figsize=(8, 6))
    boxes = ax.boxplot(data, patch_artist=True, showmeans=True,
                       meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 7},
                       medianprops={"color": "black", "linewidth": 2.5})
    for i, box in enumerate(boxes["boxes"]):
        box.set_facecolor(colors[i]); box.set_alpha(0.7)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_ylim(0, 10 if measure == "score" else 11)
    ax.set_ylabel("Mean score per idiom" if measure == "score" else "Mean rank per idiom across checkpoints")
    ax.set_title("Distribution of idiom-average scores by language" if measure == "score" else "Mean rank per idiom by language (fixed by complete ranking)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(output_path, dpi=180, bbox_inches="tight"); plt.close(fig)


def plot_stage2_branch_graph(values, output_path, measure, language_name=None):
    stage1_mid, stage1_end = "stage1_mid_2500B", "stage1_endpoint_5001B"
    ingredients = [f"stage2_ingredient{i}_endpoint" for i in range(1, 5)]
    average = "stage2_main_average_candidate"
    post = ["sft_final", "dpo_final", "rlvr_instruct_final"]
    needed = [stage1_mid, stage1_end, *ingredients, average, *post]
    missing = [cp for cp in needed if cp not in values.index]
    if missing:
        raise ValueError(f"Cannot build Stage 2 branch graph; missing values for: {missing}")
    positions = {stage1_mid: 0, stage1_end: 1, **{cp: 2 for cp in ingredients}, average: 3,
                 "sft_final": 4, "dpo_final": 5, "rlvr_instruct_final": 6}
    fig, ax = plt.subplots(figsize=(12, 7)); trunk = "#4D4D4D"
    ax.plot([0, 1], [values[stage1_mid], values[stage1_end]], color=trunk, marker="o", linewidth=2.5, label="Stage 1")
    colors, markers, handles = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"], ["o", "s", "^", "D"], []
    for i, cp in enumerate(ingredients):
        ax.plot([1, 2, 3], [values[stage1_end], values[cp], values[average]], color=colors[i], linewidth=2.5, alpha=.9)
        ax.scatter([2], [values[cp]], color=colors[i], marker=markers[i], s=90, zorder=4)
        handles.append(Line2D([0], [0], color=colors[i], marker=markers[i], linewidth=2.5, label=f"Ingredient {i+1}"))
    trunk_ids = [average, *post]
    ax.plot([positions[x] for x in trunk_ids], [values[x] for x in trunk_ids], color=trunk, marker="o", linewidth=2.5, label="Average candidate and post-training")
    ax.scatter([3], [values[average]], marker="D", s=100, facecolor="white", edgecolor=trunk, linewidth=2, zorder=5)
    ax.set_xticks(range(7), ["Stage 1\n2.5T", "Stage 1\nendpoint", "Ingredients", "Ingredient\naverage candidate", "SFT", "DPO", "RLVR Instruct"])
    ax.set_xlim(-.35, 6.35); ax.set_ylim(0, 10 if measure == "score" else 11)
    label = "Average score (0–10)" if measure == "score" else "Average rank (1 = best; lower is better)"
    scope = "across all languages" if language_name is None else language_name
    ax.set_ylabel(f"{label}, {scope}")
    ax.set_title(f"{'Pooled' if language_name is None else language_name} {measure}s with parallel Stage 2 ingredient branches")
    ax.grid(axis="y", alpha=.25)
    ax.legend(handles=[Line2D([0], [0], color=trunk, marker="o", linewidth=2.5, label="Stage 1 / post-training"), *handles,
                       Line2D([0], [0], marker="D", markerfacecolor="white", markeredgecolor=trunk, color=trunk, linestyle="None", markersize=8, label="Ingredient average candidate")], loc="best", ncols=2)
    fig.tight_layout(); fig.savefig(output_path, dpi=180, bbox_inches="tight"); plt.close(fig)


def create_plots(df, checkpoint_order, output_dir, measure):
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}; metric, ylabel, prefix = metric_text(measure)
    plot_order = [cp for cp in checkpoint_order if cp not in PLOT_EXCLUDED_CHECKPOINT_IDS]
    data = df[~df.checkpoint_id.isin(PLOT_EXCLUDED_CHECKPOINT_IDS)]
    overall = data.groupby("checkpoint_id", observed=False).value.mean().reindex(plot_order)
    summary = overall.rename("mean_value").reset_index()
    path = output_dir / f"average_{prefix}_by_checkpoint_all_languages.png"
    plot_checkpoint_bars(summary, plot_order, f"Average {metric} by checkpoint — all languages", path, measure)
    paths[f"Average {metric} by checkpoint, all languages"] = path
    languages = ordered_languages(data)
    for lang in languages:
        name = LANGUAGE_NAMES.get(lang, lang)
        s = data[data.language_set == lang].groupby("checkpoint_id", observed=False).value.mean().reindex(plot_order).rename("mean_value").reset_index()
        path = output_dir / f"average_{prefix}_by_checkpoint_{lang}.png"
        plot_checkpoint_bars(s, plot_order, f"Average {metric} by checkpoint — {name}", path, measure, LANGUAGE_COLORS.get(lang, "#E69F00"))
        paths[f"Average {metric} by checkpoint — {name}"] = path

    language_means = data.groupby("language_set").value.mean().reindex(languages)
    fig, ax = plt.subplots(figsize=(8, 6)); labels = [LANGUAGE_NAMES.get(x, x) for x in languages]
    ax.bar(labels, language_means.values, color=[LANGUAGE_COLORS.get(x, "#E69F00") for x in languages], edgecolor="white")
    ax.set_ylim(0, 10 if measure == "score" else 11); ax.set_ylabel(ylabel)
    ax.set_title(f"Average {metric} by language — non-aliased checkpoints"); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); path = output_dir / f"average_{prefix}_by_language_all_checkpoints.png"; fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)
    paths[f"Average {metric} by language, non-aliased checkpoints"] = path

    path = output_dir / f"idiom_average_{prefix}_boxplot_by_language.png"
    plot_idiom_boxplot(data, path, measure); paths[f"Distribution of per-idiom average {metric}s by language"] = path

    x = list(range(len(plot_order))); markers = ["o", "s", "^", "D", "v"]; styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    fig, ax = plt.subplots(figsize=(15, 8))
    for i, lang in enumerate(languages):
        means = data[data.language_set == lang].groupby("checkpoint_id", observed=False).value.mean().reindex(plot_order)
        ax.plot(x, means.values, label=LANGUAGE_NAMES.get(lang, lang), color=LANGUAGE_COLORS.get(lang, "#E69F00"), marker=markers[i % len(markers)], linestyle=styles[i % len(styles)], linewidth=2, markersize=6)
    ax.set_xticks(x, plot_order, rotation=55, ha="right"); ax.set_ylim(0, 10 if measure == "score" else 11)
    ax.set_ylabel(ylabel); ax.set_title(f"Average {metric} by configured checkpoint order and language"); ax.grid(alpha=.25); ax.legend(title="Language")
    fig.tight_layout(); path = output_dir / f"average_{prefix}_progression_by_language.png"; fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)
    paths[f"Average {metric} progression by checkpoint, one line per language"] = path

    fig, ax = plt.subplots(figsize=(15, 7)); ax.plot(x, overall.values, color="#7A3E9D", marker="o", linewidth=2.5, markersize=7)
    ax.set_xticks(x, plot_order, rotation=55, ha="right"); ax.set_ylim(0, 10 if measure == "score" else 11); ax.set_ylabel(ylabel)
    ax.set_title(f"Average {metric} by configured checkpoint order — all languages"); ax.grid(alpha=.25)
    fig.tight_layout(); path = output_dir / f"average_{prefix}_progression_all_languages.png"; fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)
    paths[f"Average {metric} progression, all languages"] = path

    path = output_dir / f"average_{prefix}_stage2_ingredient_branches_all_languages.png"
    plot_stage2_branch_graph(overall, path, measure); paths[f"Pooled {metric}s with parallel Stage 2 ingredient branches"] = path
    for lang in languages:
        name = LANGUAGE_NAMES.get(lang, lang)
        values = data[data.language_set == lang].groupby("checkpoint_id", observed=False).value.mean().reindex(plot_order)
        path = output_dir / f"average_{prefix}_stage2_ingredient_branches_{lang}.png"
        plot_stage2_branch_graph(values, path, measure, name); paths[f"{name} {metric}s with parallel Stage 2 ingredient branches"] = path
    return paths


def md_table(headers, rows):
    def cell(v): return str(v).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"] + ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows])


def write_report(path, input_path, config_path, df, checkpoint_order, mode, judge, measure, figure_paths):
    metric, _, _ = metric_text(measure)
    summary = df.groupby("checkpoint_id", observed=False).value.agg(n="count", mean="mean", median="median", sd="std").reindex(checkpoint_order)
    lang_cp = df.groupby(["language_set", "checkpoint_id"], observed=False).value.mean().unstack("checkpoint_id").reindex(index=ordered_languages(df), columns=checkpoint_order)
    lang_summary = df.groupby("language_set").value.agg(n="count", mean="mean", median="median", sd="std").reindex(ordered_languages(df))
    best = summary["mean"].idxmax() if measure == "score" else summary["mean"].idxmin()
    total = df[["language_set", "idiom_id"]].drop_duplicates().shape[0]
    rows = [[cp, int(summary.loc[cp, "n"]), f"{summary.loc[cp, 'mean']:.3f}", f"{summary.loc[cp, 'median']:.2f}", f"{summary.loc[cp, 'sd']:.3f}"] for cp in checkpoint_order]
    matrix = [[LANGUAGE_NAMES.get(lang, lang)] + [f"{lang_cp.loc[lang, cp]:.3f}" for cp in checkpoint_order] for lang in ordered_languages(df)]
    lang_rows = [[LANGUAGE_NAMES.get(lang, lang), int(row.n), f"{row['mean']:.3f}", f"{row['median']:.2f}", f"{row['sd']:.3f}"] for lang, row in lang_summary.iterrows()]
    note = "Rank 1 is best; lower mean rank indicates better relative performance. Each idiom is a separate complete ranking." if measure == "rank" else "Scores are descriptive; pooled values may reflect language-specific judge calibration as well as model differences."
    if measure == "rank":
        note += " Since ranks 1–11 are assigned once per idiom, the mean rank averaged across all checkpoints is fixed at 6; interpret checkpoint-level means instead."
    content = ["# Evaluation analysis", "", f"- Input: `{input_path}`", f"- Checkpoint order: `{config_path}`", f"- Evaluation mode: `{mode}`; judge: `{judge}`", f"- Coverage: {total} idioms, {len(df):,} evaluations, {len(checkpoint_order)} checkpoints, {df.language_set.nunique()} languages.", "", note, "", f"Best checkpoint by mean {metric}: `{best}` ({summary.loc[best, 'mean']:.3f}).", "", f"## Mean {metric} by checkpoint", "", md_table(["Checkpoint", "N", "Mean", "Median", "SD"], rows), "", f"## Mean {metric} by checkpoint and language", "", md_table(["Language"] + checkpoint_order, matrix), "", f"## Mean {metric} by language", "", md_table(["Language", "N", "Mean", "Median", "SD"], lang_rows), "", "## Figures", "", "The duplicate alias `stage2_ingredient2_step4000_ref` is retained in tables but omitted from plots. Stage 2 ingredient runs are parallel branches, not sequential checkpoints.", ""]
    for title, image in figure_paths.items():
        rel = Path(os.path.relpath(image, start=path.parent)).as_posix()
        content += [f"### {title}", "", f"![{title}]({rel})", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(content), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", choices=("score", "rank"), default="score", help="Analyze score or direct-ranking JSONL")
    parser.add_argument("--ranking-mode", choices=("reference_free", "reference_based", "both"), default="both", help="Ranking input(s) when --measure rank")
    parser.add_argument("--input", type=Path, help="Optional single JSONL input; otherwise use mode-specific defaults")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, help="Optional output base directory")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    checkpoints = checkpoint_order_from_config(args.config)

    if args.measure == "score":
        if args.input is None:
            inputs = [("score", DEFAULT_SCORE_INPUT)]
        else:
            inputs = [("score", args.input)]
        base = args.output_dir or DEFAULT_SCORE_OUTPUT
    else:
        if args.input is not None and args.ranking_mode == "both":
            parser.error("With --input, select one --ranking-mode rather than both")
        modes = ["reference_free", "reference_based"] if args.ranking_mode == "both" else [args.ranking_mode]
        inputs = [(mode, args.input or DEFAULT_RANK_INPUTS[mode]) for mode in modes]
        base = args.output_dir or DEFAULT_RANK_OUTPUT

    for mode, input_path in inputs:
        output_dir = base if args.measure == "score" else base / mode
        df, stored_mode, judge = load_evaluations(input_path, checkpoints, args.measure)
        if args.measure == "rank" and not stored_mode.startswith(mode):
            raise ValueError(f"Requested {mode} rankings, but input contains mode {stored_mode}")
        figures_dir = output_dir / "figures"
        figure_paths = create_plots(df, checkpoints, figures_dir, args.measure)
        report = output_dir / "results.md"
        write_report(report, input_path, args.config, df, checkpoints, stored_mode, judge, args.measure, figure_paths)
        print(f"Processed {len(df):,} {args.measure} evaluations for {df[['language_set', 'idiom_id']].drop_duplicates().shape[0]} idioms ({stored_mode}).")
        print(f"Wrote report: {report}")
        print(f"Saved {len(figure_paths)} plots under: {figures_dir}")
    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
