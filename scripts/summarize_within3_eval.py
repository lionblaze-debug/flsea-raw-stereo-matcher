from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


METRICS = (
    ("selection_score_clean", False),
    ("dense_score_clean", False),
    ("scaled_abs_rel", False),
    ("unscaled_abs_rel", False),
    ("prediction_to_gt_scale", None),
    ("scaled_std_ratio", None),
    ("scaled_iqr_ratio", None),
    ("scaled_p90_p10_ratio", None),
    ("edge_recall", True),
    ("texture_leak", False),
    ("visible_smooth_abs_rel", False),
    ("visible_boundary_abs_rel", False),
    ("occluded_boundary_abs_rel", False),
    ("projectable_boundary_abs_rel", False),
    ("visible_boundary_gradient_auroc", True),
    ("endpoint_error_median_px", False),
    ("endpoint_hit_at_5px", True),
    ("boundary_endpoint_error_median_px", False),
    ("boundary_endpoint_hit_at_5px", True),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize paired within-scene stereo evaluations."
    )
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--arms",
        nargs="+",
        default=("baseline", "ace02"),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=("20261219", "20261220", "20261221"),
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=("canyon1", "canyon2", "rock_garden2"),
    )
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    center = mean(values)
    return math.sqrt(
        sum((value - center) ** 2 for value in values)
        / (len(values) - 1)
    )


def read_metrics(
    eval_root: Path,
    arms: list[str],
    seeds: list[str],
    scenes: list[str],
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    table: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    missing: list[str] = []
    for arm in arms:
        table[arm] = {}
        for seed in seeds:
            table[arm][seed] = {}
            for scene in scenes:
                path = (
                    eval_root
                    / arm
                    / f"seed{seed}"
                    / scene
                    / "eval_clean.json"
                )
                if not path.exists():
                    missing.append(str(path))
                    continue
                table[arm][seed][scene] = json.loads(
                    path.read_text(encoding="utf-8")
                )
    if missing:
        raise FileNotFoundError(
            "missing evaluation files:\n" + "\n".join(missing)
        )
    return table


def main() -> int:
    args = parse_args()
    arms = list(args.arms)
    if len(arms) != 2:
        raise ValueError("exactly two arms are required for paired summary")
    reference_arm, treatment_arm = arms
    seeds = list(args.seeds)
    scenes = list(args.scenes)
    table = read_metrics(args.eval_root, arms, seeds, scenes)

    arm_scene_means: dict[str, dict[str, dict[str, object]]] = {}
    arm_macro: dict[str, dict[str, dict[str, object]]] = {}
    for arm in arms:
        arm_scene_means[arm] = {}
        arm_macro[arm] = {}
        for scene in scenes:
            arm_scene_means[arm][scene] = {}
            for key, _ in METRICS:
                values = [
                    float(table[arm][seed][scene][key])
                    for seed in seeds
                    if table[arm][seed][scene].get(key) is not None
                ]
                arm_scene_means[arm][scene][key] = {
                    "mean": mean(values) if values else None,
                    "std": sample_std(values) if values else None,
                    "n": len(values),
                }
        for key, _ in METRICS:
            per_seed: list[float] = []
            for seed in seeds:
                values = [
                    float(table[arm][seed][scene][key])
                    for scene in scenes
                    if table[arm][seed][scene].get(key) is not None
                ]
                if values:
                    per_seed.append(mean(values))
            arm_macro[arm][key] = {
                "mean": mean(per_seed) if per_seed else None,
                "std": sample_std(per_seed) if per_seed else None,
                "n_seeds": len(per_seed),
            }

    paired: dict[str, dict[str, object]] = {}
    for key, higher_is_better in METRICS:
        deltas: list[float] = []
        wins: int | None = (
            0 if higher_is_better is not None else None
        )
        for seed in seeds:
            for scene in scenes:
                base = table[reference_arm][seed][scene].get(key)
                treat = table[treatment_arm][seed][scene].get(key)
                if base is None or treat is None:
                    continue
                delta = float(treat) - float(base)
                deltas.append(delta)
                if (
                    higher_is_better is not None
                    and (delta > 0) == higher_is_better
                    and delta != 0
                ):
                    wins += 1
        per_scene_delta: dict[str, dict[str, object]] = {}
        for scene in scenes:
            scene_deltas = []
            scene_wins: int | None = (
                0 if higher_is_better is not None else None
            )
            for seed in seeds:
                base = table[reference_arm][seed][scene].get(key)
                treat = table[treatment_arm][seed][scene].get(key)
                if base is None or treat is None:
                    continue
                delta = float(treat) - float(base)
                scene_deltas.append(delta)
                if (
                    higher_is_better is not None
                    and (delta > 0) == higher_is_better
                    and delta != 0
                ):
                    scene_wins += 1
            per_scene_delta[scene] = {
                "mean_delta": (
                    mean(scene_deltas) if scene_deltas else None
                ),
                "wins": scene_wins,
                "n": len(scene_deltas),
            }
        paired[key] = {
            "higher_is_better": higher_is_better,
            "mean_delta": mean(deltas) if deltas else None,
            "wins": wins,
            "n_pairs": len(deltas),
            "per_scene": per_scene_delta,
        }

    summary = {
        "eval_root": str(args.eval_root),
        "arms": arms,
        "seeds": seeds,
        "scenes": scenes,
        "macro_mean": arm_macro,
        "per_scene_mean": arm_scene_means,
        "paired": paired,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    lines = [
        "# Within-Scene Three-Scene Evaluation",
        "",
        "## Macro Average Across Scenes",
        "",
        f"| Metric | {reference_arm} | {treatment_arm} | Delta | "
        "Wins |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, _ in METRICS:
        base = arm_macro[reference_arm][key]
        treat = arm_macro[treatment_arm][key]
        pair = paired[key]
        base_text = (
            f"{base['mean']:.5f} +/- {base['std']:.5f}"
            if base["mean"] is not None
            else "n/a"
        )
        treat_text = (
            f"{treat['mean']:.5f} +/- {treat['std']:.5f}"
            if treat["mean"] is not None
            else "n/a"
        )
        delta_text = (
            f"{pair['mean_delta']:+.5f}"
            if pair["mean_delta"] is not None
            else "n/a"
        )
        wins_text = (
            f"{pair['wins']}/{pair['n_pairs']}"
            if pair["wins"] is not None
            else "n/a"
        )
        lines.append(
            f"| `{key}` | {base_text} | {treat_text} | "
            f"{delta_text} | {wins_text} |"
        )
    lines.extend(["", "## Per-Scene Pairwise Delta", ""])
    for key, _ in METRICS:
        pair = paired[key]
        deltas = []
        for scene in scenes:
            scene_info = pair["per_scene"][scene]
            delta = scene_info["mean_delta"]
            if delta is None:
                deltas.append(f"{scene}: n/a")
            elif scene_info["wins"] is None:
                deltas.append(f"{scene}: {delta:+.5f} (neutral)")
            else:
                deltas.append(
                    f"{scene}: {delta:+.5f} "
                    f"({scene_info['wins']}/{scene_info['n']})"
                )
        lines.append(f"- `{key}`: " + "; ".join(deltas))
    (args.out_dir / "summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
