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
    ("visible_smooth_abs_rel", False),
    ("visible_boundary_abs_rel", False),
    ("occluded_boundary_abs_rel", False),
    ("projectable_boundary_abs_rel", False),
    ("visible_boundary_gradient_auroc", True),
    ("texture_leak", False),
    ("scaled_std_ratio", None),
    ("scaled_iqr_ratio", None),
    ("scaled_p90_p10_ratio", None),
    ("edge_recall", None),
    ("endpoint_error_median_px", False),
    ("endpoint_hit_at_5px", True),
    ("boundary_endpoint_error_median_px", False),
    ("boundary_endpoint_hit_at_5px", True),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize balanced within3 Pareto arms."
    )
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--arms",
        nargs="+",
        default=("baseline", "ace02", "ce1_photo", "mid"),
    )
    parser.add_argument(
        "--compare-arms",
        nargs="*",
        default=None,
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


def main() -> int:
    args = parse_args()
    arms = list(args.arms)
    compare_arms = (
        list(args.compare_arms)
        if args.compare_arms is not None
        else [arm for arm in arms if arm not in ("baseline", "ace02")]
    )
    seeds = list(args.seeds)
    scenes = list(args.scenes)
    table: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    missing: list[str] = []
    for arm in arms:
        table[arm] = {}
        for seed in seeds:
            table[arm][seed] = {}
            for scene in scenes:
                path = (
                    args.eval_root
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
            "missing Pareto evaluation files:\n" + "\n".join(missing)
        )

    summary: dict[str, object] = {
        "arms": arms,
        "seeds": seeds,
        "scenes": scenes,
        "variants": {},
    }
    for arm in arms:
        macro: dict[str, dict[str, float | None]] = {}
        per_seed_macro: dict[str, dict[str, float | None]] = {}
        per_scene_mean: dict[str, dict[str, float | None]] = {}
        for key, _ in METRICS:
            seed_values: list[float] = []
            for seed in seeds:
                values = [
                    float(table[arm][seed][scene][key])
                    for scene in scenes
                    if table[arm][seed][scene].get(key) is not None
                ]
                value = mean(values) if values else None
                per_seed_macro.setdefault(seed, {})[key] = value
                if value is not None:
                    seed_values.append(value)
            macro[key] = {
                "mean": mean(seed_values) if seed_values else None,
                "std": (
                    sample_std(seed_values)
                    if seed_values
                    else None
                ),
            }
            for scene in scenes:
                values = [
                    float(table[arm][seed][scene][key])
                    for seed in seeds
                    if table[arm][seed][scene].get(key)
                    is not None
                ]
                per_scene_mean.setdefault(scene, {})[key] = (
                    mean(values) if values else None
                )
        summary["variants"][arm] = {  # type: ignore[index]
            "macro": macro,
            "per_seed_macro": per_seed_macro,
            "per_scene_mean": per_scene_mean,
        }

    comparisons: dict[str, object] = {}
    for arm in compare_arms:
        comparisons[arm] = {}
        for ref in ("baseline", "ace02"):
            deltas: dict[str, object] = {}
            for key, higher_is_better in METRICS:
                values: list[float] = []
                wins: int | None = (
                    0 if higher_is_better is not None else None
                )
                for seed in seeds:
                    for scene in scenes:
                        a = table[arm][seed][scene].get(key)
                        b = table[ref][seed][scene].get(key)
                        if a is None or b is None:
                            continue
                        delta = float(a) - float(b)
                        values.append(delta)
                        if (
                            higher_is_better is not None
                            and (delta > 0) == higher_is_better
                            and delta != 0
                        ):
                            wins += 1
                deltas[key] = {
                    "mean_delta": mean(values) if values else None,
                    "wins": wins,
                    "n_pairs": len(values),
                }
            comparisons[arm][f"vs_{ref}"] = deltas  # type: ignore[index]
        macro = summary["variants"][arm]["macro"]  # type: ignore[index]
        base = summary["variants"]["baseline"]["macro"]  # type: ignore[index]
        ace = summary["variants"]["ace02"]["macro"]  # type: ignore[index]
        checks = {
            "dense_le_baseline": bool(
                float(macro["dense_score_clean"]["mean"])
                <= float(base["dense_score_clean"]["mean"])
            ),
            "smooth_le_baseline": bool(
                float(macro["visible_smooth_abs_rel"]["mean"])
                <= float(base["visible_smooth_abs_rel"]["mean"])
            ),
            "visible_boundary_le_baseline": bool(
                float(macro["visible_boundary_abs_rel"]["mean"])
                <= float(base["visible_boundary_abs_rel"]["mean"])
            ),
            "scaled_absrel_le_baseline": bool(
                float(macro["scaled_abs_rel"]["mean"])
                <= float(base["scaled_abs_rel"]["mean"])
            ),
            "endpoint_le_ace02": bool(
                float(macro["endpoint_error_median_px"]["mean"])
                <= float(ace["endpoint_error_median_px"]["mean"])
            ),
            "occluded_le_ace02": bool(
                float(macro["occluded_boundary_abs_rel"]["mean"])
                <= float(ace["occluded_boundary_abs_rel"]["mean"])
            ),
            "texture_le_baseline": bool(
                float(macro["texture_leak"]["mean"])
                <= float(base["texture_leak"]["mean"])
            ),
        }
        checks["all_pass"] = all(checks.values())
        comparisons[arm]["pareto_checks"] = checks  # type: ignore[index]
    summary["comparisons"] = comparisons

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    lines = [
        "# Within-Scene Balanced Pareto Arms",
        "",
        "## Macro Over Scenes and Seeds",
        "",
        "| Metric | " + " | ".join(arms) + " |",
        "| --- | " + " | ".join("---:" for _ in arms) + " |",
    ]
    for key, _ in METRICS:
        values = [
            summary["variants"][arm]["macro"][key]["mean"]  # type: ignore[index]
            for arm in arms
        ]
        lines.append(
            f"| `{key}` | "
            + " | ".join(
                f"{float(value):.5f}" if value is not None else "n/a"
                for value in values
            )
            + " |"
        )

    lines.extend(["", "## Pareto Checks", ""])
    for arm in compare_arms:
        lines.append(
            f"- `{arm}`: "
            + json.dumps(
                comparisons[arm]["pareto_checks"],  # type: ignore[index]
                sort_keys=True,
            )
        )
        for ref in ("baseline", "ace02"):
            pieces = []
            for key in (
                "dense_score_clean",
                "visible_smooth_abs_rel",
                "visible_boundary_abs_rel",
                "occluded_boundary_abs_rel",
                "texture_leak",
                "scaled_abs_rel",
                "endpoint_error_median_px",
            ):
                value = comparisons[arm][f"vs_{ref}"][key][
                    "mean_delta"
                ]
                pieces.append(f"{key}={value:+.5f}")
            lines.append(f"  - vs `{ref}`: " + ", ".join(pieces))
    (args.out_dir / "summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
