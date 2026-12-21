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
        description="Summarize zero-training fusion diagnostics."
    )
    parser.add_argument("--balanced-eval-root", type=Path, required=True)
    parser.add_argument("--fusion-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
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
    parser.add_argument("--alpha", default="0.5")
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


def load_variants(
    balanced_eval_root: Path,
    fusion_root: Path,
    seeds: list[str],
    scenes: list[str],
    alpha: str,
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    paths: dict[str, dict[str, Path]] = {
        "baseline": {
            seed: balanced_eval_root / "baseline" / f"seed{seed}"
            for seed in seeds
        },
        "ace02": {
            seed: balanced_eval_root / "ace02" / f"seed{seed}"
            for seed in seeds
        },
        "fusion_log_depth": {
            seed: (
                fusion_root
                / "log_depth"
                / f"alpha{alpha}"
                / f"seed{seed}"
            )
            for seed in seeds
        },
        "fusion_weight": {
            seed: (
                fusion_root
                / "weight"
                / f"alpha{alpha}"
                / f"seed{seed}"
            )
            for seed in seeds
        },
    }
    table: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    missing: list[str] = []
    for variant, per_seed in paths.items():
        table[variant] = {}
        for seed in seeds:
            table[variant][seed] = {}
            for scene in scenes:
                path = per_seed[seed] / scene / "eval_clean.json"
                if not path.exists():
                    missing.append(str(path))
                    continue
                table[variant][seed][scene] = json.loads(
                    path.read_text(encoding="utf-8")
                )
    if missing:
        raise FileNotFoundError(
            "missing fusion evaluation files:\n" + "\n".join(missing)
        )
    return table


def main() -> int:
    args = parse_args()
    seeds = list(args.seeds)
    scenes = list(args.scenes)
    table = load_variants(
        args.balanced_eval_root,
        args.fusion_root,
        seeds,
        scenes,
        str(args.alpha),
    )

    summary: dict[str, object] = {
        "seeds": seeds,
        "scenes": scenes,
        "alpha": args.alpha,
        "variants": {},
    }
    for variant in table:
        per_seed_macro: dict[str, dict[str, float | None]] = {}
        per_scene_mean: dict[str, dict[str, float | None]] = {}
        macro: dict[str, dict[str, float | None]] = {}
        for key, _ in METRICS:
            per_seed_values: list[float] = []
            for seed in seeds:
                scene_values = [
                    float(table[variant][seed][scene][key])
                    for scene in scenes
                    if table[variant][seed][scene].get(key) is not None
                ]
                value = mean(scene_values) if scene_values else None
                per_seed_macro.setdefault(seed, {})[key] = value
                if value is not None:
                    per_seed_values.append(value)
            macro[key] = {
                "mean": (
                    mean(per_seed_values)
                    if per_seed_values
                    else None
                ),
                "std": (
                    sample_std(per_seed_values)
                    if per_seed_values
                    else None
                ),
            }
            scene_means: list[float] = []
            for scene in scenes:
                values = [
                    float(table[variant][seed][scene][key])
                    for seed in seeds
                    if table[variant][seed][scene].get(key)
                    is not None
                ]
                scene_value = mean(values) if values else None
                per_scene_mean.setdefault(scene, {})[key] = (
                    scene_value
                )
                if scene_value is not None:
                    scene_means.append(scene_value)
        summary["variants"][variant] = {
            "macro": macro,
            "per_seed_macro": per_seed_macro,
            "per_scene_mean": per_scene_mean,
        }

    references = {
        "fusion_log_depth": ("baseline", "ace02"),
        "fusion_weight": ("baseline", "ace02"),
    }
    paired: dict[str, object] = {}
    for variant, (ref_low, ref_high) in references.items():
        variant_entry: dict[str, object] = {}
        for ref_name in (ref_low, ref_high):
            deltas: dict[str, object] = {}
            for key, higher_is_better in METRICS:
                values: list[float] = []
                wins: int | None = (
                    0 if higher_is_better is not None else None
                )
                for seed in seeds:
                    for scene in scenes:
                        a = table[variant][seed][scene].get(key)
                        b = table[ref_name][seed][scene].get(key)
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
            variant_entry[f"vs_{ref_name}"] = deltas
        checks: dict[str, bool] = {}
        macro_v = summary["variants"][variant]["macro"]
        macro_base = summary["variants"]["baseline"]["macro"]
        macro_ace = summary["variants"]["ace02"]["macro"]
        for key in (
            "dense_score_clean",
            "visible_smooth_abs_rel",
            "visible_boundary_abs_rel",
            "scaled_abs_rel",
        ):
            checks[f"{key}_le_baseline"] = bool(
                float(macro_v[key]["mean"])
                <= float(macro_base[key]["mean"])
            )
        for key in (
            "endpoint_error_median_px",
            "occluded_boundary_abs_rel",
        ):
            checks[f"{key}_le_ace02"] = bool(
                float(macro_v[key]["mean"])
                <= float(macro_ace[key]["mean"])
            )
        checks["texture_leak_le_baseline"] = bool(
            float(macro_v["texture_leak"]["mean"])
            <= float(macro_base["texture_leak"]["mean"])
        )
        checks["all_pass"] = all(checks.values())
        variant_entry["pareto_checks"] = checks
        paired[variant] = variant_entry
    summary["paired"] = paired

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    lines = [
        "# Within-Scene Balanced Fusion Diagnostics",
        "",
        f"Fixed alpha: `{args.alpha}`",
        "",
        "## Macro Over Scenes and Seeds",
        "",
        "| Metric | baseline | ace02 | fusion_log_depth | "
        "fusion_weight |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, _ in METRICS:
        values = [
            summary["variants"][variant]["macro"][key]["mean"]
            for variant in (
                "baseline",
                "ace02",
                "fusion_log_depth",
                "fusion_weight",
            )
        ]
        text = [
            f"{float(value):.5f}" if value is not None else "n/a"
            for value in values
        ]
        lines.append(f"| `{key}` | " + " | ".join(text) + " |")

    lines.extend(["", "## Fusion Delta Checks", ""])
    for variant in ("fusion_log_depth", "fusion_weight"):
        lines.append(f"- `{variant}` checks: "
                     + json.dumps(
                         paired[variant]["pareto_checks"],
                         sort_keys=True,
                     ))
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
                value = paired[variant][f"vs_{ref}"][key][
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
