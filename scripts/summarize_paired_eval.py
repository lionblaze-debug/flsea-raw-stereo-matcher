from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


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
    ("scaled_std_ratio", False),
    ("scaled_iqr_ratio", False),
    ("scaled_p90_p10_ratio", False),
    ("edge_recall", None),
    ("endpoint_error_median_px", False),
    ("endpoint_hit_at_5px", True),
    ("boundary_endpoint_error_median_px", False),
    ("boundary_endpoint_hit_at_5px", True),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Paired scene-seed metric deltas and bootstrap confidence "
            "intervals for two within3 evaluation arms."
        )
    )
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--reference-arm", required=True)
    parser.add_argument("--candidate-arm", required=True)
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
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def load_eval(
    eval_root: Path,
    arm: str,
    seed: str,
    scene: str,
) -> dict:
    path = (
        eval_root
        / arm
        / f"seed{seed}"
        / scene
        / "eval_clean.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    rows = []
    for seed in args.seeds:
        for scene in args.scenes:
            reference = load_eval(
                args.eval_root,
                args.reference_arm,
                seed,
                scene,
            )
            candidate = load_eval(
                args.eval_root,
                args.candidate_arm,
                seed,
                scene,
            )
            rows.append(
                {
                    "seed": str(seed),
                    "scene": scene,
                    "reference": reference,
                    "candidate": candidate,
                }
            )

    rng = np.random.default_rng(20261222)
    summary = {
        "eval_root": str(args.eval_root),
        "reference_arm": args.reference_arm,
        "candidate_arm": args.candidate_arm,
        "pairs": len(rows),
        "metrics": {},
    }
    for key, higher_is_better in METRICS:
        reference_values = np.asarray(
            [
                float(row["reference"][key])
                for row in rows
                if row["reference"].get(key) is not None
            ],
            dtype=np.float64,
        )
        candidate_values = np.asarray(
            [
                float(row["candidate"][key])
                for row in rows
                if row["candidate"].get(key) is not None
            ],
            dtype=np.float64,
        )
        count = min(len(reference_values), len(candidate_values))
        reference_values = reference_values[:count]
        candidate_values = candidate_values[:count]
        if count == 0:
            continue
        deltas = candidate_values - reference_values
        bootstrap_means = np.empty(args.bootstrap, dtype=np.float64)
        for index in range(args.bootstrap):
            sampled = rng.integers(0, count, size=count)
            bootstrap_means[index] = float(
                deltas[sampled].mean()
            )
        if higher_is_better is None:
            wins = None
        elif higher_is_better:
            wins = int((deltas > 0).sum())
        else:
            wins = int((deltas < 0).sum())
        per_scene = {}
        for scene in args.scenes:
            scene_deltas = []
            for row, delta in zip(rows[:count], deltas):
                if row["scene"] == scene:
                    scene_deltas.append(float(delta))
            per_scene[scene] = (
                float(np.mean(scene_deltas))
                if scene_deltas
                else None
            )
        per_seed = {}
        for seed in args.seeds:
            seed_deltas = []
            for row, delta in zip(rows[:count], deltas):
                if row["seed"] == str(seed):
                    seed_deltas.append(float(delta))
            per_seed[str(seed)] = (
                float(np.mean(seed_deltas))
                if seed_deltas
                else None
            )
        summary["metrics"][key] = {
            "reference_mean": float(reference_values.mean()),
            "candidate_mean": float(candidate_values.mean()),
            "mean_delta": float(deltas.mean()),
            "std_delta": float(deltas.std(ddof=1))
            if count > 1
            else 0.0,
            "bootstrap_ci95": [
                float(np.quantile(bootstrap_means, 0.025)),
                float(np.quantile(bootstrap_means, 0.975)),
            ],
            "higher_is_better": higher_is_better,
            "wins": wins,
            "pairs": count,
            "per_scene": per_scene,
            "per_seed": per_seed,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

