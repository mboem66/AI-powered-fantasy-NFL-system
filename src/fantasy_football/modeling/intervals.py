"""Position-specific prediction intervals, calibrated without evaluation outcomes."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from fantasy_football.modeling.risk import sha256

POSITIONS = ("QB", "RB", "WR", "TE")
METHOD = "position_projection_absolute_error_conformal_v2"
NOTE = ("80% is a target population coverage, not confidence in an exact score or a chance of playing. "
        "Intervals use 2025 out-of-sample LSTM errors; 2026 evaluation is retrospective. "
        "Refitting, repeated players, and changing NFL conditions limit exchangeability, so the "
        "usual split-conformal coverage guarantee is not claimed for this deployment.")


def conformal_radius(errors, coverage=0.8):
    """Use the finite-sample order statistic, not an interpolated percentile."""
    values = np.asarray(errors, dtype=float)
    if not 0 < coverage < 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite absolute errors and coverage between zero and one")
    rank = math.ceil((len(values) + 1) * coverage)
    if rank > len(values):
        raise ValueError("Too few calibration scores for a finite interval at this coverage")
    return float(np.sort(values)[rank - 1])


def projection_band(prediction):
    return "under_5" if prediction < 5 else "5_to_15" if prediction < 15 else "15_plus"


def fit(frame):
    """Freeze 80% position intervals from finite 2025 predictions only."""
    if frame.is_empty() or set(frame["season"]) != {2025}:
        raise ValueError("Calibration requires 2025 out-of-sample predictions")
    if frame.unique(["player_id", "game_id"]).height != frame.height:
        raise ValueError("Duplicate calibration player-games")
    if not set(frame["position"]) <= set(POSITIONS):
        raise ValueError("Unexpected calibration position")
    usable = frame.filter(pl.col("lstm_prediction").is_finite() & pl.col("target_ppr_points").is_finite())
    groups = {}
    for position in POSITIONS:
        rows = usable.filter(pl.col("position") == position)
        if rows.height < 100:
            raise ValueError(f"Need at least 100 calibration rows for {position}")
        errors = (rows["target_ppr_points"] - rows["lstm_prediction"]).abs()
        groups[position] = {"radius": conformal_radius(errors), "records": rows.height}
        # Fixed bands distinguish low-usage players from high projections.
        # Sparse bands use the position pool rather than an unstable small sample.
        for band in ("under_5", "5_to_15", "15_plus"):
            selected = [r for r in rows.to_dicts() if projection_band(r["lstm_prediction"]) == band]
            if len(selected) >= 100:
                groups[f"{position}:{band}"] = {
                    "radius": conformal_radius([abs(r["target_ppr_points"] - r["lstm_prediction"]) for r in selected]),
                    "records": len(selected)}
    return {"method": METHOD, "coverage": 0.8,
            "calibration_season": 2025, "groups": groups, "note": NOTE,
            "excluded_nonfinite": frame.height - usable.height}


def estimate(model, position, prediction):
    if position not in model["groups"] or not math.isfinite(prediction):
        raise ValueError("Interval requires a supported position and finite LSTM prediction")
    key = f"{position}:{projection_band(prediction)}"
    pool = model["groups"].get(key, model["groups"][position])
    radius = pool["radius"]
    # Negative PPR is possible. Clipping would change the calibrated interval.
    return {"lower": prediction - radius, "upper": prediction + radius,
            "nominal_coverage": model["coverage"], "calibration_records": pool["records"],
            "calibration_group": key if key in model["groups"] else position}


def load(root, selection_run, required=False):
    for path in sorted((root / "artifacts/task6/intervals").glob("[0-9]*/model.json"), reverse=True):
        model = json.loads(path.read_text(encoding="utf-8"))
        if model["source_run"] != Path(selection_run).name:
            continue
        if model["method"] != METHOD:
            continue
        for relative, digest in model["source_hashes"].items():
            if sha256(root / relative) != digest:
                raise ValueError("Interval calibration source changed; recalibrate before using it")
        return path, model
    if required:
        raise ValueError("Run fantasy_football.modeling.calibrate_intervals first")
    return None, None


def attach_to_run(folder, root, selection_run, now=None):
    """Save interval annotations with NEW forecasts; never rewrite older archives."""
    path, model = load(root, selection_run)
    if model is None:
        return
    created = (now or datetime.now(timezone.utc)).isoformat()
    rows = []
    for row in pl.read_parquet(folder / "predictions.parquet").to_dicts():
        if row.get("prediction_method") != "lstm" or row["season"] <= model["calibration_season"]:
            continue
        rows.append({k: row[k] for k in ("player_id", "game_id", "season", "week", "position", "predicted_ppr_points")} |
                    estimate(model, row["position"], row["predicted_ppr_points"]) |
                    {"calibration_id": path.parent.name, "calibration_sha256": sha256(path),
                     "interval_created_at_utc": created, "predicted_at_utc": row["predicted_at_utc"]})
    if rows:
        pl.DataFrame(rows).write_parquet(folder / "prediction_intervals.parquet")


def summarize(rows):
    """Coverage and width together; bootstrap whole games for descriptive CIs."""
    reports = []
    for label in ("overall", *POSITIONS, "projection_under_5", "projection_5_to_15", "projection_15_plus"):
        group = [r for r in rows if label == "overall" or r["position"] == label or
                 (label == "projection_under_5" and r["prediction"] < 5) or
                 (label == "projection_5_to_15" and 5 <= r["prediction"] < 15) or
                 (label == "projection_15_plus" and r["prediction"] >= 15)]
        if not group:
            continue
        games = {}
        for r in group:
            hit = r["lower"] <= r["actual"] <= r["upper"]
            count, hits = games.get(r["game_id"], (0, 0))
            games[r["game_id"]] = (count + 1, hits + hit)
        counts, hits = np.asarray(list(games.values())).T
        rng = np.random.default_rng(42)
        samples = rng.integers(len(games), size=(1000, len(games)))
        rates = hits[samples].sum(1) / counts[samples].sum(1)
        reports.append({"group": label, "records": len(group), "games": len(games),
                        "coverage": float(hits.sum() / counts.sum()),
                        "coverage_ci_low": float(np.quantile(rates, .025)) if len(games) >= 10 else None,
                        "coverage_ci_high": float(np.quantile(rates, .975)) if len(games) >= 10 else None,
                        "mean_width": float(np.mean([r["upper"] - r["lower"] for r in group]))})
    return reports
