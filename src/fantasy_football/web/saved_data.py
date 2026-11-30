"""Read completed forecasts without running updates, models, or API requests."""

import json

import polars as pl

from fantasy_football.config import PROJECT_ROOT


def forecast_catalog(root=PROJECT_ROOT):
    """Keep each archived run separate, including runs covering multiple weeks."""
    catalog, warnings = [], []
    for folder in sorted((root / "artifacts/task3/weekly").glob("[0-9]*"), reverse=True):
        required = ("summary.json", "predictions.parquet", "upcoming_rows.parquet", "upcoming_sequences.npz")
        if not all((folder / name).is_file() for name in required):
            continue
        try:
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            weeks = pl.scan_parquet(folder / "predictions.parquet").select("season", "week").unique().collect()
            for row in weeks.to_dicts():
                if row["season"] is None or row["week"] is None:
                    raise ValueError("Missing season/week")
                catalog.append(row | {"folder": folder, "run": folder.name,
                                      "saved_at": summary.get("created_at_utc", "Unknown"),
                                      "feature_cutoff": summary.get("feature_cutoff_exclusive", "Unknown")})
        except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
            warnings.append(f"Could not read saved run {folder.name}: {exc}")
    return catalog, warnings


def load_forecast(entry):
    """Return exactly one selected run/week; never merge or silently fall back."""
    frame = pl.read_parquet(entry["folder"] / "predictions.parquet").filter(
        (pl.col("season") == entry["season"]) & (pl.col("week") == entry["week"]) &
        (pl.col("prediction_method") == "lstm"))
    if frame.unique(["player_id", "game_id"]).height != frame.height:
        raise ValueError("Duplicate player-game records in the selected forecast")
    if frame.filter(pl.col("predicted_ppr_points").is_null() | ~pl.col("predicted_ppr_points").is_finite()).height:
        raise ValueError("Selected forecast contains missing or nonfinite projections")
    return frame
