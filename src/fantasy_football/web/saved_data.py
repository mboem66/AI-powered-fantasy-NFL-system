"""Read completed forecasts without running updates, models, or API requests."""

import json
from datetime import datetime, timezone

import polars as pl

from fantasy_football.config import PROJECT_ROOT
from fantasy_football.modeling.weekly_report import kickoff, timestamp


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


def load_full_week(entries, root=PROJECT_ROOT, now=None):
    """Select archived LSTM forecasts per player-game, strictly before kickoff."""
    now = now or datetime.now(timezone.utc)
    season, week = entries[0]["season"], entries[0]["week"]
    schedules = pl.read_parquet(root / f"data/raw/schedules/{season}.parquet").filter(
        (pl.col("season") == season) & (pl.col("week") == week))
    games = {r["game_id"]: r for r in schedules.to_dicts()}
    selected, skipped = {}, 0
    template = None
    for entry in sorted(entries, key=lambda e: e["run"]):
        if (entry["season"], entry["week"]) != (season, week):
            raise ValueError("Full-week entries must belong to one season and week")
        frame = load_forecast(entry)
        template = frame.head(0)
        for row in frame.to_dicts():
            try:
                start = kickoff(games.get(row["game_id"], {}))
                saved = timestamp(row.get("predicted_at_utc"))
                # Check publication time too: a run completed after kickoff is not pregame.
                published = timestamp(entry["saved_at"])
                if start is None or max(saved, published) >= start or max(saved, published) > now:
                    skipped += 1
                    continue
            except (ValueError, TypeError):
                skipped += 1
                continue
            key = (row["player_id"], row["game_id"])
            if key not in selected or saved >= timestamp(selected[key]["predicted_at_utc"]):
                selected[key] = row | {"source_run": entry["run"]}
    result = (pl.DataFrame(list(selected.values()), infer_schema_length=None) if selected else
              template.with_columns(pl.lit(None, dtype=pl.String).alias("source_run")))
    return result, skipped
