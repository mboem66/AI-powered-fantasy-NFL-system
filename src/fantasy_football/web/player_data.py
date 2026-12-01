"""Player identities and exact-run supporting facts for profiles and lineups."""

from datetime import date
import json
from pathlib import Path

import polars as pl

from fantasy_football.config import PROJECT_ROOT
from fantasy_football.modeling import risk
from fantasy_football.recommendations.player_context import availability_sentence


def player_catalog(entry, predictions, root=PROJECT_ROOT):
    players = {}
    path = root / f"data/raw/rosters/{entry['season']}.parquet"
    if path.exists():
        frame = pl.read_parquet(path).filter((pl.col("week") <= entry["week"]) &
            pl.col("position").is_in(["QB", "RB", "WR", "TE"]) & pl.col("gsis_id").is_not_null())
        for group in frame.sort("week").partition_by("gsis_id"):
            latest = group.filter(pl.col("week") == group["week"].max()).to_dicts()
            row = latest[0]
            players[row["gsis_id"]] = {"player_id": row["gsis_id"], "player_display_name": row["full_name"],
                "position": row["position"], "team": " / ".join(sorted({r["team"] for r in latest if r["team"]}))}
    for row in predictions.to_dicts():
        players[row["player_id"]] = {key: row[key] for key in ("player_id", "player_display_name", "position", "team")}
    return sorted(players.values(), key=lambda r: r["player_display_name"])


def outlooks(entry, root=PROJECT_ROOT):
    found = {}
    for path in sorted((root / "artifacts/task4/outlooks").glob("[0-9]*/manifest.json")):
        if not (path.parent / "OUTLOOKS.md").exists():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if Path(report["prediction_run"]).resolve() != entry["folder"].resolve():
            continue
        for item in report["results"]:
            if not item.get("errors") and item.get("outlook"):
                # Availability is rendered fresh from the saved report, not old prose.
                draft, facts = item.get("draft", {}), item.get("facts", {})
                text = " ".join(filter(None, [draft.get("projection"), draft.get("performance"),
                    facts.get("matchup_sentence"), draft.get("risk")]))
                found[(item["player_id"], item["game_id"])] = {"text": text, "saved_at": report["created_at_utc"]}
    return found


def risk_model(entry, root=PROJECT_ROOT):
    summary = json.loads((entry["folder"] / "summary.json").read_text())
    path, model = risk.load_model(root, summary["selection_run"], required=False)
    if model and entry["season"] <= model["calibration_season"]:
        return None, None
    return path, model


def profile(entry, prediction, root=PROJECT_ROOT):
    rows = pl.read_parquet(entry["folder"] / "upcoming_rows.parquet").filter(
        (pl.col("player_id") == prediction["player_id"]) & (pl.col("game_id") == prediction["game_id"]))
    if rows.height != 1:
        raise ValueError("Expected one matching saved player-game input")
    row = rows.row(0, named=True) | prediction
    history_path = root / "data/processed/player_games.parquet"
    history = pl.DataFrame()
    if history_path.exists():
        # Show only the sequence's earlier games; current results are a separate page.
        history = pl.read_parquet(history_path).filter((pl.col("player_id") == row["player_id"]) &
            pl.col("game_id").is_in(row["history_game_ids"]) &
            (pl.col("game_date") < date.fromisoformat(entry["feature_cutoff"]))).sort("week")
    return row, history, availability_sentence(row)
