"""Add experimental risk estimates to a saved weekly LSTM run in a separate output."""

import argparse
from datetime import datetime, timezone
import json

import polars as pl

from fantasy_football.config import PROJECT_ROOT, load_settings
from fantasy_football.data.storage import pending_run, publish_run
from fantasy_football.modeling import risk
from fantasy_football.rag.build_index import source_run
from fantasy_football.recommendations.generate_outlooks import save


def predict(week, season, root=PROJECT_ROOT, run=None):
    if not 1 <= week <= 18:
        raise ValueError("Regular-season week must be between 1 and 18")
    folder, predictions = source_run(root, season, week, run)
    summary = json.loads((folder / "summary.json").read_text())
    path, model = risk.load_model(root, summary["selection_run"])
    if season <= model["calibration_season"]:
        raise ValueError("Weekly risk must be after the calibration season")
    if predictions.unique(["player_id", "game_id"]).height != predictions.height:
        raise ValueError("Duplicate saved player-game predictions")
    selected = predictions.filter(pl.col("prediction_method") == "lstm")
    if selected.is_empty():
        raise ValueError("No LSTM predictions in this run")
    rows = []
    for row in selected.to_dicts():
        result = risk.estimate(model, row["position"], row["predicted_ppr_points"])
        rows.append(row | {key: result[key] for key in ("bust_below", "boom_above", "residual_count")} |
                    {f"probability_{key}": value for key, value in result["probabilities"].items()})
    frame = pl.DataFrame(rows)
    parent = root / "artifacts/task6/weekly"
    parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    output = parent / now.strftime("%Y%m%dT%H%M%S%fZ")
    report = {"created_at_utc": now.isoformat(), "season": season, "week": week,
              "prediction_run": str(folder), "risk_model": str(path), "records": frame.height,
              "excluded_non_lstm": predictions.height - selected.height, "settings": model["settings"],
              "source_hashes": {str(p.relative_to(root)): risk.sha256(p)
                                for p in (path, folder / "predictions.parquet", folder / "summary.json")},
              "note": risk.NOTE + " These are annotations generated now for the saved forecast pool, including any games "
              "that have since started; they are not backdated live forecasts. Existing predictions are unchanged."}
    with pending_run(parent) as temporary:
        staged = temporary / "result"
        staged.mkdir()
        frame.write_parquet(staged / "risk_predictions.parquet")
        # Retain list-valued provenance in Parquet; export scalar fields to CSV.
        scalar = [name for name, dtype in frame.schema.items() if not dtype.is_nested()]
        frame.select(scalar).write_csv(staged / "risk_predictions.csv")
        save(staged / "summary.json", report)
        publish_run(staged, output)
    with pl.Config(tbl_formatting="ASCII_MARKDOWN", tbl_cols=-1, tbl_width_chars=160, float_precision=3):
        print(frame.select("player_display_name", "position", "predicted_ppr_points", "bust_below", "boom_above",
                           "probability_bust", "probability_normal", "probability_boom", "probability_at_least_20")
              if 20 in model["settings"]["scoring_targets"] else frame.head(10))
    print("Probabilities use 0-1 values: 0.25 means 25%.")
    print(f"Saved {frame.height} risk estimates: {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("--season", type=int, default=load_settings()["data"]["current_season"])
    parser.add_argument("--run", help="Exact saved LSTM weekly folder; otherwise latest for the requested week")
    args = parser.parse_args()
    predict(args.week, args.season, run=args.run)
