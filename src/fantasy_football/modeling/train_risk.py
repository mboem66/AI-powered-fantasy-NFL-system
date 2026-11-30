"""Fit on 2024 LSTM errors and evaluate scoring probabilities retrospectively on 2025."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from fantasy_football.config import PROJECT_ROOT
from fantasy_football.data.storage import pending_run, publish_run
from fantasy_football.modeling import risk
from fantasy_football.recommendations import uncertainty
from fantasy_football.recommendations.generate_outlooks import save


def check_frame(frame, season):
    if frame.is_empty() or set(frame["season"]) != {season}:
        raise ValueError(f"Expected nonempty {season} predictions")
    if frame.unique(["player_id", "season", "week"]).height != frame.height:
        raise ValueError("Duplicate historical player-weeks")
    if not set(frame["position"]) <= {"QB", "RB", "WR", "TE"}:
        raise ValueError("Unexpected position in risk history")
    if uncertainty.usable(frame).height != frame.height:
        raise ValueError("Missing or nonfinite historical predictions/outcomes")


def fit(development, options):
    check_frame(development, 2024)
    baseline = {}
    for position in ("QB", "RB", "WR", "TE"):
        labels = [risk.events([r["target_ppr_points"]], r["lstm_prediction"], options)
                  for r in development.filter(pl.col("position") == position).to_dicts()]
        if not labels:
            raise ValueError(f"Missing development position: {position}")
        baseline[position] = {key: float(np.mean([row[key][0] for row in labels])) for key in labels[0]}
    return {"settings": options, "calibration": uncertainty.fit(development),
            "baseline": baseline, "calibration_season": 2024, "note": risk.NOTE}


def evaluate(model, testing):
    check_frame(testing, 2025)
    rows = []
    for row in testing.to_dicts():
        forecast = risk.estimate(model, row["position"], row["lstm_prediction"])
        labels = risk.events([row["target_ppr_points"]], row["lstm_prediction"], model["settings"])
        for event, probability in forecast["probabilities"].items():
            rows.append({"player_id": row["player_id"], "season": row["season"], "week": row["week"],
                         "position": row["position"], "event": event, "probability": probability,
                         "actual": int(labels[event][0]), "baseline": model["baseline"][row["position"]][event]})
    predictions = pl.DataFrame(rows)
    metrics, bins = [], []
    for position in ("overall", "QB", "RB", "WR", "TE"):
        selected = predictions if position == "overall" else predictions.filter(pl.col("position") == position)
        for event in predictions["event"].unique().sort():
            group = selected.filter(pl.col("event") == event)
            if group.is_empty():
                continue
            truth = group["actual"].to_numpy()
            for method in ("probability", "baseline"):
                probabilities = group[method].to_numpy()
                metrics.append({"position": position, "event": event, "method": method, "records": len(truth),
                                "brier": float(np.mean((probabilities - truth) ** 2))})
                # Include probabilities of exactly one in the final bin.
                buckets = np.minimum((probabilities * 5).astype(int), 4)
                for bucket in range(5):
                    mask = buckets == bucket
                    if mask.any():
                        bins.append({"position": position, "event": event, "method": method,
                                     "lower": bucket / 5, "upper": (bucket + 1) / 5,
                                     "records": int(mask.sum()), "mean_probability": float(probabilities[mask].mean()),
                                     "observed_frequency": float(truth[mask].mean())})
    return predictions, pl.DataFrame(metrics), pl.DataFrame(bins)


def build(root=PROJECT_ROOT, run=None):
    if run and Path(run).name != run:
        raise ValueError("--run expects a saved Task 3 training folder name")
    base = root / "artifacts/task3/runs"
    folders = [base / run] if run else sorted(base.glob("[0-9]*"), reverse=True)
    names = [f"{label}_predictions.parquet" for label in ("validation_2024", "retrospective_2025")]
    source = next((p for p in folders if all((p / name).is_file() for name in names)), None)
    if source is None:
        raise ValueError("No saved LSTM validation/retrospective predictions found")
    development, testing = [pl.read_parquet(source / name) for name in names]
    original_counts = {"2024": development.height, "2025": testing.height}
    # Historical files also contain players with no usable LSTM sequence. Never
    # substitute the Linear fallback into the LSTM error distribution.
    development, testing = [uncertainty.usable(frame) for frame in (development, testing)]
    model = fit(development, risk.settings(root))
    model.update(source_run=source.name, created_at_utc=datetime.now(timezone.utc).isoformat(),
                 source_hashes={str((source / name).relative_to(root)): risk.sha256(source / name) for name in names})
    predictions, metrics, bins = evaluate(model, testing)
    parent = root / "artifacts/task6/models"
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with pending_run(parent) as temporary:
        folder = temporary / "result"
        folder.mkdir()
        save(folder / "model.json", model)
        predictions.write_parquet(folder / "retrospective_probabilities.parquet")
        metrics.write_csv(folder / "metrics.csv")
        bins.write_csv(folder / "calibration.csv")
        save(folder / "evaluation.json", {"development_records": development.height,
             "evaluation_records": testing.height, "note": risk.NOTE, "metrics": metrics.to_dicts(),
             "excluded_missing_prediction_or_outcome": {"2024": original_counts["2024"] - development.height,
                                                        "2025": original_counts["2025"] - testing.height},
             "brier_definition": "Mean squared error per binary event; lower is better. Baseline uses 2024 position frequencies."})
        publish_run(folder, output)
    with pl.Config(tbl_formatting="ASCII_MARKDOWN", tbl_rows=20):
        print(metrics.filter(pl.col("position") == "overall"))
    print(f"Saved risk model and retrospective evaluation: {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run")
    build(run=parser.parse_args().run)
