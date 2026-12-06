"""Freeze 2025 interval calibration, then audit later saved pregame forecasts."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import polars as pl

from fantasy_football.config import PROJECT_ROOT
from fantasy_football.data.storage import pending_run, publish_run
from fantasy_football.modeling import intervals
from fantasy_football.modeling.risk import sha256
from fantasy_football.modeling.weekly_report import kickoff, select_forecasts, timestamp
from fantasy_football.recommendations import uncertainty


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def calibrate(root, source, now):
    file = source / "retrospective_2025_predictions.parquet"
    summary = source / "summary.json"
    info = json.loads(summary.read_text())
    # The saved 2025 forecast model must not have been trained on 2025 targets.
    if any(int(year) >= 2025 for year in info["refit_counts"]):
        raise ValueError("2025 calibration predictions were not out of sample")
    model = intervals.fit(pl.read_parquet(file))
    model.update(source_run=source.name, created_at_utc=now.isoformat(),
                 source_hashes={str(p.relative_to(root)): sha256(p) for p in (file, summary)},
                 development_note="Projection bands were introduced after inspecting retrospective 2026 subgroup coverage. Only 2025 residuals set their widths; 2026 is not an untouched test.",
                 source_reference="https://www.stat.berkeley.edu/~ryantibs/papers/conformal-jasa.pdf")
    parent = root / "artifacts/task6/intervals"
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / now.strftime("%Y%m%dT%H%M%S%fZ")
    with pending_run(parent) as temp:
        folder = temp / "result"
        folder.mkdir()
        write_json(folder / "model.json", model)
        publish_run(folder, output)
    return output / "model.json", model


def saved_before_game(annotation, model_path, model, forecast, start):
    """Prospective credit requires the actual interval to have been archived pregame."""
    if not annotation or annotation.get("calibration_sha256") != sha256(model_path):
        return False
    frozen = timestamp(model["created_at_utc"])
    made = timestamp(annotation["interval_created_at_utc"])
    predicted = timestamp(forecast["predicted_at_utc"])
    bounds = intervals.estimate(model, forecast["position"], forecast["predicted_ppr_points"])
    return (frozen <= predicted <= made < start and
            annotation["predicted_ppr_points"] == forecast["predicted_ppr_points"] and
            annotation["lower"] == bounds["lower"] and annotation["upper"] == bounds["upper"])


def evaluate(root, model_path, model, now):
    actual_path = root / "data/processed/player_games.parquet"
    actual_frame = pl.read_parquet(actual_path).filter(pl.col("season") > model["calibration_season"])
    if actual_frame.unique(["player_id", "game_id"]).height != actual_frame.height:
        raise ValueError("Duplicate evaluation player-games")
    actuals = {(r["player_id"], r["game_id"]): r for r in actual_frame.to_dicts()}
    # Existing 2024-based empirical intervals are a fixed comparator, not retuned here.
    baseline_path = root / "artifacts/task3/runs" / model["source_run"] / "validation_2024_predictions.parquet"
    baseline = uncertainty.fit(pl.read_parquet(baseline_path))
    sources = {str(p.relative_to(root)): sha256(p) for p in (actual_path, baseline_path, model_path)}
    audit, rows, saved = Counter(), [], {}
    for schedule_path in sorted((root / "data/raw/schedules").glob("*.parquet")):
        if int(schedule_path.stem) <= model["calibration_season"]:
            continue
        sources[str(schedule_path.relative_to(root))] = sha256(schedule_path)
        schedule = pl.read_parquet(schedule_path).filter(pl.col("game_type") == "REG")
        for week in schedule["week"].unique().sort():
            games = {r["game_id"]: r for r in schedule.filter(pl.col("week") == week).to_dicts()}
            selected, _ = select_forecasts(root, int(schedule_path.stem), week, games, now)
            for (player, game_id, method), forecast in selected.items():
                if method != "lstm":
                    continue
                folder = root / "artifacts/task3/weekly" / forecast["source_run"]
                info = json.loads((folder / "summary.json").read_text())
                if Path(info["selection_run"]).name != model["source_run"] or forecast.get("prediction_method") != "lstm":
                    audit["different_model_or_fallback"] += 1
                    continue
                game, actual = games[game_id], actuals.get((player, game_id))
                if timestamp(info.get("created_at_utc", forecast["predicted_at_utc"])) >= kickoff(game):
                    audit["run_created_after_kickoff"] += 1
                    continue
                if game["home_score"] is None or game["away_score"] is None or kickoff(game) > now:
                    audit["game_not_final"] += 1
                    continue
                if actual is None or actual["calculated_ppr_points"] is None or not math.isfinite(actual["calculated_ppr_points"]):
                    audit["missing_actual"] += 1
                    continue
                if folder not in saved:
                    for name in ("predictions.parquet", "summary.json", "prediction_intervals.parquet"):
                        path = folder / name
                        if path.exists():
                            sources[str(path.relative_to(root))] = sha256(path)
                    path = folder / "prediction_intervals.parquet"
                    annotations = pl.read_parquet(path).to_dicts() if path.exists() else []
                    saved[folder] = {(r["player_id"], r["game_id"]): r for r in annotations}
                value = forecast["predicted_ppr_points"]
                bounds = intervals.estimate(model, forecast["position"], value)
                old = uncertainty.interval(baseline, forecast["position"], value)
                prospective = saved_before_game(saved[folder].get((player, game_id)), model_path, model, forecast, kickoff(game))
                rows.append({"player_id": player, "game_id": game_id, "season": forecast["season"],
                             "week": week, "position": forecast["position"], "prediction": value,
                             "actual": actual["calculated_ppr_points"], "lower": bounds["lower"], "upper": bounds["upper"],
                             "baseline_lower": old["lower"], "baseline_upper": old["upper"],
                             "prospective": prospective, "forecast_run": folder.name})
    metrics = []
    for scope in ("retrospective", "prospective"):
        pool = [r for r in rows if r["prospective"] == (scope == "prospective")]
        for method in ("calibrated", "existing_empirical"):
            data = pool if method == "calibrated" else [r | {"lower": r["baseline_lower"], "upper": r["baseline_upper"]} for r in pool]
            metrics.extend(m | {"scope": scope, "method": method} for m in intervals.summarize(data))
    weekly = []
    for season, week in sorted({(r["season"], r["week"]) for r in rows}):
        for scope in ("retrospective", "prospective"):
            group = [r for r in rows if (r["season"], r["week"]) == (season, week) and r["prospective"] == (scope == "prospective")]
            if group:
                weekly.append(intervals.summarize(group)[0] | {"season": season, "week": week, "scope": scope})
    report = {"created_at_utc": now.isoformat(), "calibration_sha256": sha256(model_path),
              "calibration": str(model_path), "nominal_coverage": model["coverage"], "records": len(rows),
              "prospective_records": sum(r["prospective"] for r in rows), "exclusions": dict(audit),
              "metrics": metrics, "weekly": weekly, "source_hashes": sources, "note": intervals.NOTE,
              "population": "Saved pregame genuine LSTM forecasts with finite reported outcomes; zero scores retained. Missing results are not zero.",
              "ci_method": "95% descriptive game-cluster bootstrap, 1000 resamples, seed 42; omitted below 10 games. Does not address repeated players across games or season shift.",
              "development_note": "Position-only v1 and position/projection v2 were inspected on 2026. Results are retrospective development evidence; prospective evaluation requires new pregame interval archives."}
    parent = root / "artifacts/task6/interval_evaluations"
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / now.strftime("%Y%m%dT%H%M%S%fZ")
    with pending_run(parent) as temp:
        folder = temp / "result"
        folder.mkdir()
        write_json(folder / "evaluation.json", report)
        if rows:
            pl.DataFrame(rows).write_parquet(folder / "evaluated_predictions.parquet")
            pl.DataFrame(metrics).write_csv(folder / "metrics.csv")
            pl.DataFrame(weekly).write_csv(folder / "weekly.csv")
        publish_run(folder, output)
    return output, report


def build(root=PROJECT_ROOT, run=None, recalibrate=False):
    now = datetime.now(timezone.utc)
    if run and Path(run).name != run:
        raise ValueError("--run expects a Task 3 training folder name")
    base = root / "artifacts/task3/runs"
    source = base / run if run else next(iter(sorted((p.parent for p in base.glob("[0-9]*/retrospective_2025_predictions.parquet")), reverse=True)), None)
    if source is None:
        raise ValueError("No saved 2025 LSTM predictions")
    path, model = (None, None) if recalibrate else intervals.load(root, source.name)
    if model is None or recalibrate:
        path, model = calibrate(root, source, now)
    output, report = evaluate(root, path, model, now)
    print("Frozen calibration:", path)
    for row in report["metrics"]:
        if row["method"] == "calibrated" and row["group"] in ("overall", *intervals.POSITIONS):
            print(f"{row['scope']} {row['group']}: n={row['records']}, coverage={row['coverage']:.1%}, mean width={row['mean_width']:.2f} PPR")
    print("Prospective player-games:", report["prospective_records"])
    print("Evaluation:", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Task 3 training run; defaults to latest with saved 2025 predictions")
    parser.add_argument("--recalibrate", action="store_true", help="Explicitly start a NEW frozen calibration; normally reuse the existing one")
    args = parser.parse_args()
    build(run=args.run, recalibrate=args.recalibrate)
