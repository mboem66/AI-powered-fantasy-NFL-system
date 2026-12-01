"""Read lineup scores and recent games without treating absent results as zero."""

from datetime import datetime, timezone
from math import isfinite

import polars as pl

from fantasy_football.config import PROJECT_ROOT
from fantasy_football.modeling.weekly_report import kickoff


def saved_games(season, root=PROJECT_ROOT, now=None):
    now = now or datetime.now(timezone.utc)
    schedule = pl.read_parquet(root / f"data/raw/schedules/{season}.parquet").filter(
        (pl.col("season") == season) & (pl.col("game_type") == "REG"))
    finished = set()
    for game in schedule.to_dicts():
        start = kickoff(game)
        if start and start <= now and game.get("home_score") is not None and game.get("away_score") is not None:
            finished.add(game["game_id"])
    path = root / "data/processed/player_games.parquet"
    results = pl.read_parquet(path).filter(pl.col("season") == season) if path.exists() else pl.DataFrame()
    if results.height and results.unique(["player_id", "game_id"]).height != results.height:
        raise ValueError("Duplicate player-game actual results")
    return schedule, results, finished


def lineup_records(entry, roster, predictions, players, root=PROJECT_ROOT, now=None):
    schedule, results, finished = saved_games(entry["season"], root, now)
    games = {r["game_id"]: r for r in schedule.filter(pl.col("week") == entry["week"]).to_dicts()}
    known_teams = set(schedule["home_team"].to_list() + schedule["away_team"].to_list())
    forecasts = {r["player_id"]: r for r in predictions.to_dicts()}
    identities = {r["player_id"]: r for r in players}
    actuals = {(r["player_id"], r["game_id"]): r for r in results.to_dicts() if r["game_id"] in games}
    output = {}
    for identity, person in roster.items():
        forecast = forecasts.get(identity, {})
        row = person | identities.get(identity, {}) | forecast
        game_id = forecast.get("game_id")
        if not game_id:
            observed = [g for p, g in actuals if p == identity]
            candidates = observed or [g for g, game in games.items() if row.get("team") in (game["home_team"], game["away_team"])]
            game_id = candidates[0] if len(candidates) == 1 else None
        actual = actuals.get((identity, game_id), {})
        game = games.get(game_id, {})
        value = actual.get("calculated_ppr_points")
        value = value if game_id in finished and value is not None and isfinite(value) else None
        team = actual.get("team") or row.get("team")
        opponent = forecast.get("opponent_team") or actual.get("opponent_team")
        if not opponent and game and team in (game["home_team"], game["away_team"]):
            opponent = game["away_team"] if team == game["home_team"] else game["home_team"]
        bye = bool(games) and team in known_teams and not any(team in (g["home_team"], g["away_team"]) for g in games.values())
        output[identity] = row | {"team": team, "game_id": game_id, "opponent_team": opponent or ("BYE" if bye else "--"),
            "predicted_ppr_points": forecast.get("predicted_ppr_points"), "actual_ppr": value}
    return output


def recent_games(identity, season, week, root=PROJECT_ROOT, now=None):
    _, results, finished = saved_games(season, root, now)
    if not results.height:
        return results
    return results.filter((pl.col("player_id") == identity) & (pl.col("week") <= week) &
                          pl.col("game_id").is_in(list(finished))).sort("week", descending=True).head(5)
