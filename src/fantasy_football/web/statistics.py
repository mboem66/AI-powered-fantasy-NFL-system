"""League tables from completed games, with explicit denominators and tied ranks."""

from datetime import datetime, timezone

import polars as pl

from fantasy_football.config import PROJECT_ROOT
from fantasy_football.modeling.weekly_report import kickoff

LEADERS = {"PPR points": "fantasy_points_ppr", "Passing yards": "passing_yards",
           "Passing TDs": "passing_tds", "Rushing yards": "rushing_yards", "Rushing TDs": "rushing_tds",
           "Receiving yards": "receiving_yards", "Receiving TDs": "receiving_tds",
           "Receptions": "receptions", "Targets": "targets"}


def completed_games(season, week, cumulative=True, root=PROJECT_ROOT, now=None):
    now = now or datetime.now(timezone.utc)
    schedule = pl.read_parquet(root / f"data/raw/schedules/{season}.parquet").filter(
        (pl.col("game_type") == "REG") & ((pl.col("week") <= week) if cumulative else (pl.col("week") == week)))
    ids = [r["game_id"] for r in schedule.to_dicts() if r["home_score"] is not None and
           r["away_score"] is not None and kickoff(r) is not None and kickoff(r) <= now]
    return schedule.filter(pl.col("game_id").is_in(ids))


def leaders(season, week, metric, position="All", cumulative=True, root=PROJECT_ROOT):
    games = completed_games(season, week, cumulative, root)
    frame = pl.read_parquet(root / f"data/raw/player_stats/{season}.parquet").filter(
        pl.col("game_id").is_in(games["game_id"].to_list()) & pl.col("position").is_in(["QB", "RB", "WR", "TE"]))
    if frame.unique(["player_id", "game_id"]).height != frame.height:
        raise ValueError("Duplicate player-game statistics")
    if position != "All":
        frame = frame.filter(pl.col("position") == position)
    field = LEADERS[metric]
    table = frame.sort("week").group_by("player_id").agg(
        pl.col("player_display_name").last().alias("Player"), pl.col("position").last().alias("Position"),
        pl.col("team").unique().sort().str.join(" / ").alias("Teams"), pl.len().alias("Games with stats"),
        pl.col(field).count().alias("Reported games"), pl.col(field).sum().alias(metric))
    # Do not turn missing observations into a zero total or an apparently complete rank.
    table = table.filter(pl.col("Reported games") == pl.col("Games with stats"))
    table = table.with_columns(pl.col(metric).rank("min", descending=True).alias("Rank"))
    return table.sort(metric, "Player", descending=[True, False]), games


def team_rankings(season, week, defense=False, cumulative=True, root=PROJECT_ROOT):
    schedule = pl.read_parquet(root / f"data/raw/schedules/{season}.parquet")
    all_teams = sorted(set(schedule["home_team"]) | set(schedule["away_team"]))
    games = completed_games(season, week, cumulative, root)
    stats = pl.read_parquet(root / f"data/raw/team_stats/{season}.parquet")
    if stats.unique(["game_id", "team"]).height != stats.height:
        raise ValueError("Duplicate team-game statistics")
    lookup = {(r["game_id"], r["team"]): r for r in stats.to_dicts()}
    rows = []
    for game in games.to_dicts():
        for side, opponent in (("home", "away"), ("away", "home")):
            team = game[f"{side}_team"]
            measured = game[f"{opponent}_team"] if defense else team
            box = lookup.get((game["game_id"], measured), {})
            passing, sacks, rushing = [box.get(k) for k in ("passing_yards", "sack_yards_lost", "rushing_yards")]
            net = passing - sacks if passing is not None and sacks is not None else None
            rows.append({"Team": team, "points": float(game[f"{opponent if defense else side}_score"]),
                         "passing": net, "rushing": rushing,
                         "yards": net + rushing if net is not None and rushing is not None else None})
    summaries = []
    for team in all_teams:
        selected = [r for r in rows if r["Team"] == team]
        value = {"Team": team, "Games played": len(selected)}
        for source, label in (("points", "Points/game"), ("yards", "Net yards/game"),
                              ("passing", "Net passing/game"), ("rushing", "Rushing/game")):
            values = [r[source] for r in selected if r[source] is not None]
            # A missing box score withholds yard rankings until all completed games are available.
            value[label] = sum(values) / len(values) if values and len(values) == len(selected) else None
        value["Games with yard stats"] = sum(r["yards"] is not None for r in selected)
        summaries.append(value)
    table = pl.DataFrame(summaries, infer_schema_length=None)
    for metric in ("Points/game", "Net yards/game", "Net passing/game", "Rushing/game"):
        table = table.with_columns(pl.col(metric).cast(pl.Float64).rank("min", descending=not defense).alias(metric + " rank"))
    return table, games
