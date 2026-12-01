"""NFL statistics and archived prediction results, with explicit coverage labels."""

import json
import polars as pl
import streamlit as st

from fantasy_football.config import PROJECT_ROOT
from fantasy_football.modeling import weekly_report
from fantasy_football.web import statistics
from fantasy_football.web.presentation import display_table


def stats_page(entry):
    st.header("NFL Stats")
    st.caption("Saved nflverse statistics · Regular season · Independent of prediction eligibility")
    seasons = sorted([int(p.stem) for p in (PROJECT_ROOT / "data/raw/team_stats").glob("*.parquet") if p.stem.isdigit()], reverse=True)
    if not seasons:
        st.info("No team statistics have been downloaded.")
        return
    season = st.selectbox("Stats season", seasons, index=seasons.index(entry["season"]) if entry["season"] in seasons else 0)
    week = st.selectbox("Through week / selected week", list(range(1, 19)), index=entry["week"] - 1)
    cumulative = st.radio("Period", ["Season to date", "Individual week"], horizontal=True) == "Season to date"
    view = st.radio("Statistics", ["Player leaders", "Team offense", "Team defense"], horizontal=True)
    if view == "Player leaders":
        metric = st.selectbox("Leader category", list(statistics.LEADERS))
        position = st.selectbox("Leader position", ["All", "QB", "RB", "WR", "TE"])
        table, games = statistics.leaders(season, week, metric, position, cumulative)
        display_table(table.drop("player_id", "Reported games"))
        st.caption("QB/RB/WR/TE leaders from reported completed-game statistics. Ties share the lowest rank; traded players' totals are combined by player ID.")
    else:
        defense = view == "Team defense"
        table, games = statistics.team_rankings(season, week, defense, cumulative)
        metric = st.selectbox("Rank teams by", ["Points/game", "Net yards/game", "Net passing/game", "Rushing/game"])
        columns = ["Team", "Games played", "Games with yard stats", metric + " rank", "Points/game", "Net yards/game", "Net passing/game", "Rushing/game"]
        display_table(table.sort(metric, "Team", descending=[not defense, False], nulls_last=True).select(columns))
        st.caption(("Lower allowed is better. " if defense else "Higher production is better. ") +
            "Net passing = passing yards minus sack yards lost; total net yards adds rushing. Points include all team scoring. "
            "Yard rankings are withheld when a completed-game box score is missing; teams with no games remain unranked.")
    st.caption(f"{games.height} completed schedule games in this period · Latest game date: {games['gameday'].max() if games.height else 'none'}")
    st.info("These are saved results, not a live scoreboard. Incomplete weeks and later stat corrections can change rankings.")


def reports_page(entry):
    st.header("Prediction Results")
    st.caption("Latest saved pre-kickoff prediction per player/game · Missing outcomes remain missing")
    season = st.number_input("Results season", min_value=2021, max_value=2100, value=entry["season"], step=1)
    week = st.selectbox("Results week", list(range(1, 19)), index=entry["week"] - 1)
    experimental = st.checkbox("Show the experimental model comparison")
    version = None
    if experimental:
        versions = sorted({json.loads(p.read_text())["experiment_version"] for p in
            (PROJECT_ROOT / "artifacts/model_experiments/weekly").glob("[0-9]*/summary.json")})
        if not versions:
            st.info("No saved experimental weekly runs are available.")
            return
        version = st.selectbox("Experiment version", versions)
    if st.button("Refresh report from saved forecasts and actuals", type="primary"):
        with st.spinner("Matching archived pregame forecasts with saved results…"):
            weekly_report.build(season=season, week=week, experiments=experimental, version=version)
        st.success("Saved results report updated.")
    base = PROJECT_ROOT / ("artifacts/model_experiments/reports" if experimental else "artifacts/weekly_reports")
    reports = []
    for path in sorted((base / f"{season}_week_{week:02d}").glob("[0-9]*/summary.json"), reverse=True):
        if not all((path.parent / name).exists() for name in ("players.csv", "metrics.csv")):
            continue
        summary = json.loads(path.read_text())
        if experimental and summary.get("experiment_version_filter") != version:
            continue
        reports.append((path, summary))
    if not reports:
        st.info("No saved report for this selection. Refresh it above using the current local data.")
        return
    path, summary = reports[0]
    st.caption("Report generated: " + summary["created_at_utc"])
    scope = st.radio("Evaluation population", ["All available results", "Same player-games across models"], horizontal=True)
    scope_key = "all_available" if scope.startswith("All") else "same_player_games"
    metrics = pl.read_csv(path.parent / "metrics.csv", infer_schema_length=None).filter(pl.col("scope") == scope_key)
    overall = metrics.filter(pl.col("position") == "overall")
    display_table(overall)
    st.caption("MAE and RMSE are PPR errors; lower is better. Use the same-player population for model comparisons.")
    if not overall.is_empty():
        st.bar_chart(overall.select("model", "mae"), x="model", y="mae")
    with st.expander("Metrics by position"):
        display_table(metrics.filter(pl.col("position") != "overall"))
    players = pl.read_csv(path.parent / "players.csv", infer_schema_length=None)
    models = [c.removesuffix("_projected_ppr") for c in players.columns if c.endswith("_projected_ppr")]
    model = st.selectbox("Player results model", models, index=models.index("lstm") if "lstm" in models else 0)
    frame = players.filter(pl.col(f"{model}_projected_ppr").is_not_null())
    if model == "lstm":
        frame = frame.filter(pl.col("lstm_method") == "lstm")
    name = st.text_input("Find a player's results")
    if name:
        frame = frame.filter(pl.col("player_display_name").str.to_lowercase().str.contains(name.lower(), literal=True))
    order = st.selectbox("Result ordering", ["Player name", "Biggest misses", "Closest predictions"])
    frame = frame.sort("player_display_name" if order == "Player name" else f"{model}_absolute_error",
                       descending=order == "Biggest misses", nulls_last=True)
    columns = ["player_display_name", "position", "game_date", f"{model}_projected_ppr", "actual_ppr",
               f"{model}_absolute_error", "result_status", f"{model}_run"]
    display_table(frame.select(columns))
    st.download_button("Download player results CSV", frame.write_csv(), file_name=f"{season}_week_{week}_{model}_results.csv", mime="text/csv")
    st.caption(summary["note"])
    st.caption("Results aggregate archived pregame snapshots for the selected week; they do not use only the dashboard's selected snapshot. Retrospective backtests are excluded.")
