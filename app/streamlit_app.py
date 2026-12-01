"""Local full-PPR dashboard. Pages reuse saved Python pipelines and artifacts."""

import polars as pl
import requests
import streamlit as st

from fantasy_football.web import dashboard, team_page, profile_page, ai_pages, league_pages
from fantasy_football.web.player_data import player_catalog
from fantasy_football.web.presentation import style, ticker
from fantasy_football.web.saved_data import forecast_catalog, load_forecast, load_full_week

PAGES = ["Overview", "My Teams", "Player Profiles", "Player Comparison", "Fantasy Assistant", "NFL Stats", "Prediction Results"]


def main():
    st.set_page_config(page_title="AI Fantasy Football Assistant Capstone", page_icon="🏈", layout="wide")
    if "navigate_to" in st.session_state:
        st.session_state["page"] = st.session_state.pop("navigate_to")
    style()
    st.html('<div class="ff-hero"><div class="ff-kicker">AI FANTASY FOOTBALL ASSISTANT CAPSTONE · FULL PPR</div><h1>Your next lineup starts here.</h1></div>')
    with st.sidebar:
        st.html('<div class="ff-brand"><span>AI FANTASY FOOTBALL</span><strong>Assistant Capstone</strong><small>WEEKLY INSIGHTS · FULL PPR</small></div>')
        with st.container(key="main_navigation"):
            st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
        st.selectbox("Appearance", ["Dark", "Light"], key="appearance")
    catalog, warnings = forecast_catalog()
    for warning in warnings:
        st.warning(warning)
    if not catalog:
        st.info("No completed LSTM forecasts are available. Generate a weekly forecast, then reload this page.")
        ticker()
        return
    st.sidebar.divider()
    season = st.sidebar.selectbox("Season", sorted({r["season"] for r in catalog}, reverse=True))
    seasonal = [r for r in catalog if r["season"] == season]
    weeks = sorted({r["week"] for r in seasonal}, reverse=True)
    default = min(r["week"] for r in seasonal if r["run"] == seasonal[0]["run"])
    week = st.sidebar.selectbox("Week", weeks, index=weeks.index(default))
    runs = [r for r in seasonal if r["week"] == week]
    page = st.session_state["page"]
    full_week = False
    full_week = st.sidebar.radio("Projection view", ["Full week", "Single snapshot"], key="projection_view") == "Full week"
    preferred = st.session_state.pop("navigate_run", None)
    snapshot_key = f"snapshot_{season}_{week}"
    if preferred in {r["run"] for r in runs}:
        st.session_state[snapshot_key] = preferred
    if full_week:
        entry = runs[0] | {"full_week": True, "source_entries": {r["run"]: r for r in runs}}
    else:
        selected = st.sidebar.selectbox("Forecast snapshot", [r["run"] for r in runs],
            format_func=lambda k: next(r["saved_at"] for r in runs if r["run"] == k), key=snapshot_key)
        entry = next(r for r in runs if r["run"] == selected)
    st.sidebar.button("Reload saved files")
    st.sidebar.caption("LSTM only · Updates remain in your terminal")
    st.caption(f"{season} · Week {week} · Full week: latest saved pregame LSTM forecast per player-game" if full_week else
               f"{season} · Week {week} · Forecast saved {entry['saved_at']} · Features before {entry['feature_cutoff']}")
    with st.expander("About this snapshot"):
        st.write("Saved projections can include games that have since started. Availability reports are dated evidence, not live confirmation. Missing projections are not zero-point predictions.")
        if full_week:
            st.write("Earlier games remain visible. Each player's facts come from their original forecast. Saved statuses are not live availability. Missing pregame forecasts remain missing. NFL Stats and Prediction Results already cover the selected week independently of forecast snapshots.")
        else:
            st.code(entry["run"])
    try:
        if full_week:
            predictions, skipped = load_full_week(runs)
            st.caption(f"Combined {predictions.height} player-games from {predictions['source_run'].n_unique()} snapshots. Excluded {skipped} rows with missing/invalid timing, future timestamps, or post-kickoff publication.")
        else:
            predictions = load_forecast(entry)
        if page == "Overview":
            dashboard.render(entry, predictions)
        elif page in {"My Teams", "Player Profiles"}:
            players = player_catalog(entry, predictions)
            (team_page.render if page == "My Teams" else profile_page.render)(entry, predictions, players)
        elif page == "Player Comparison":
            ai_pages.comparisons(entry, predictions)
        elif page == "Fantasy Assistant":
            ai_pages.assistant(entry, predictions)
        elif page == "NFL Stats":
            league_pages.stats_page(entry)
        else:
            league_pages.reports_page(entry)
    except (OSError, ValueError, KeyError, pl.exceptions.PolarsError, requests.RequestException) as exc:
        st.error(f"This view needs attention: {exc}")
        st.caption("Your saved forecasts and teams have not been replaced. Check the source data or select another snapshot.")
    ticker()


if __name__ == "__main__":
    main()
