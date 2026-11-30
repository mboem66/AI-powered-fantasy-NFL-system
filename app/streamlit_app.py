"""Local app foundation: browse one saved LSTM forecast at a time."""

import polars as pl
import streamlit as st

from fantasy_football.web.saved_data import forecast_catalog, load_forecast


def main():
    st.set_page_config(page_title="Fantasy Football", page_icon="🏈", layout="wide")
    st.title("Fantasy Football")
    st.caption("Weekly full-PPR projections • QB, RB, WR, TE")
    catalog, warnings = forecast_catalog()
    for warning in warnings:
        st.warning(warning)
    if not catalog:
        st.info("No completed LSTM forecasts are available yet. Generate a weekly forecast, then reload this page.")
        return

    st.sidebar.header("Saved forecasts")
    season = st.sidebar.selectbox("Season", sorted({r["season"] for r in catalog}, reverse=True))
    seasonal = [r for r in catalog if r["season"] == season]
    weeks = sorted({r["week"] for r in seasonal}, reverse=True)
    # A single run can include next week's teams; default to its earliest week.
    default_week = min(r["week"] for r in seasonal if r["run"] == seasonal[0]["run"])
    week = st.sidebar.selectbox("Week", weeks, index=weeks.index(default_week))
    runs = [r for r in catalog if (r["season"], r["week"]) == (season, week)]
    # Newest completed run is the default; older runs remain explicitly selectable.
    selected = st.sidebar.selectbox("Forecast snapshot", range(len(runs)),
                                    format_func=lambda i: runs[i]["saved_at"])
    entry = runs[selected]
    st.sidebar.button("Reload saved files")
    st.sidebar.caption("Viewing saved LSTM outputs. Data updates remain in the terminal.")
    try:
        frame = load_forecast(entry)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        st.error(f"Unable to load this forecast: {exc}")
        return

    st.subheader(f"{season} · Week {week}")
    st.caption(f"Forecast saved: {entry['saved_at']} · Features before: {entry['feature_cutoff']}")
    st.info("This is a saved forecast snapshot, including any games that have since started. Availability labels reflect the saved report, not live confirmation.")
    left, right = st.columns(2)
    left.metric("Saved player projections", frame.height)
    right.metric("Model", "LSTM")
    name = st.text_input("Find a player", placeholder="Enter a player name")
    position = st.selectbox("Position", ["All", "QB", "RB", "WR", "TE"])
    if name.strip():
        frame = frame.filter(pl.col("player_display_name").str.to_lowercase().str.contains(name.strip().lower(), literal=True))
    if position != "All":
        frame = frame.filter(pl.col("position") == position)

    columns = {"player_display_name": "Player", "position": "Position", "team": "Team",
               "opponent_team": "Opponent", "game_date": "Game date", "predicted_ppr_points": "Projected PPR",
               "availability_status": "Saved status", "injury_report_date": "Status report date"}
    present = {key: label for key, label in columns.items() if key in frame.columns}
    st.dataframe(frame.sort("predicted_ppr_points", descending=True).select(list(present)).rename(present),
                 hide_index=True, width="stretch",
                 column_config={"Projected PPR": st.column_config.NumberColumn(format="%.2f")})
    st.caption(f"Showing {frame.height} players · Full PPR · Snapshot {entry['run']}")


if __name__ == "__main__":
    main()
