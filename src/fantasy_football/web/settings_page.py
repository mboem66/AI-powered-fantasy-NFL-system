"""Explain saved data and display controls away from the main dashboard."""

import streamlit as st


def render(entry, predictions, skipped=0):
    st.header("Settings & data guide")
    st.subheader("Display and navigation")
    st.write("Use Appearance in the sidebar to switch between dark slate and light mode. Season and Week control the scoreboard, leader strip, and saved forecasts. Hover over a scrolling strip or use its Pause control to stop movement.")
    st.subheader("Forecast snapshots")
    st.write("Full week combines the latest saved pre-kickoff LSTM prediction for each player-game. Each player's outlook, risk estimates, and supporting facts use that player's original forecast. Single snapshot shows just one saved run.")
    st.write("Saved projections can include games that have since started. Missing predictions are not zero-point predictions. NFL Stats and Prediction Results cover the selected week independently of forecast snapshots.")
    st.caption(f"Selected: {entry['season']} Week {entry['week']} · {predictions.height} player-game forecasts")
    if entry.get("full_week"):
        st.caption(f"Source snapshots: {predictions['source_run'].n_unique()} · Excluded rows: {skipped} (missing/invalid timing, future timestamps, or post-kickoff publication)")
    else:
        st.code(entry["run"])
        st.caption(f"Saved: {entry['saved_at']} · Features before: {entry['feature_cutoff']}")
    st.subheader("Scores and player leaders")
    st.write("Scores come from downloaded schedules, not a live feed. A game that has started but has no saved score is labeled Awaiting result. Leader strips rank QB, RB, WR, and TE by actual reported PPR totals: the selected week, and the season through that week. Incomplete weeks and missing results can change the rankings after refresh.")
    st.subheader("Availability, risk, and news")
    st.write("Injury reports are dated evidence, not live confirmation. Boom/bust percentages are experimental scoring estimates, not a probability of playing. The bottom news feed shows recent saved headlines independently of the selected week.")
    st.subheader("Local storage and updates")
    st.write("Teams are saved locally on this computer. Data refreshes, model predictions, and outlook generation still run from your terminal. Reload saved files reads those updates; it does not download data or train a model.")
