"""Player profiles from the selected forecast and its matching saved evidence."""

import streamlit as st
import polars as pl
from datetime import date
from fantasy_football.config import PROJECT_ROOT

from fantasy_football.web import player_data, player_cards, risk_panel
from fantasy_football.web.presentation import display_table, go, label


def render(entry, predictions, players):
    st.header("Player Profiles")
    choices = {r["player_id"]: r for r in players}
    # Preserve roster players that no longer appear in the current roster feed.
    from fantasy_football.web.teams import list_teams
    for team in list_teams()[0]:
        for row in team["roster"]:
            choices.setdefault(row["player_id"], row)
    if not choices:
        st.info("No player identities are available.")
        return
    if st.session_state.get("selected_player") not in choices:
        st.session_state["selected_player"] = next(iter(choices))
    identity = st.selectbox("Player", list(choices), format_func=lambda k: label(choices[k]), key="selected_player")
    person = choices[identity]
    matches = [r for r in predictions.to_dicts() if r["player_id"] == identity]
    if not matches:
        player_cards.render(person, player_cards.headshots())
        st.info("No LSTM projection for this player in the selected week/snapshot. This does not imply zero points or confirm an injury.")
        path = PROJECT_ROOT / "data/processed/player_games.parquet"
        if path.exists():
            history = pl.read_parquet(path).filter((pl.col("player_id") == identity) &
                (pl.col("season") == entry["season"]) & (pl.col("game_date") < date.fromisoformat(entry["feature_cutoff"])))
            if history.height:
                st.subheader("Earlier reported games")
                display_table(history.sort("week").select("week", "team", "opponent_team", "calculated_ppr_points", "targets", "carries", "passing_yards", "rushing_yards", "receiving_yards"))
                st.caption("Current saved historical statistics; no projection, outlook, or assistant evidence is implied for this week.")
        return
    prediction = matches[0]
    if entry.get("full_week"):
        entry = entry["source_entries"][prediction["source_run"]]
    row, history, availability = player_data.profile(entry, prediction)
    player_cards.render(prediction, player_cards.headshots(), recent=row.get("ppr_recent_avg"))
    st.caption(f"Game: {prediction['game_date']} · Forecast: {entry['saved_at']}")
    left, right = st.columns(2)
    if left.button("Ask Assistant about this player", width="stretch"):
        st.session_state["assistant_player"] = identity
        go("Fantasy Assistant")
    if right.button("Compare this player", width="stretch"):
        st.session_state["compare_a"] = identity
        go("Player Comparison")
    st.subheader("Weekly outlook")
    saved = player_data.outlooks(entry).get((identity, prediction["game_id"]))
    if saved:
        st.write(saved["text"])
        st.caption("Outlook saved: " + saved["saved_at"])
    else:
        st.info("No accepted outlook is saved for this exact forecast. Generate outlooks from the terminal before kickoff.")
    st.subheader("Availability")
    if availability:
        st.warning(availability)
    else:
        st.write("No designation in the fresh, matched saved snapshot; this is not a guarantee of participation.")
    st.caption(f"Report date: {row.get('injury_report_date') or 'unknown'} · Retrieved: {row.get('availability_checked_at') or 'unknown'}")
    risk_panel.render(entry, prediction)
    st.subheader("Usage and matchup context")
    labels = {"targets_recent_avg": "Recent targets/game", "carries_recent_avg": "Recent carries/game",
              "snap_share_recent_avg": "Recent snap share", "opponent_ppr_allowed_recent_avg": "Opponent recent positional PPR allowed",
              "targets_trend": "Target trend", "carries_trend": "Carry trend", "snap_share_trend": "Snap-share trend"}
    display_table([{"Measure": label_, "Value": row[key]} for key, label_ in labels.items() if key in row])
    st.caption("Opponent totals describe the full position group. Trends compare the most recent appearance with the preceding two; these are not causal explanations.")
    if not history.is_empty():
        st.subheader("Earlier games in the saved sequence")
        wanted = [key for key in ("week", "opponent_team", "calculated_ppr_points", "targets", "receptions", "carries", "attempts", "passing_yards", "rushing_yards", "receiving_yards") if key in history.columns]
        display_table(history.select(wanted))
        st.line_chart(history.select("week", "calculated_ppr_points"), x="week", y="calculated_ppr_points")
        st.caption("Current saved statistics for the sequence's earlier game IDs; later stat corrections may differ from the original model inputs.")
