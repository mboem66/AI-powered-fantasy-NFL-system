"""Overview and searchable weekly projections with links into player workflows."""

import polars as pl
import streamlit as st
from fantasy_football.web.presentation import display_table, go, label
from fantasy_football.web.teams import list_teams
from fantasy_football.web import player_cards


def render(entry, frame):
    st.subheader(f"Week {entry['week']} outlook")
    a, b, c = st.columns(3)
    a.metric("Player projections", frame.height)
    a.caption("Latest pregame forecast per player-game" if entry.get("full_week") else "Selected LSTM snapshot")
    b.metric("NFL teams represented", frame["team"].n_unique())
    b.caption("Saved forecast pool")
    saved, _ = list_teams()
    c.metric("My saved teams", len(saved))
    c.caption("Local demo rosters")
    if saved:
        chosen = st.selectbox("My team overview", [t["id"] for t in saved], format_func=lambda k: next(t["name"] for t in saved if t["id"] == k))
        team = next(t for t in saved if t["id"] == chosen)
        forecasts = {r["player_id"]: r["predicted_ppr_points"] for r in frame.to_dicts()}
        starters = [p for slot, p in team["assignments"].items() if not slot.startswith("BENCH")]
        known = [forecasts[p] for p in starters if p in forecasts]
        st.write(f"**{team['name']}** · Starter subtotal **{sum(known):.2f} PPR** · {len(known)}/{len(starters)} slots have projections")
        if st.button("Manage this team"):
            st.session_state["team_id"] = chosen
            go("My Teams")
    elif st.button("Create your first team", type="primary"):
        go("My Teams")
    st.subheader("Weekly projections")
    left, middle, right = st.columns([2, 1, 1])
    name = left.text_input("Find a player", placeholder="Search player name")
    position = middle.selectbox("Position", ["All", "QB", "RB", "WR", "TE"])
    team = right.selectbox("NFL team", ["All"] + sorted(frame["team"].drop_nulls().unique().to_list()))
    if name:
        frame = frame.filter(pl.col("player_display_name").str.to_lowercase().str.contains(name.lower(), literal=True))
    if position != "All":
        frame = frame.filter(pl.col("position") == position)
    if team != "All":
        frame = frame.filter(pl.col("team") == team)
    if frame.height:
        st.subheader("Projection spotlight")
        st.caption("Highest saved projections matching your filters. Select a profile for stats and the weekly outlook.")
        images = player_cards.headshots()
        featured = frame.sort("predicted_ppr_points", descending=True).head(3).to_dicts()
        for column, player_row in zip(st.columns(len(featured)), featured):
            with column:
                player_cards.render(player_row, images, compact=True)
                if st.button("View player profile", key=f"spotlight_{player_row['player_id']}", width="stretch"):
                    go("Player Profiles", player_row["player_id"], player_row.get("source_run") or entry["run"])
        st.subheader("All matching projections")
    columns = {"player_display_name": "Player", "position": "Position", "team": "Team", "opponent_team": "Opponent",
               "predicted_ppr_points": "Projected PPR", "game_date": "Game date", "availability_status": "Saved status",
               "predicted_at_utc": "Forecast saved (UTC)", "source_run": "Source snapshot"}
    columns = {k: v for k, v in columns.items() if k in frame.columns}
    display_table(frame.sort("predicted_ppr_points", descending=True).with_columns(pl.col("predicted_ppr_points").round(2)).select(list(columns)).rename(columns))
    if frame.height:
        choices = {r["player_id"]: r for r in frame.sort("player_display_name").to_dicts()}
        player = st.selectbox("Explore a player", list(choices), format_func=lambda k: label(choices[k]))
        left, right = st.columns(2)
        if left.button("View profile and outlook", width="stretch"):
            go("Player Profiles", player, choices[player].get("source_run", entry["run"]))
        if right.button("Ask Fantasy Assistant", width="stretch"):
            st.session_state["assistant_player"] = player
            go("Fantasy Assistant", run=choices[player].get("source_run", entry["run"]))
