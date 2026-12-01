"""Named teams and lineup editing; changes save only on explicit button presses."""

import streamlit as st
from html import escape

from fantasy_football.web import teams, team_data, player_cards, risk_panel
from fantasy_football.web.presentation import go, label, display_table


@st.dialog("Recent player games", width="large")
def show_recent(player, entry):
    st.subheader(player["player_display_name"])
    if player.get("predicted_ppr_points") is not None:
        source = entry["source_entries"][player["source_run"]] if entry.get("full_week") else entry
        st.caption(f"Week {entry['week']} · Saved projection: {player['predicted_ppr_points']:.2f} PPR")
        risk_panel.render(source, player)
    else:
        st.info("No saved projection is available for a scoring-risk estimate this week.")
    st.subheader("Recent game statistics")
    st.caption(f"Latest five reported completed games in {entry['season']}, through Week {entry['week']}.")
    history = team_data.recent_games(player["player_id"], entry["season"], entry["week"])
    if history.is_empty():
        st.info("No completed game statistics are available for this player in this period.")
        return
    labels = {"week": "Week", "opponent_team": "Opponent", "calculated_ppr_points": "PPR",
              "targets": "Targets", "receptions": "Receptions", "receiving_yards": "Receiving yards",
              "receiving_tds": "Receiving TDs", "carries": "Carries", "rushing_yards": "Rushing yards",
              "rushing_tds": "Rushing TDs", "attempts": "Pass attempts", "passing_yards": "Passing yards",
              "passing_tds": "Passing TDs", "passing_interceptions": "Interceptions"}
    if player["position"] != "QB":
        labels = {k: v for k, v in labels.items() if k not in {"attempts", "passing_yards", "passing_tds", "passing_interceptions"}}
    labels = {k: v for k, v in labels.items() if k in history.columns}
    display_table(history.select(list(labels)).rename(labels))
    st.caption("Saved results, not live scoring. Missing game records are not treated as zero-point performances.")


def visual_lineup(team, records, entry):
    images = player_cards.headshots()
    assigned = {p for p in team["assignments"].values() if p}
    groups = {"Starters": [(s, p) for s, p in team["assignments"].items() if not s.startswith("BENCH")],
              "Bench": [(s, p) for s, p in team["assignments"].items() if s.startswith("BENCH")],
              "Unassigned": [("—", p) for p in records if p not in assigned]}
    for title, slots in groups.items():
        if not slots:
            continue
        st.subheader(title)
        for slot, identity in slots:
            with st.container(border=True):
                if not identity:
                    st.caption(f"{slot} · Empty slot")
                    continue
                player = records[identity]
                slot_col, portrait, name, opponent, projected, scored, profile = st.columns(
                    [.5, 1.1, 2.5, 1, 1.1, 1.1, 1], vertical_alignment="center")
                slot_col.caption(slot)
                image = player_cards.photo(images.get(identity)) if images.get(identity) else None
                initials = "".join(p[0] for p in player["player_display_name"].split()[:2])
                face = f'<img src="{image}" alt="{escape(player["player_display_name"])} headshot" style="width:100%;height:100%;object-fit:contain">' if image else escape(initials)
                with portrait:
                    st.html(f'<div style="width:88px;max-width:100%;height:88px;border-radius:12px;background:#35bb9c22;display:flex;align-items:center;justify-content:center;overflow:hidden;font-weight:700">{face}</div>')
                with name:
                    if st.button(player["player_display_name"], key=f"recent_{team['id']}_{identity}", width="stretch"):
                        show_recent(player, entry)
                    st.caption(f"{player['position']} · {player.get('team') or '--'}")
                if profile.button("Profile", key=f"profile_{team['id']}_{identity}",
                                  help=f"Open {player['player_display_name']}'s player profile"):
                    go("Player Profiles", identity, player.get("source_run") or entry["run"])
                for column, heading, value in ((opponent, "Opponent", player["opponent_team"]),
                        (projected, "Projected PPR", player["predicted_ppr_points"]), (scored, "Scored PPR", player["actual_ppr"])):
                    column.caption(heading)
                    column.write("**" + ("--" if value is None else f"{value:.2f}" if isinstance(value, (int, float)) else str(value)) + "**")


def render(entry, predictions, players):
    st.header("My Teams")
    st.caption("Local demo teams · Saved on this computer · Full PPR")
    saved, warnings = teams.list_teams()
    for warning in warnings:
        st.warning(warning)
    with st.expander("Create a team", expanded=not saved):
        with st.form("create_team"):
            name = st.text_input("Team name", max_chars=60)
            extra = st.checkbox("Add a second FLEX", key="new_flex")
            if st.form_submit_button("Create team"):
                try:
                    created = teams.create(name, extra)
                    st.session_state["team_id"] = created["id"]
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    if not saved:
        return
    by_id = {t["id"]: t for t in saved}
    if st.session_state.get("team_id") not in by_id:
        st.session_state["team_id"] = saved[0]["id"]
    identity = st.selectbox("Saved team", list(by_id), format_func=lambda k: by_id[k]["name"], key="team_id")
    team = by_id[identity]
    version = f"{identity}_{team['revision']}"
    with st.expander("Team settings"):
        with st.form("settings_" + version):
            name = st.text_input("Rename team", value=team["name"])
            extra = st.checkbox("Second FLEX (RB / WR / TE)", value=team["extra_flex"])
            st.caption("Removing the extra FLEX keeps its player on your roster as unassigned.")
            if st.form_submit_button("Save settings"):
                try:
                    teams.persist(teams.configure(team, name, extra), team["revision"])
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    roster = {p["player_id"]: p for p in team["roster"]}
    available = {p["player_id"]: p for p in players if p["player_id"] not in roster}
    if available:
        with st.form("add_" + version):
            addition = st.selectbox("Add a player to the roster", list(available), format_func=lambda k: label(available[k]))
            if st.form_submit_button("Add player"):
                teams.persist(teams.add_player(team, available[addition]), team["revision"])
                st.rerun()
    if not roster:
        st.info("Add players, then assign your starters and bench below.")
        return
    with st.expander("Edit starters and bench"):
        with st.form("lineup_" + version):
            columns = st.columns(2)
            assignments = {}
            for i, slot in enumerate(teams.slots(team["extra_flex"])):
                choices = [""] + [k for k, p in roster.items() if teams.eligible(p["position"], slot)]
                with columns[0 if not slot.startswith("BENCH") else 1]:
                    current = team["assignments"][slot] or ""
                    assignments[slot] = st.selectbox(slot, choices, index=choices.index(current),
                        format_func=lambda k: "Empty" if not k else label(roster[k]), key=f"slot_{version}_{slot}") or None
            if st.form_submit_button("Save lineup", type="primary"):
                try:
                    teams.persist(team | {"assignments": assignments}, team["revision"])
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    forecasts = team_data.lineup_records(entry, roster, predictions, players)
    assigned = {p for p in team["assignments"].values() if p}
    unused = [p["player_display_name"] for k, p in roster.items() if k not in assigned]
    if unused:
        st.warning("Unassigned roster players: " + ", ".join(unused))
    starters = [p for slot, p in team["assignments"].items() if not slot.startswith("BENCH")]
    known = [forecasts[p]["predicted_ppr_points"] for p in starters if p in forecasts and forecasts[p]["predicted_ppr_points"] is not None]
    actuals = [forecasts[p]["actual_ppr"] for p in starters if p in forecasts and forecasts[p]["actual_ppr"] is not None]
    left, middle, right = st.columns(3)
    left.metric("Projected starter subtotal", f"{sum(known):.2f} PPR" if known else "--")
    middle.metric("Scored starter subtotal", f"{sum(actuals):.2f} PPR" if actuals else "--")
    right.metric("Results available", f"{len(actuals)} / {len(starters)}")
    st.caption(f"{len(known)}/{len(starters)} starting slots have projections. Scored subtotal includes reported results only, not bench scores.")
    st.caption("Click a player's name to see recent game statistics. -- means no saved value is available.")
    visual_lineup(team, forecasts, entry)
    st.caption("Subtotal includes available projections only; empty slots and missing forecasts are not scored as zero.")
    chosen = st.selectbox("View roster player", list(roster), format_func=lambda k: label(roster[k]))
    if st.button("Open player profile"):
        go("Player Profiles", chosen, forecasts.get(chosen, {}).get("source_run", entry["run"]))
    with st.expander("Remove roster players"):
        remove = st.multiselect("Players to remove", list(roster), format_func=lambda k: label(roster[k]))
        if st.button("Remove selected players", disabled=not remove):
            teams.persist(teams.remove_players(team, remove), team["revision"])
            st.rerun()
