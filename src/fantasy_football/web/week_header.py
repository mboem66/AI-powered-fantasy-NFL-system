"""Weekly scoreboard and PPR leaders from saved results, never live scores."""

from datetime import datetime, timezone
from html import escape

import polars as pl
import streamlit as st

from fantasy_football.config import PROJECT_ROOT
from fantasy_football.modeling.weekly_report import kickoff
from fantasy_football.web import statistics


def game_cards(season, week, root=PROJECT_ROOT, now=None):
    now = now or datetime.now(timezone.utc)
    schedule = pl.read_parquet(root / f"data/raw/schedules/{season}.parquet")
    games = schedule.filter((pl.col("season") == season) & (pl.col("week") == week) &
                            (pl.col("game_type") == "REG")).sort("gameday", "gametime")
    cards = []
    for game in games.to_dicts():
        start = kickoff(game)
        reported = start is not None and start <= now and all(game.get(k) is not None for k in ("home_score", "away_score"))
        status = "SAVED RESULT" if reported else "AWAITING RESULT" if start and start <= now else "SCHEDULED"
        date = str(game.get("gameday") or "Date TBD")
        time = str(game.get("gametime") or "Time TBD")
        sides = "".join(f'<div><strong>{escape(str(game[side + "_team"]))}</strong>'
                        f'<b>{game[side + "_score"]:g}</b></div>' if reported else
                        f'<div><strong>{escape(str(game[side + "_team"]))}</strong><b>--</b></div>' for side in ("away", "home"))
        cards.append(f'<article class="ff-game"><small>{status}</small>{sides}<footer>{escape(date)} · {escape(time)} ET</footer></article>')
    return "".join(cards)


def leader_items(season, week, root=PROJECT_ROOT):
    items = []
    for cumulative, period in ((False, f"WEEK {week}"), (True, f"SEASON THROUGH WK {week}")):
        table, _ = statistics.leaders(season, week, "PPR points", cumulative=cumulative, root=root)
        if table.is_empty():
            items.append(f'<span><em>{period}</em>No reported player results yet</span>')
        for row in table.head(5).to_dicts():
            items.append(f'<span><em>{period} · #{row["Rank"]}</em><strong>{escape(row["Player"])}</strong>'
                         f'<b>{row["PPR points"]:.1f} PPR</b></span>')
    return "".join(items)


def render(season, week):
    st.html(f'<div class="ff-week-heading"><strong>WEEK {week} SCOREBOARD</strong><span>{season} REGULAR SEASON · SAVED RESULTS</span></div>')
    try:
        cards = game_cards(season, week)
        st.html(f'<section class="ff-games" tabindex="0" aria-label="Week {week} games; scroll horizontally">{cards or "No schedule available."}</section>')
    except (OSError, ValueError, pl.exceptions.PolarsError):
        st.caption("Weekly schedule unavailable. Refresh the saved data.")
    try:
        items = leader_items(season, week)
        # Repeat the same group for a seamless loop; hide the duplicate from screen readers.
        st.html(f'''<section class="ff-leaders" aria-label="Weekly and season PPR leaders">
        <div class="ff-leader-heading"><strong>PPR LEADERS</strong><label><input type="checkbox" aria-label="Pause player leaders"> Pause</label></div>
        <div class="ff-leader-window" tabindex="0"><div class="ff-leader-track"><div>{items}</div><div aria-hidden="true">{items}</div></div></div>
        </section>''')
    except (OSError, ValueError, pl.exceptions.PolarsError):
        st.caption("PPR leaders unavailable. Refresh the saved player statistics.")

