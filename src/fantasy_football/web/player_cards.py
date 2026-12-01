"""Reusable player cards; headshots are display assets, never model inputs."""

import base64
from datetime import datetime, timezone
from html import escape
from io import BytesIO
from urllib.parse import urlparse

from PIL import Image
import polars as pl
import requests
import streamlit as st

from fantasy_football.config import PROJECT_ROOT


def headshots(root=PROJECT_ROOT):
    path = root / "data/raw/players/latest.parquet"
    if not path.exists():
        return {}
    frame = pl.read_parquet(path, columns=["gsis_id", "headshot"])
    return {r["gsis_id"]: r["headshot"] for r in frame.to_dicts() if r["gsis_id"] and r["headshot"]}


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def photo(url):
    """Cache small verified images; unavailable images simply use initials."""
    parsed = urlparse(url or "")
    if parsed.scheme != "https" or parsed.hostname not in {"static.www.nfl.com", "static.clubs.nfl.com", "a.espncdn.com"}:
        return None
    try:
        with requests.get(url, timeout=5, stream=True, allow_redirects=False) as response:
            if response.status_code != 200:
                return None
            content = bytearray()
            for chunk in response.iter_content(65536):
                content.extend(chunk)
                if len(content) > 8_000_000:
                    return None
        # Decode before embedding so a bad URL never produces a broken image icon.
        with Image.open(BytesIO(content)) as image:
            if image.width * image.height > 16_000_000:
                return None
            image.thumbnail((320, 320))
            output = BytesIO()
            image.convert("RGBA").save(output, format="PNG")
        return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")
    except (requests.RequestException, OSError, ValueError, Image.DecompressionBombError):
        return None


def card_html(player, image=None, accent="#35bb9c", recent=None, compact=False):
    name = str(player["player_display_name"])
    initials = "".join(part[0] for part in name.split()[:2]).upper()
    portrait = (f'<img src="{escape(image, quote=True)}" alt="{escape(name)} headshot">' if image else
                f'<span aria-label="Headshot unavailable">{escape(initials)}</span>')
    projection = player.get("predicted_ppr_points")
    points = f"{projection:.2f}" if projection is not None else "—"
    opponent = player.get("opponent_team") or "Opponent unavailable"
    date = str(player.get("game_date") or "Game date unavailable")[:10]
    status = player.get("availability_status") or "No designation supplied"
    status = "No designation listed" if status == "not_listed" else str(status).replace("_", " ").capitalize()
    saved = player.get("predicted_at_utc") or "Unavailable"
    try:
        saved = datetime.fromisoformat(str(saved).replace("Z", "+00:00")).astimezone(timezone.utc).strftime("%b %d, %Y · %H:%M UTC")
    except (ValueError, TypeError):
        pass
    recent_line = f'<div class="ff-card-note">Recent average · {recent:.2f} PPR</div>' if recent is not None else ""
    return f'''<style>
    .ff-player-card{{border:1px solid #71809655;border-top:3px solid {accent};border-radius:16px;
        background:var(--ff-panel);color:var(--ff-text);padding:20px;min-height:285px;box-sizing:border-box}}
    .ff-card-top{{display:flex;align-items:center;gap:16px;margin-bottom:18px}}
    .ff-portrait{{width:100px;height:100px;flex-shrink:0;border-radius:16px;background:linear-gradient(145deg,#35bb9c22,#7898f522);
        display:flex;align-items:center;justify-content:center;overflow:hidden;font-size:30px;font-weight:700}}
    .ff-portrait img{{width:100%;height:100%;object-fit:contain}}
    .ff-card-name{{font-family:'Bahnschrift','Arial Narrow',sans-serif;font-size:25px;font-weight:700;line-height:1.15}}
    .ff-card-badge{{display:inline-block;font-size:12px;letter-spacing:.06em;border:1px solid #71809666;border-radius:6px;padding:3px 7px;margin-top:9px}}
    .ff-card-score{{font-family:'Bahnschrift','Arial Narrow',sans-serif;font-size:36px;font-variant-numeric:tabular-nums}}
    .ff-card-score small{{font-family:'Segoe UI',sans-serif;font-size:13px;opacity:.8}}
    .ff-card-note{{font-size:12px;line-height:1.7;opacity:.8;overflow-wrap:anywhere}}
    .ff-compact .ff-card-top{{min-height:110px;gap:12px}}
    .ff-compact .ff-portrait{{width:76px;height:88px}}
    .ff-compact .ff-card-name{{font-size:20px;overflow-wrap:anywhere}}
    .ff-compact .ff-card-top>div:last-child{{min-width:0}}
    @media(max-width:700px){{.ff-portrait{{width:75px;height:75px}}.ff-card-name{{font-size:21px}}}}
    </style><article class="ff-player-card{' ff-compact' if compact else ''}" aria-label="{escape(name)} player card" style="border-top-color:{accent}">
    <div class="ff-card-top"><div class="ff-portrait">{portrait}</div><div>
    <div class="ff-card-name">{escape(name)}</div>
    <span class="ff-card-badge">{escape(str(player.get('position') or ''))} · {escape(str(player.get('team') or 'Team unknown'))}</span>
    </div></div><div class="ff-card-score">{points} <small>projected PPR</small></div>
    <div class="ff-card-note">vs {escape(str(opponent))} · {escape(date)}</div>{recent_line}
    <div class="ff-card-note">Saved status: {escape(str(status))}</div>
    <div class="ff-card-note">Forecast: {escape(str(saved))}</div></article>'''


def render(player, images, accent="#35bb9c", recent=None, compact=False):
    url = images.get(player["player_id"])
    st.html(card_html(player, photo(url) if url else None, accent, recent, compact))
