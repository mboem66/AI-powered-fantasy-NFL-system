"""Small shared UI helpers and a saved-headline ticker; no model calls."""

from datetime import datetime, timedelta, timezone
from html import escape
from math import isfinite
from urllib.parse import urlparse

import streamlit as st
import polars as pl

from fantasy_football.config import PROJECT_ROOT
from fantasy_football.rag.refresh_news import load_news


def style():
    light = st.session_state.get("appearance") == "Light"
    bg, panel, fg = ("#eef0f3", "#ffffff", "#26313f") if light else ("#22272e", "#2c333d", "#edf0f4")
    st.html(f"""<style>
    :root {{ --ff-bg:{bg}; --ff-panel:{panel}; --ff-text:{fg}; }}
    .stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"] {{background:{bg};color:{fg}}}
    [data-testid="stSidebar"], [data-testid="stSidebar"]>div {{background:{panel};color:{fg}}}
    h1,h2,h3,h4,p,label,[data-testid="stMetricValue"],[data-testid="stMetricLabel"],.stCaption {{color:{fg}!important}}
    [data-testid="stTextInput"] input,[role="combobox"],textarea {{background:{panel}!important;color:{fg}!important}}
    button[kind="secondary"],button[kind="secondaryFormSubmit"] {{background:{panel}!important;color:{fg}!important;border:1px solid #71809666}}
    input::placeholder,textarea::placeholder {{color:#718096!important;opacity:1}}
    [data-testid="stChatInput"] {{background:{panel}!important;border:1px solid #71809666}}
    </style>""")
    st.html("""<style>
    .block-container {padding-top:4rem;padding-bottom:7rem;max-width:1600px}
    /* Local Windows font stacks keep the demo offline and add a sports editorial feel. */
    .stApp {font-family:'Segoe UI',Tahoma,sans-serif}
    h1,h2,h3 {font-family:'Segoe UI','Calibri',sans-serif!important;
        letter-spacing:-.02em!important;font-weight:600!important}
    [data-testid="stMetricValue"] {font-family:'Bahnschrift','Arial Narrow',sans-serif!important;font-variant-numeric:tabular-nums}
    .ff-kicker {font-family:'Bahnschrift','Arial Narrow',sans-serif}
    [data-testid="stMetric"] {background:var(--ff-panel);
        border:1px solid #71809644;border-radius:10px;padding:16px}
    .ff-kicker {font-size:.75rem;font-weight:800;letter-spacing:.16em;color:#94abc4}
    .ff-hero {padding:8px 0 20px;margin-bottom:8px}
    .ff-hero h1 {margin:0;font-size:1.9rem}
    .ff-brand {padding:12px 0 24px;display:flex;flex-direction:column;gap:6px}
    .ff-brand span {font-size:12px;letter-spacing:.12em;color:#94abc4;font-weight:700}
    .ff-brand strong {font-family:'Bahnschrift',sans-serif;font-size:23px;color:var(--ff-text)}
    .ff-brand small {font-size:10px;letter-spacing:.09em;opacity:.7}
    .st-key-main_navigation {margin-bottom:20px}
    .st-key-main_navigation [role="radiogroup"] {gap:6px;width:100%;align-items:stretch}
    .st-key-main_navigation label {padding:11px 14px!important;border:1px solid transparent;
        border-radius:9px;transition:background .15s;width:100%!important;max-width:none!important;box-sizing:border-box;margin:0!important}
    .st-key-main_navigation label:hover {background:#94abc412;border-color:#94abc444}
    .st-key-main_navigation label:has(input:checked) {background:#94abc422;border-color:#94abc477;
        box-shadow:inset 3px 0 #94abc4;font-weight:700}
    .st-key-main_navigation label>div>div:first-child {display:none}
    .st-key-main_navigation label:focus-within {outline:2px solid #94abc4;outline-offset:2px}
    .ff-week-heading {display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;
        font-size:11px;letter-spacing:.08em;padding:8px 0;color:var(--ff-text)}
    .ff-week-heading span {opacity:.6}
    .ff-games {display:flex;gap:10px;overflow-x:auto;padding:0 0 10px;scrollbar-width:thin}
    .ff-game {min-width:165px;background:var(--ff-panel);border:1px solid #8796a633;border-radius:8px;padding:12px 14px;color:var(--ff-text)}
    .ff-game small {font-size:9px;letter-spacing:.1em;opacity:.65}
    .ff-game>div {display:flex;justify-content:space-between;margin:7px 0;font-size:15px;font-variant-numeric:tabular-nums}
    .ff-game footer {font-size:10px;opacity:.6;white-space:nowrap}
    .ff-leaders {display:flex;align-items:stretch;background:var(--ff-panel);border:1px solid #8796a633;
        border-radius:8px;overflow:hidden;color:var(--ff-text);margin-bottom:18px}
    .ff-leader-heading {padding:10px 14px;display:flex;flex-direction:column;justify-content:center;
        gap:6px;flex-shrink:0;border-right:1px solid #8796a633;font-size:10px;letter-spacing:.07em}
    .ff-leader-heading label {font-size:10px;letter-spacing:0;opacity:.7}
    .ff-leader-window {overflow:hidden;flex:1;min-width:0}
    .ff-leader-track {display:flex;width:max-content;animation:ff-leaders 100s linear infinite}
    .ff-leader-track>div {display:flex;flex-shrink:0}
    .ff-leader-track span {padding:12px 24px;display:flex;gap:12px;align-items:center;white-space:nowrap;font-size:12px;border-right:1px solid #8796a633}
    .ff-leader-track em {font-style:normal;font-size:9px;letter-spacing:.06em;opacity:.6}
    .ff-leader-track b {color:#94abc4;font-variant-numeric:tabular-nums}
    .ff-leaders:hover .ff-leader-track,.ff-leaders:focus-within .ff-leader-track,
    .ff-leaders:has(input:checked) .ff-leader-track {animation-play-state:paused}
    @keyframes ff-leaders {to {transform:translateX(-50%)}}
    @media(prefers-reduced-motion:reduce) {.ff-leader-track {animation:none}.ff-leader-window {overflow:auto}}
    </style>""")


def go(page, player=None, run=None):
    st.session_state["navigate_to"] = page
    if player:
        st.session_state["selected_player"] = player
    if run:
        st.session_state["navigate_run"] = run
    st.rerun()


def label(row):
    return f"{row['player_display_name']} · {row['position']} · {row.get('team') or 'Team unknown'}"


def scoring_edge(facts):
    """Display model scoring estimates, independent of Qwen's selected starter."""
    probabilities = facts["probabilities"]
    values = [float(probabilities[k]) for k in ("a_outscores_b", "tie", "b_outscores_a")]
    if any(not isfinite(v) or not 0 <= v <= 1 for v in values) or abs(sum(values) - 1) > .000001:
        st.warning("Scoring probabilities are unavailable or invalid.")
        return
    values = [v / sum(values) for v in values]
    # Round together to one decimal so the displayed labels total exactly 100%.
    units = [int(v * 1000) for v in values]
    for index in sorted(range(3), key=lambda i: values[i] * 1000 - units[i], reverse=True)[:1000-sum(units)]:
        units[index] += 1
    names = [facts["players"]["A"], "Tie", facts["players"]["B"]]
    colors = ["#94abc4", "#8794a8", "#7898f5"]
    labels = [f"{name}: {value / 10:.1f}%" for name, value in zip(names, units)]
    st.subheader("Estimated scoring edge")
    st.write(f"**{labels[0]}**  ·  **{labels[2]}**" + (f"  ·  {labels[1]}" if values[1] else ""))
    segments = "".join(f'<div title="{escape(label)}" style="width:{value * 100:.6f}%;background:{color};height:28px"></div>'
                       for label, value, color in zip(labels, values, colors))
    st.html(f'<div role="img" aria-label="{escape("; ".join(labels))}" style="display:flex;border-radius:9px;overflow:hidden;width:100%">{segments}</div>')
    winner = 0 if values[0] > values[2] else 2
    strongest = values[winner]
    description = ("No clear scoring edge." if abs(values[0] - values[2]) < .02 else
                   f"{'Slight edge' if strongest < .60 else 'Scoring edge'} to {names[winner]}.")
    st.write(description)
    st.caption("Experimental estimate of who scores more PPR points, based on historical model errors. Not Qwen's confidence or a probability of playing. Gray represents ties.")


def display_table(frame):
    if st.session_state.get("appearance") != "Light":
        st.dataframe(frame, hide_index=True, width="stretch")
        return
    rows = frame.to_dicts() if isinstance(frame, pl.DataFrame) else frame
    if not rows:
        st.info("No rows match this selection.")
        return
    # A semantic table keeps light-mode text readable, including inside long tables.
    columns = list(rows[0])
    def cell(value):
        return "—" if value is None else f"{value:.2f}" if isinstance(value, float) else escape(str(value))
    head = "".join(f"<th>{escape(str(c))}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{cell(row.get(c))}</td>" for c in columns) + "</tr>" for row in rows)
    st.html(f'<style>.ff-table{{max-height:430px;overflow:auto;background:var(--ff-panel);color:var(--ff-text)}}'
            '.ff-table table{width:100%;border-collapse:collapse;font-size:14px}.ff-table th,.ff-table td{padding:10px 12px;white-space:nowrap;border-bottom:1px solid #71809633;text-align:left}'
            '.ff-table th{position:sticky;top:0;background:var(--ff-panel)}</style>'
            f'<div class="ff-table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def ticker(root=PROJECT_ROOT):
    try:
        _, snapshot = load_news(root)
    except (OSError, ValueError) as exc:
        st.caption(f"News unavailable: {exc}")
        return
    now = datetime.now(timezone.utc)
    latest = {}
    for item in sorted(snapshot.get("articles", []), key=lambda r: r["retrieved_at"]):
        url = urlparse(item["url"])
        host = url.hostname or ""
        if url.scheme != "https" or not any(host == domain or host.endswith("." + domain) for domain in ("cbssports.com", "foxsports.com")):
            continue
        if "/nfl/" not in url.path:
            continue  # NFL feeds sometimes include college-football cross-promotions.
        published = datetime.fromisoformat(item["published_at"])
        if published.tzinfo and now - timedelta(days=7) <= published <= now:
            latest[item["id"]] = item
    items = sorted(latest.values(), key=lambda r: r["published_at"], reverse=True)[:15]
    stamp = snapshot.get("created_at_utc", snapshot.get("created_at", "unknown"))
    stale = ""
    try:
        if now - datetime.fromisoformat(stamp) > timedelta(hours=48):
            stale = " • Refresh overdue"
    except (ValueError, TypeError):
        stale = " • Refresh time unknown"
    failed = [name for name, value in snapshot.get("feeds", {}).items() if value.get("status") != "ok"]
    if failed:
        stale += " • Feed needs refresh"
    links = "".join(f'<a href="{escape(r["url"], quote=True)}" target="_blank" rel="noopener noreferrer">'
                    f'{escape(r["title"])} <small>{escape(r["publisher"])} · {escape(r["published_at"][:10])}</small></a>' for r in items)
    if not links:
        links = '<span>No headlines from the last seven days. Refresh the saved news feeds.</span>'
    st.html(f"""<style>
    .ff-news {{position:fixed;bottom:0;left:0;right:0;z-index:1000001;background:var(--ff-bg);color:var(--ff-text);
        border-top:2px solid #94abc4;padding:8px 18px;box-shadow:0 -4px 18px #0002;font-size:12px}}
    .ff-news-head {{display:flex;gap:16px;align-items:center;flex-wrap:wrap}}
    .ff-news-head strong {{color:#94abc4}} .ff-news input {{margin-right:4px}}
    .ff-strip {{overflow:auto;white-space:nowrap;padding-top:6px}}
    .ff-track {{display:inline-flex;gap:44px;animation:ff-scroll 130s linear infinite}}
    .ff-track a {{color:var(--ff-text);text-decoration:none;font-size:14px}} .ff-track small {{opacity:.65;margin-left:8px}}
    .ff-news:hover .ff-track,.ff-news:focus-within .ff-track,.ff-news:has(input:checked) .ff-track {{animation-play-state:paused}}
    @keyframes ff-scroll {{0%,8% {{transform:translateX(0)}} 100% {{transform:translateX(-85%)}}}}
    @media(prefers-reduced-motion:reduce) {{.ff-track {{animation:none}}}}
    </style><aside class="ff-news" aria-label="Recent NFL news">
    <div class="ff-news-head"><strong>RECENT NFL NEWS</strong><span>Current feed, independent of selected week · Refreshed {escape(str(stamp))}{stale}</span>
    <label><input type="checkbox" aria-label="Pause news scrolling">Pause</label></div>
    <div class="ff-strip"><div class="ff-track">{links}</div></div></aside>""")
