"""Explicit AI actions with player IDs, pinned forecast context, and local chat saves."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tomllib
from uuid import uuid4

import requests
import streamlit as st

from fantasy_football.config import PROJECT_ROOT
from fantasy_football.recommendations.compare_players import compare_players
from fantasy_football.recommendations.generate_outlooks import save
from fantasy_football.recommendations.local_llm import model_digest
from fantasy_football.rag.ask import checked_index
from fantasy_football.rag.build_index import build
from fantasy_football.rag.conversation import respond
from fantasy_football.web.presentation import display_table, label, scoring_edge
from fantasy_football.web import player_cards


def clean_answer(turn):
    """Render accepted prose; retain the complete audit text in a closed expander."""
    if turn.get("reports"):
        parts, notices = [], []
        for item in turn["reports"]:
            prose, note = clean_answer(item)
            parts.append(f"**{item['player']}**\n\n{prose}")
            if note and note not in notices:
                notices.append(note)
        return "\n\n".join(parts), " ".join(notices)
    if turn.get("error") or not turn.get("report"):
        return turn["text"], ""
    folder = Path(turn["report"])
    try:
        if (folder / "comparison.json").exists():
            report = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
            return report["recommendation"], "Saved forecasts; check availability before kickoff."
        report = json.loads((folder / "answer.json").read_text(encoding="utf-8"))
        facts, result = report["retrieval"], report["generation"]
        if result is None:
            return "\n\n".join(s["text"] for s in facts["evidence"]), "Evidence-only mode; no AI answer was generated."
        if not result["accepted"]:
            return "I couldn't verify that answer against the saved facts. Try a more specific question.", ""
        evidence = {s["id"]: s for s in facts["evidence"]}
        lines = []
        for sentence in result["draft"]["sentences"]:
            source = evidence[sentence["source_id"]]
            prefix = f"{source['publisher']} reported on {source['published_at'][:10]}: " if source["category"] == "news" else ""
            text = sentence["text"]
            if source["category"] == "risk":
                # Keep technical qualifications in the saved source details.
                text = text.replace(", conditional on the eligible player population, not a chance of playing", "")
                text = text.replace("Experimental shared-target scoring estimates put", "Estimated scoring probabilities are")
                text = text.replace("Experimental scoring estimates put", "Estimated scoring outcomes are")
            lines.append(prefix + text)
        notes = []
        if any("started" in w for w in facts["warnings"]):
            notes.append("This describes the saved pregame outlook; the game has already started or its kickoff cannot be verified.")
        if any("availability snapshot" in w for w in facts["warnings"]):
            notes.append("Newer availability data exists; this answer uses the saved forecast.")
        return " ".join(lines) or "There isn't enough saved evidence to answer that question.", " ".join(notes)
    except (OSError, ValueError, KeyError):
        return "The saved answer details are unavailable. Generate a new answer to view it here.", ""


def ollama_check():
    if st.button("Check local Ollama"):
        try:
            settings = tomllib.loads((PROJECT_ROOT / "config/outlooks.toml").read_text())
            model_digest(settings)
            st.success(f"Ollama is ready: {settings['model']}")
        except (requests.RequestException, ValueError) as exc:
            st.error(f"Ollama is not ready: {exc}")


def comparisons(entry, predictions):
    st.header("Player Comparison")
    st.caption("Compare the same position or RB/WR/TE for FLEX. Completed games show saved numerical comparisons; new start/sit recommendations require unstarted games.")
    rows = {r["player_id"]: r for r in predictions.to_dicts()}
    if len(rows) < 2:
        st.info("At least two LSTM forecasts are needed.")
        return
    if st.session_state.get("compare_a") not in rows:
        st.session_state["compare_a"] = next(iter(rows))
    left, right = st.columns(2)
    with left:
        a = st.selectbox("Player A", list(rows), format_func=lambda k: label(rows[k]), key="compare_a")
    choices = [k for k in rows if k != a and (rows[k]["position"] == rows[a]["position"] or
                {rows[k]["position"], rows[a]["position"]} <= {"RB", "WR", "TE"})]
    if not choices:
        st.info("No compatible second player in this forecast.")
        return
    with right:
        b = st.selectbox("Player B", choices, format_func=lambda k: label(rows[k]))
    images = player_cards.headshots()
    with left:
        player_cards.render(rows[a], images)
    with right:
        player_cards.render(rows[b], images, accent="#7898f5")
    source_a = rows[a].get("source_run", entry["run"])
    source_b = rows[b].get("source_run", entry["run"])
    use_llm = st.checkbox("Include Qwen's recommendation", value=True)
    ollama_check()
    key = (source_a, source_b, entry["season"], entry["week"], a, b, use_llm)
    if st.button("Generate comparison", type="primary"):
        try:
            with st.spinner("Comparing saved facts and model contributions…"):
                result = compare_players(a, b, entry["week"], entry["season"], run=source_a,
                    run_b=source_b, use_llm=use_llm, allow_started=entry.get("full_week", False))
            st.session_state["comparison_result"] = (key, result)
        except (ValueError, OSError, requests.RequestException) as exc:
            st.error(str(exc))
    cached = st.session_state.get("comparison_result")
    if cached and cached[0] == key:
        result = cached[1]
        st.subheader("Recommendation")
        st.write(result["recommendation"])
        st.caption("Generated: " + result["created_at_utc"] + ". A saved recommendation can become outdated after kickoff or a status change.")
        facts = result["facts"]
        st.write("Higher-projection choice: " + facts["players"].get(facts["model_preference"], "Tie"))
        scoring_edge(facts)
        with st.expander("Risk, availability, and supporting evidence", expanded=False):
            for evidence in facts["evidence"].values():
                st.write(evidence)
            st.caption(facts["uncertainty_note"])
    with st.expander("Previously saved comparisons for this selection"):
        for path in sorted((PROJECT_ROOT / "artifacts/task4/comparisons").glob("[0-9]*/comparison.json"), reverse=True)[:100]:
            report = json.loads(path.read_text())
            saved_sources = [Path(p).name for p in report.get("prediction_runs", [report["prediction_run"]] * 2)]
            if saved_sources == [source_a, source_b] and report["player_ids"] == [a, b]:
                st.caption(report["created_at_utc"] + " · Saved historical recommendation; check current availability.")
                st.write(report["recommendation"])
                break


def assistant(entry, predictions):
    st.header("Fantasy Assistant")
    st.caption("Your weekly fantasy football assistant · Powered locally by Qwen")
    full_week = entry.get("full_week", False)
    sources = sorted(predictions["source_run"].unique().to_list()) if full_week else [entry["run"]]
    records = []
    missing = []
    for source in sources:
        try:
            _, _, found = checked_index(PROJECT_ROOT, entry["season"], entry["week"], run=source)
            records.extend(found)
        except (ValueError, OSError):
            missing.append(source)
    if full_week:
        records = predictions.to_dicts()
    with st.expander("Assistant settings and evidence"):
        ollama_check()
        if st.button("Prepare / refresh assistant evidence"):
            with st.spinner("Preparing evidence for the selected week…"):
                for source in sources:
                    build(season=entry["season"], week=entry["week"], run=source)
            st.rerun()
        retrieval_only = st.checkbox("Show evidence only (no Ollama call)")
    if missing:
        st.info("Some player evidence needs preparation. Open Assistant settings and evidence, then Prepare / refresh assistant evidence.")
    if not records:
        st.info("Prepare evidence for this snapshot before starting a conversation. This does not download new data.")
        return
    key = ("full:" + "|".join(sources) if full_week else entry["run"], entry["season"], entry["week"])
    if st.session_state.get("chat_scope") != key:
        st.session_state["chat_scope"] = key
        st.session_state.pop("web_chat", None)
    chat_dir = PROJECT_ROOT / "local/web/chats"
    sessions = {}
    for path in sorted(chat_dir.glob("*.json"), reverse=True):
        value = json.loads(path.read_text(encoding="utf-8"))
        if tuple(value["scope"]) == key:
            sessions[path.stem] = value
    with st.expander("Saved conversations"):
        if sessions:
            selected = st.selectbox("Conversation", list(sessions), format_func=lambda k: sessions[k]["created_at"])
            if st.button("Resume conversation"):
                st.session_state["web_chat"] = sessions[selected]
                st.rerun()
        if st.button("Start a new conversation"):
            st.session_state.pop("web_chat", None)
            st.rerun()
    if "web_chat" not in st.session_state:
        st.session_state["web_chat"] = {"id": uuid4().hex, "created_at": datetime.now(timezone.utc).isoformat(),
            "scope": list(key), "state": {"season": entry["season"], "week": entry["week"], "players": [], "topic": "outlook"}, "turns": []}
    chat = st.session_state["web_chat"]
    players = {r["player_id"]: r for r in records}
    if st.session_state.get("assistant_player") not in players:
        st.session_state["assistant_player"] = None
    # Keep profile-page shortcuts working while allowing several attached players.
    seed = st.session_state.get("assistant_player")
    if seed and st.session_state.get("attachment_seed") != seed:
        st.session_state["assistant_players"] = [seed]
        st.session_state["attachment_seed"] = seed
    st.session_state["assistant_players"] = [p for p in st.session_state.get("assistant_players", []) if p in players]
    attached = st.multiselect("Attach player profiles (optional)", list(players),
                             format_func=lambda k: label(players[k]), key="assistant_players", max_selections=6)
    if attached:
        st.caption("Profiles attached: " + ", ".join(players[p]["player_display_name"] for p in attached))
        st.caption("Ask about their outlooks, usage, matchups, or risk. For a start/sit comparison, select or name exactly two players.")
    for turn in chat["turns"]:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            clean, notes = clean_answer(turn)
            st.write(clean)
            if notes:
                st.caption(notes)
            if turn.get("report") or turn.get("reports"):
                with st.expander("Sources and saved details"):
                    st.text(turn["text"])
    # Keep the composer in the page flow, above the fixed news footer.
    with st.container():
        question = st.chat_input("Ask a fantasy football question", max_chars=1000)
    if question:
        memory = dict(chat["state"])
        if attached:
            memory["players"] = attached
        memory["attachments"] = attached
        try:
            with st.spinner("Retrieving player evidence…" if retrieval_only else "Qwen is reading the saved evidence…"):
                result = respond(question, memory, retrieval_only=retrieval_only,
                    **({"weekly_records": records} if full_week else {"run": entry["run"]}))
            chat["state"] = result["state"]
            turn = {"question": question, "text": result["text"], "report": result["report"],
                    "reports": result.get("reports", []), "attached_players": attached}
        except (ValueError, OSError, requests.RequestException) as exc:
            turn = {"question": question, "text": "Please check: " + str(exc), "error": True}
        chat["turns"].append(turn)
        chat_dir.mkdir(parents=True, exist_ok=True)
        save(chat_dir / f"{chat['id']}.json", chat)
        st.rerun()
