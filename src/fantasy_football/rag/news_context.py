"""Match full player names and attach dated news without changing predictions."""

from datetime import datetime, timedelta, timezone
import re
import tomllib
from zoneinfo import ZoneInfo

import polars as pl

from fantasy_football.rag.refresh_news import load_news
from fantasy_football.rag.retrieve import normalize


def aliases(name):
    normalized = normalize(name)
    base = re.sub(r"\s+(jr|sr|ii|iii|iv)$", "", normalized)
    return {normalized, base, re.sub(r"^([a-z]) ([a-z]) ", r"\1\2 ", base)}


def attach_news(records, root, now):
    path, snapshot = load_news(root)
    if path is None:
        return None, {"note": "No news snapshot; run rag.refresh_news and rebuild the index"}
    settings = tomllib.loads((root / "config/news.toml").read_text())
    names = {}
    for row in records:
        for name in aliases(row["player_display_name"]):
            names.setdefault(name, set()).add(row["player_id"])
    matched = {r["player_id"]: [] for r in records}
    review = []
    for article in snapshot["articles"]:
        text = " " + normalize(article["title"] + " " + article["summary"]) + " "
        identities, ambiguous = set(), False
        for name, ids in names.items():
            if " " + name + " " in text:
                if len(ids) == 1:
                    identities.update(ids)
                else:
                    ambiguous = True
        if ambiguous or not identities:
            review.append({"url": article["url"], "reason": "ambiguous_name" if ambiguous else "no_full_name_match"})
            continue
        for identity in identities:
            matched[identity].append(article)
    schedules = {}
    for season in {r["season"] for r in records}:
        file = root / f"data/raw/schedules/{season}.parquet"
        if file.exists():
            schedules.update({r["game_id"]: r for r in pl.read_parquet(file).to_dicts()})
    attached, covered = 0, 0
    for row in records:
        schedule = schedules.get(row["game_id"], {})
        if not schedule.get("gametime") or not schedule.get("gameday"):
            continue  # Unknown kickoff cannot support a pregame news boundary.
        kickoff = datetime.fromisoformat(f"{schedule['gameday']}T{schedule['gametime']}").replace(tzinfo=ZoneInfo("America/New_York"))
        cutoff = min(now, kickoff)
        eligible = [a for a in matched[row["player_id"]] if
            cutoff - timedelta(days=settings["lookback_days"]) <= datetime.fromisoformat(a["published_at"]) <= cutoff and
            datetime.fromisoformat(a["retrieved_at"]) <= cutoff]
        # Select the latest OBSERVED version per URL, never a future correction.
        versions = {}
        for article in sorted(eligible, key=lambda a: a["retrieved_at"]):
            versions[article["id"]] = article
        chosen = sorted(versions.values(), key=lambda a: (a["published_at"], a["retrieved_at"]), reverse=True)[:settings["max_articles_per_player"]]
        player_count = 0
        for article in chosen:
            excerpts = list(dict.fromkeys([" ".join(article[key].split()[:25]) for key in ("title", "summary")]))
            excerpts = [text for text in excerpts if any(" " + alias + " " in " " + normalize(text) + " "
                                                        for alias in aliases(row["player_display_name"]))]
            if not excerpts:
                continue
            row["chunks"].append({"id": "news_" + article["version"], "category": "news", "kind": "rss_summary",
                "source": article["url"], "publisher": article["publisher"], "published_at": article["published_at"],
                "retrieved_at": article["retrieved_at"], "stale_after_hours": settings["stale_after_hours"],
                "excerpts": excerpts,
                "text": f"{article['publisher']} published {article['published_at']}. Headline: {article['title']}. "
                        f"Feed summary: {article['summary']} This is a dated report, not a verified current playing designation."})
            player_count += 1
        row["news_as_of"] = cutoff.astimezone(timezone.utc).isoformat()
        attached += player_count
        covered += bool(player_count)
    return path, {"snapshot": str(path), "feeds": snapshot["feeds"], "matched_players": covered,
                  "attached_passages": attached, "review": review,
                  "note": "RSS headlines/summaries only. Exact full-name matches; seven-day window. "
                          "Publication and first-observed times must precede kickoff. News does not change the saved projection."}
