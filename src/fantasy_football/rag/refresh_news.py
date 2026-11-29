"""Collect the approved RSS summaries; preserve versions and failed-source history."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from html.parser import HTMLParser
import json
import re
import tomllib
from urllib.parse import urlsplit, urlunsplit
import xml.etree.ElementTree as ET

import requests

from fantasy_football.config import PROJECT_ROOT
from fantasy_football.data.storage import pending_run, publish_run
from fantasy_football.recommendations.generate_outlooks import save


class PlainText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.hidden = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def plain(value):
    parser = PlainText()
    parser.feed(value or "")
    return " ".join(" ".join(parser.parts).split())


def parse_feed(content, feed, now):
    if len(content) > 2_000_000 or re.search(br"<!\s*(DOCTYPE|ENTITY)", content, re.I):
        raise ValueError("Feed exceeds size limit or contains an unsupported XML declaration")
    tree = ET.fromstring(content)
    items = tree.findall(".//item")
    if not items:
        raise ValueError("Feed has no RSS items")
    articles, skipped = {}, {}
    for item in items:
        reason = None
        title, summary = plain(item.findtext("title")), plain(item.findtext("description"))
        link = urlsplit((item.findtext("link") or "").strip())
        if link.scheme not in {"https", "http"} or not (link.hostname == feed["article_host"] or
                                                        (link.hostname or "").endswith("." + feed["article_host"])):
            reason = "invalid_link"
        elif re.search(r"promo code|\b(odds|betting|bets|kalshi|sportsbook)\b|how to (watch|bet)|live stream", title, re.I):
            reason = "promotion_or_watch_guide"
        elif not title or not summary:
            reason = "missing_title_or_summary"
        try:
            published = parsedate_to_datetime((item.findtext("pubDate") or "").strip())
            if published.tzinfo is None or published > now:
                reason = reason or "invalid_or_future_date"
        except (ValueError, TypeError):
            published = None
            reason = reason or "missing_date"
        if reason:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        url = urlunsplit((link.scheme, link.netloc, link.path, "", ""))
        identity = sha256(url.encode()).hexdigest()[:20]
        # A changed summary gets a new version instead of replacing an old observation.
        version = sha256((url + title + summary).encode()).hexdigest()[:20]
        articles[version] = {"id": identity, "version": version, "publisher": feed["name"], "feed_id": feed["id"],
            "url": url, "title": title[:500], "summary": summary[:1800], "published_at": published.astimezone(timezone.utc).isoformat(),
            "retrieved_at": now.isoformat(), "content_kind": "rss_summary"}
    return list(articles.values()), {"received": len(items), "retained": len(articles), "skipped": skipped}


def load_news(root):
    parent = root / "artifacts/task5/news"
    pointer = parent / "latest.json"
    if not pointer.exists():
        return None, {"articles": [], "feeds": {}}
    stamp = json.loads(pointer.read_text())["snapshot"]
    if not re.fullmatch(r"\d{8}T\d{12}Z", stamp):
        raise ValueError("Invalid news snapshot pointer")
    path = parent / stamp / "news.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def refresh(root=PROJECT_ROOT, now=None, get=requests.get):
    now = now or datetime.now(timezone.utc)
    settings = tomllib.loads((root / "config/news.toml").read_text())
    _, previous = load_news(root)
    articles = {r["version"]: r for r in previous["articles"]}
    statuses, successes = {}, 0
    for feed in settings["feeds"]:
        try:
            with get(feed["url"], timeout=settings["timeout_seconds"], stream=True) as response:
                response.raise_for_status()
                content = bytearray()
                for chunk in response.iter_content(65536):
                    content.extend(chunk)
                    if len(content) > 2_000_000:
                        raise ValueError("Feed exceeds size limit")
            parsed, info = parse_feed(bytes(content), feed, now)
            for article in parsed:
                # Retain when we FIRST observed a version; repeated fetches don't rewrite history.
                articles.setdefault(article["version"], article)
            statuses[feed["id"]] = info | {"status": "ok", "checked_at": now.isoformat()}
            successes += 1
        except (requests.RequestException, ValueError, ET.ParseError) as exc:
            statuses[feed["id"]] = {"status": "failed", "checked_at": now.isoformat(), "error": str(exc)}
        print(feed["name"] + ": " + statuses[feed["id"]]["status"], flush=True)
    if not successes:
        raise ValueError("Both news feeds failed; previous snapshot remains unchanged")
    # Keep a bounded active archive. Older immutable snapshots remain available for audit.
    articles = [r for r in articles.values() if (now - datetime.fromisoformat(r["published_at"])).days <= 30]
    parent = root / "artifacts/task5/news"
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / now.strftime("%Y%m%dT%H%M%S%fZ")
    with pending_run(parent) as temporary:
        staging = temporary / "result"
        staging.mkdir()
        save(staging / "news.json", {"created_at": now.isoformat(), "feeds": statuses, "articles": articles})
        publish_run(staging, output)
    save(parent / "latest.json", {"snapshot": output.name})
    print(f"Saved {len(articles)} article versions: {output}")
    return output


if __name__ == "__main__":
    try:
        refresh()
    except ValueError as exc:
        raise SystemExit(str(exc))
