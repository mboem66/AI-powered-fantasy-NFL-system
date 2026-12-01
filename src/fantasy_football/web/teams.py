"""Local named teams with validated slots and atomic, revision-checked saves."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import RLock
from uuid import uuid4

from fantasy_football.config import PROJECT_ROOT

LOCK = RLock()
POSITIONS = {"QB", "RB", "WR", "TE"}


def slots(extra_flex=False):
    starters = ["QB1", "RB1", "RB2", "WR1", "WR2", "TE1", "FLEX1"]
    return starters + (["FLEX2"] if extra_flex else []) + [f"BENCH{i}" for i in range(1, 7)]


def eligible(position, slot):
    return position in POSITIONS and (slot.startswith("BENCH") or
        (slot.startswith("FLEX") and position in {"RB", "WR", "TE"}) or slot.startswith(position))


def validate(team):
    name = team["name"].strip()
    if not name or len(name) > 60:
        raise ValueError("Use a team name between 1 and 60 characters")
    roster = team["roster"]
    ids = [p["player_id"] for p in roster]
    if len(ids) != len(set(ids)) or any(not p or not isinstance(p, str) for p in ids):
        raise ValueError("Roster must contain unique player IDs")
    if any(p["position"] not in POSITIONS for p in roster):
        raise ValueError("Only QB, RB, WR, and TE are supported")
    assignments = team["assignments"]
    if set(assignments) != set(slots(team["extra_flex"])):
        raise ValueError("Lineup slots do not match the team settings")
    used = [p for p in assignments.values() if p is not None]
    if len(used) != len(set(used)):
        raise ValueError("A player can occupy only one starting or bench slot")
    positions = {p["player_id"]: p["position"] for p in roster}
    for slot, identity in assignments.items():
        if identity is not None and (identity not in positions or not eligible(positions[identity], slot)):
            raise ValueError(f"Player is not eligible for {slot}")


def team_path(identity, root=PROJECT_ROOT):
    if not re.fullmatch(r"[a-f0-9]{32}", identity):
        raise ValueError("Invalid team ID")
    return root / "local/web/teams" / f"{identity}.json"


def list_teams(root=PROJECT_ROOT):
    teams, warnings = [], []
    for path in sorted((root / "local/web/teams").glob("*.json")):
        try:
            team = json.loads(path.read_text(encoding="utf-8"))
            validate(team)
            if path != team_path(team["id"], root):
                raise ValueError("Team identity does not match file")
            teams.append(team)
        except (ValueError, KeyError, OSError) as exc:
            warnings.append(f"Could not load {path.name}: {exc}")
    return sorted(teams, key=lambda t: t["name"].casefold()), warnings


def persist(team, expected_revision, root=PROJECT_ROOT):
    validate(team)
    path = team_path(team["id"], root)
    # Multiple browser tabs share this process; stale edits must not overwrite a save.
    with LOCK:
        existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        revision = existing["revision"] if existing else 0
        if revision != expected_revision:
            raise ValueError("This team changed in another tab. Reload before saving again.")
        saved = team | {"name": team["name"].strip(), "revision": revision + 1,
                        "updated_at": datetime.now(timezone.utc).isoformat()}
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as handle:
            json.dump(saved, handle, indent=2)
            temporary = Path(handle.name)
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return saved


def create(name, extra_flex=False, root=PROJECT_ROOT):
    return persist({"id": uuid4().hex, "name": name, "extra_flex": extra_flex,
                    "roster": [], "assignments": dict.fromkeys(slots(extra_flex))}, 0, root)


def configure(team, name, extra_flex):
    # Removing FLEX2 leaves its player on the roster, visibly unassigned.
    return team | {"name": name, "extra_flex": extra_flex,
                   "assignments": {slot: team["assignments"].get(slot) for slot in slots(extra_flex)}}


def add_player(team, player):
    if any(p["player_id"] == player["player_id"] for p in team["roster"]):
        raise ValueError("That player is already on this team")
    return team | {"roster": team["roster"] + [player]}


def remove_players(team, identities):
    return team | {"roster": [p for p in team["roster"] if p["player_id"] not in identities],
                   "assignments": {s: None if p in identities else p for s, p in team["assignments"].items()}}
