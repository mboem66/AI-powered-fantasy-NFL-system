"""Experimental scoring probabilities from position/projection residual pools."""

import hashlib
import json
import math
from pathlib import Path
import tomllib

import numpy as np

from fantasy_football.config import PROJECT_ROOT
from fantasy_football.recommendations.uncertainty import residual_pool

NOTE = ("Experimental historical-error estimates for eligible players, not probabilities of playing. "
        "Relative boom/bust rates do not identify the best starter: compare shared scoring targets too. "
        "2024 supplied development errors; 2025 evaluation is retrospective. "
        "Weekly refitting can change the error distribution, so individual probabilities are not guaranteed.")


def settings(root=PROJECT_ROOT):
    value = tomllib.loads((root / "config/risk.toml").read_text())
    for key in ("relative_margin", "minimum_margin_ppr"):
        if not math.isfinite(value[key]) or value[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    targets = value["scoring_targets"]
    if not targets or len(set(targets)) != len(targets) or any(
            not isinstance(t, int) or isinstance(t, bool) or t <= 0 for t in targets):
        raise ValueError("Scoring targets must be unique positive integers")
    return value


def thresholds(prediction, options):
    if not math.isfinite(prediction):
        raise ValueError("Risk requires a finite projection")
    margin = max(options["minimum_margin_ppr"], options["relative_margin"] * abs(prediction))
    # Compare PPR scores at hundredth-point precision; equality belongs to normal.
    return {"bust_below": round(prediction - margin, 2),
            "boom_above": round(prediction + margin, 2)}


def events(scores, prediction, options):
    scores = np.round(np.asarray(scores, dtype=float), 2)
    bounds = thresholds(prediction, options)
    bust, boom = scores < bounds["bust_below"], scores > bounds["boom_above"]
    return {"bust": bust, "normal": ~(bust | boom), "boom": boom,
            **{f"at_least_{t}": scores >= t for t in options["scoring_targets"]}}


def estimate(model, position, prediction):
    if position not in {"QB", "RB", "WR", "TE"}:
        raise ValueError("Risk supports QB, RB, WR, and TE only")
    bounds = thresholds(prediction, model["settings"])
    residuals = residual_pool(model["calibration"], position, prediction)
    if not residuals.size or not np.isfinite(residuals).all():
        raise ValueError("Risk residual pool is empty or nonfinite")
    # Negative fantasy scores are possible; do not clip the simulated outcomes.
    probabilities = {key: float(value.mean()) for key, value in
                     events(prediction + residuals, prediction, model["settings"]).items()}
    return bounds | {"probabilities": probabilities, "residual_count": len(residuals)}


def sentences(result):
    """Verified wording lets Qwen prioritize risk without inventing a percentage."""
    p = result["probabilities"]
    relative = (f"Experimental scoring estimates put bust risk below {result['bust_below']:.2f} PPR at {p['bust']:.1%}, "
                f"normal production at {p['normal']:.1%}, and boom upside above {result['boom_above']:.2f} PPR at {p['boom']:.1%}, "
                "conditional on the eligible player population, not a chance of playing.")
    targets = ", ".join(f"{key.removeprefix('at_least_')}+ PPR at {value:.1%}"
                        for key, value in p.items() if key.startswith("at_least_"))
    return [relative, "Experimental shared-target scoring estimates put " + targets +
            ", conditional on the eligible player population, not a chance of playing."]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(root, selection_run, required=True):
    """Never attach calibration from another LSTM selection or changed settings."""
    paths = sorted((root / "artifacts/task6/models").glob("[0-9]*/model.json"), reverse=True)
    for path in paths:
        model = json.loads(path.read_text(encoding="utf-8"))
        if model["source_run"] == Path(selection_run).name:
            if model["settings"] != settings(root):
                raise ValueError("Risk settings changed; rerun fantasy_football.modeling.train_risk")
            for relative, expected in model["source_hashes"].items():
                if sha256(root / relative) != expected:
                    raise ValueError("Risk source files changed; rebuild risk estimates")
            return path, model
    if required:
        raise ValueError("No matching risk model; run fantasy_football.modeling.train_risk for this LSTM selection")
    return None, None
