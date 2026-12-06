"""Shared scoring-risk panel tied to the player's saved forecast."""

import json

import streamlit as st
from fantasy_football.config import PROJECT_ROOT
from fantasy_football.modeling import risk, intervals
from fantasy_football.web import player_data
from fantasy_football.web.presentation import display_table


def scoring_bar(estimate, projection):
    """Place thresholds on a PPR scale, separate from the probability estimates."""
    low, high = estimate["bust_below"], estimate["boom_above"]
    span = high - low
    start, end = low - .75 * span, high + .75 * span
    marker = 100 * (projection - start) / (end - start)
    st.html(f'''<style>
    .ff-risk-scale {{padding:36px 0 30px;margin:10px 0 4px;color:var(--ff-text)}}
    .ff-risk-track {{position:relative;display:flex;height:38px;border-radius:9px;
        font-size:13px;font-weight:700;color:#fff}}
    .ff-risk-band {{display:flex;align-items:center;justify-content:center}}
    .ff-risk-boundary {{position:absolute;top:38px;height:10px;border-left:2px solid var(--ff-text)}}
    .ff-risk-boundary span {{position:absolute;top:13px;transform:translateX(-50%);
        white-space:nowrap;color:var(--ff-text);font-size:12px}}
    .ff-risk-marker {{position:absolute;top:-30px;transform:translateX(-50%);
        font-size:12px;white-space:nowrap;color:var(--ff-text)}}
    .ff-risk-marker:after {{content:"";position:absolute;left:50%;top:21px;
        border-left:5px solid transparent;border-right:5px solid transparent;border-top:6px solid var(--ff-text);transform:translateX(-50%)}}
    </style><div class="ff-risk-scale" role="img" aria-label="Scoring ranges: bust below {low:.2f} PPR, normal from {low:.2f} to {high:.2f}, boom above {high:.2f}. Projection {projection:.2f} PPR.">
    <div class="ff-risk-track">
    <div class="ff-risk-band" style="width:30%;background:#a94352;border-radius:9px 0 0 9px">Bust</div>
    <div class="ff-risk-band" style="width:40%;background:#45658b">Normal</div>
    <div class="ff-risk-band" style="width:30%;background:#197760;border-radius:0 9px 9px 0">Boom</div>
    <div class="ff-risk-marker" style="left:{marker:.3f}%">Projected {projection:.2f} PPR</div>
    <div class="ff-risk-boundary" style="left:30%"><span>{low:.2f} PPR</span></div>
    <div class="ff-risk-boundary" style="left:70%"><span>{high:.2f} PPR</span></div>
    </div></div>''')
    st.caption("Scoring ranges, not probability widths. Bust extends below the bar; boom extends above it. Exact thresholds count as normal.")


def calibrated_range(entry, prediction):
    """Keep the target coverage distinct from observed historical coverage."""
    if prediction.get("prediction_method") != "lstm":
        return
    try:
        summary = json.loads((entry["folder"] / "summary.json").read_text())
        path, model = intervals.load(PROJECT_ROOT, summary["selection_run"])
        if model is None or entry["season"] <= model["calibration_season"]:
            return
        bounds = intervals.estimate(model, prediction["position"], prediction["predicted_ppr_points"])
        st.subheader("Prediction uncertainty")
        st.metric("80% target prediction interval", f"{bounds['lower']:.1f} to {bounds['upper']:.1f} PPR")
        st.caption("A calibrated scoring range, not confidence in the exact projection. Wider ranges mean more scoring uncertainty.")
        with st.expander("How this range was checked"):
            st.write(f"Calibrated on {bounds['calibration_records']:,} out-of-sample 2025 player-games. Group: {bounds['calibration_group']}.")
            for report_path in sorted((PROJECT_ROOT / "artifacts/task6/interval_evaluations").glob("[0-9]*/evaluation.json"), reverse=True):
                report = json.loads(report_path.read_text())
                if report["calibration_sha256"] != risk.sha256(path):
                    continue
                display_table([{"Evaluation": r["scope"].title(), "Group": r["group"], "Player-games": r["records"],
                                "Observed coverage": f"{r['coverage']:.1%}", "Mean width (PPR)": round(r["mean_width"], 2)}
                               for r in report["metrics"] if r["method"] == "calibrated" and r["group"] in
                               ("overall", prediction["position"], "projection_" + intervals.projection_band(prediction["predicted_ppr_points"]))])
                st.caption(f"Evaluation saved {report['created_at_utc'][:10]}. Prospective scored records: {report['prospective_records']}.")
                break
            st.caption("Historical forecasts can display this newly calibrated range, but it was not necessarily available before their games.")
            st.caption(intervals.NOTE)
    except (ValueError, OSError, KeyError) as exc:
        st.warning(f"Calibrated range unavailable: {exc}")


def render(entry, prediction):
    calibrated_range(entry, prediction)
    st.subheader("Scoring risk")
    try:
        path, model = player_data.risk_model(entry)
        if model:
            estimate = risk.estimate(model, prediction["position"], prediction["predicted_ppr_points"])
            scoring_bar(estimate, prediction["predicted_ppr_points"])
            columns = st.columns(3)
            for column, event in zip(columns, ("bust", "normal", "boom")):
                column.metric(event.title() + " estimate", f"{estimate['probabilities'][event]:.1%}")
            st.caption(f"Bust: below {estimate['bust_below']:.2f} PPR · Normal: inclusive between thresholds · Boom: above {estimate['boom_above']:.2f} PPR")
            display_table([{"Scoring target": key.removeprefix("at_least_") + "+ PPR", "Estimated chance": f"{value:.1%}"}
                           for key, value in estimate["probabilities"].items() if key.startswith("at_least_")])
            st.caption(risk.NOTE)
        else:
            st.info("No matching Task 6 risk model is saved.")
    except (ValueError, OSError) as exc:
        st.warning(str(exc))
