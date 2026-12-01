"""Shared scoring-risk panel tied to the player's saved forecast."""

import streamlit as st
from fantasy_football.modeling import risk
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


def render(entry, prediction):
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
