"""Shared scoring-risk panel tied to the player's saved forecast."""

import streamlit as st
from fantasy_football.modeling import risk
from fantasy_football.web import player_data
from fantasy_football.web.presentation import display_table


def render(entry, prediction):
    st.subheader("Scoring risk")
    try:
        path, model = player_data.risk_model(entry)
        if model:
            estimate = risk.estimate(model, prediction["position"], prediction["predicted_ppr_points"])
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
