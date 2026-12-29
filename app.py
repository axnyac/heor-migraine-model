"""
Streamlit UI for the migraine HEOR cost-effectiveness model.

Run:  streamlit run app.py
"""

from dataclasses import replace

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from heor_model import (
    COMPARATOR,
    DEFAULTS,
    STATES,
    TREATMENT,
    ceac,
    compare,
    one_way_sensitivity,
    probabilistic_sensitivity,
    threshold_price,
)

st.set_page_config(page_title="Migraine HEOR Model", layout="wide")
st.title("Is a CGRP preventive worth it? A cost-effectiveness model")
st.caption(
    "Cohort Markov model (monthly cycles) of a CGRP-targeted migraine "
    "preventive vs. a standard oral preventive. Parameters are illustrative, "
    "in the range of published migraine HEOR literature -- move the sliders "
    "and watch the ICER respond. Built by Aanya Chakraborty, UC Berkeley."
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Treatment arm")
    drug_cost = st.slider("Annual drug cost ($)", 0, 20_000,
                          int(TREATMENT.annual_drug_cost), 100)
    resp_t = st.slider("Response rate, treatment", 0.05, 0.90,
                       TREATMENT.response_prob, 0.01)
    disc_t = st.slider("Monthly discontinuation, treatment", 0.0, 0.10,
                       TREATMENT.monthly_discontinuation, 0.005)
    st.header("Comparator arm")
    resp_c = st.slider("Response rate, comparator", 0.05, 0.90,
                       COMPARATOR.response_prob, 0.01)
    st.header("Model settings")
    horizon = st.slider("Time horizon (years)", 1, 10, 5)
    wtp = st.select_slider("Willingness-to-pay ($/QALY)",
                           [50_000, 100_000, 150_000, 200_000], 100_000)
    util_r = st.slider("Utility, responder", 0.50, 1.00,
                       DEFAULTS.utility_responder, 0.01)
    util_nr = st.slider("Utility, non-responder", 0.40, 0.95,
                        DEFAULTS.utility_nonresponder, 0.01)

treatment = replace(TREATMENT, annual_drug_cost=float(drug_cost),
                    response_prob=resp_t, monthly_discontinuation=disc_t)
comparator = replace(COMPARATOR, response_prob=resp_c)
params = replace(DEFAULTS, horizon_years=float(horizon),
                 wtp_threshold=float(wtp), utility_responder=util_r,
                 utility_nonresponder=util_nr)
result = compare(treatment, comparator, params)

# ---------------------------------------------------------------- results
tab_model, tab_sens, tab_methods = st.tabs(
    ["Results", "Sensitivity & PSA", "Methods & assumptions"]
)

with tab_model:
    cols = st.columns(4)
    cols[0].metric("Incremental cost", f"${result['incremental_cost']:,.0f}")
    cols[1].metric("Incremental QALYs", f"{result['incremental_qaly']:.3f}")
    icer = result["icer"]
    cols[2].metric("ICER", "—" if icer != icer else f"${icer:,.0f}/QALY")
    cols[3].metric("Net monetary benefit",
                   f"${result['net_monetary_benefit']:,.0f}")
    st.subheader(result["verdict"])
    price = threshold_price(treatment, comparator, params)
    st.write(
        f"**Threshold price:** at a ${wtp:,}/QALY threshold, this therapy "
        f"becomes cost-effective at an annual price of about **${price:,.0f}** "
        f"(vs. ${drug_cost:,} currently set). Budget impact: "
        f"**${result['budget_impact_per_1000']:,.0f}** per 1,000 patients "
        f"over {horizon} years, undiscounted."
    )

    summary = {
        "Arm": [result["comparator"]["arm"], result["treatment"]["arm"]],
        "Total cost ($)": [result["comparator"]["total_cost"],
                           result["treatment"]["total_cost"]],
        "Total QALYs": [result["comparator"]["total_qaly"],
                        result["treatment"]["total_qaly"]],
    }
    st.dataframe(summary, hide_index=True)

    trace = result["treatment"]["trace"]
    fig = px.area(trace, x="month", y=STATES,
                  title="Treatment-arm cohort trace (share of patients per state)",
                  labels={"value": "Share of cohort", "month": "Month"})
    st.plotly_chart(fig, use_container_width=True)

with tab_sens:
    st.subheader("One-way sensitivity (tornado)")
    st.caption("Each parameter varied ±20% (utilities ±0.05), one at a time.")
    tornado = one_way_sensitivity(treatment, comparator, params)
    fig = go.Figure()
    fig.add_bar(y=tornado["parameter"], x=tornado["icer_high"] - tornado["icer_low"],
                base=tornado["icer_low"], orientation="h")
    fig.add_vline(x=wtp, line_dash="dash", annotation_text="WTP threshold")
    fig.update_layout(xaxis_title="ICER ($/QALY)", yaxis_title="",
                      yaxis={"categoryorder": "array",
                             "categoryarray": list(tornado["parameter"])[::-1]})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Probabilistic sensitivity analysis")
    n = st.select_slider("Monte Carlo simulations", [200, 500, 1000], 500)
    if st.button("Run PSA"):
        psa = probabilistic_sensitivity(treatment, comparator, params, n_sims=n)
        pct = psa["cost_effective_100k"].mean() * 100 if wtp == 100_000 else None
        fig = px.scatter(psa, x="incremental_qaly", y="incremental_cost",
                         title="Cost-effectiveness plane (each dot = one simulation)",
                         labels={"incremental_qaly": "Incremental QALYs",
                                 "incremental_cost": "Incremental cost ($)"})
        fig.add_hline(y=0, line_dash="dot")
        fig.add_vline(x=0, line_dash="dot")
        st.plotly_chart(fig, use_container_width=True)
        curve = ceac(psa)
        fig = px.line(curve, x="wtp_threshold", y="prob_cost_effective",
                      title="Cost-effectiveness acceptability curve (CEAC)",
                      labels={"wtp_threshold": "Willingness-to-pay ($/QALY)",
                              "prob_cost_effective": "P(cost-effective)"})
        st.plotly_chart(fig, use_container_width=True)
        if pct is not None:
            st.write(f"Probability cost-effective at $100,000/QALY: **{pct:.0f}%**")

with tab_methods:
    st.markdown(
        """
### Model structure
- **Type:** cohort Markov model, monthly cycles, half-cycle correction
- **States:** Responder (≥50% fewer monthly migraine days) → Non-responder
  → Discontinued → Dead
- **Perspective:** US payer; costs and QALYs discounted at 3%/year
- **Outcomes:** ICER ($/QALY), net monetary benefit, threshold price,
  budget impact per 1,000 patients

### Key assumptions (and why they matter)
1. Response is assessed at entry; non-responders never respond late.
   A stopping rule at month 3 would improve the ICER.
2. Discontinued patients get acute treatment only, with the lowest utility
   and highest non-drug cost -- no switching to another preventive.
3. No productivity / absenteeism costs (payer perspective). A societal
   perspective would favor treatment, since migraine burden falls heavily
   on workdays.
4. Parameters are **illustrative**, calibrated to the range in published
   CGRP HEOR analyses (e.g. ICER reports), not taken from any single
   product's label or trial. Replacing them with sourced values is the
   natural next step.

### What drives the answer?
Response rate and responder utility move the ICER most, then drug price.
Non-drug care-cost offsets barely matter -- the value story is quality of
life, not avoided ED visits. That is the standard finding in migraine HEOR,
and the model reproduces it.
"""
    )
