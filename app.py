"""
Streamlit front end for the migraine model in heor_model.py.
All the actual math lives over there; this file is just sliders and charts.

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

st.set_page_config(page_title="Migraine cost-effectiveness model", layout="wide")
st.title("Is a CGRP migraine preventive worth the price?")
st.caption(
    "I built this to see how cost-effectiveness models work. It compares a "
    "CGRP preventive to a standard oral one using a Markov model with "
    "monthly cycles. The default numbers are illustrative, roughly in line "
    "with published migraine HEOR papers, so play with the sliders and see "
    "what actually moves the ICER. Aanya Chakraborty, UC Berkeley."
)

# Sidebar: everything the user can change. The model reruns on every move.
with st.sidebar:
    st.header("CGRP preventive")
    drug_cost = st.slider("Drug cost per year ($)", 0, 20_000,
                          int(TREATMENT.annual_drug_cost), 100)
    resp_t = st.slider("Response rate", 0.05, 0.90,
                       TREATMENT.response_prob, 0.01)
    disc_t = st.slider("Chance of stopping each month", 0.0, 0.10,
                       TREATMENT.monthly_discontinuation, 0.005)
    st.header("Standard oral preventive")
    resp_c = st.slider("Response rate", 0.05, 0.90,
                       COMPARATOR.response_prob, 0.01)
    st.header("Settings")
    horizon = st.slider("Time horizon (years)", 1, 10, 5)
    wtp = st.select_slider("Willingness to pay ($ per QALY)",
                           [50_000, 100_000, 150_000, 200_000], 100_000)
    util_r = st.slider("Utility if responding", 0.50, 1.00,
                       DEFAULTS.utility_responder, 0.01)
    util_nr = st.slider("Utility if not responding", 0.40, 0.95,
                        DEFAULTS.utility_nonresponder, 0.01)

treatment = replace(TREATMENT, annual_drug_cost=float(drug_cost),
                    response_prob=resp_t, monthly_discontinuation=disc_t)
comparator = replace(COMPARATOR, response_prob=resp_c)
params = replace(DEFAULTS, horizon_years=float(horizon),
                 wtp_threshold=float(wtp), utility_responder=util_r,
                 utility_nonresponder=util_nr)
result = compare(treatment, comparator, params)

# Tabs: headline results, sensitivity analyses, and the fine print.
tab_model, tab_sens, tab_methods = st.tabs(
    ["Results", "Sensitivity analysis", "Methods and assumptions"]
)

with tab_model:
    cols = st.columns(4)
    cols[0].metric("Extra cost", f"${result['incremental_cost']:,.0f}")
    cols[1].metric("Extra QALYs", f"{result['incremental_qaly']:.3f}")
    icer = result["icer"]
    cols[2].metric("ICER", "—" if icer != icer else f"${icer:,.0f} per QALY")
    cols[3].metric("Net monetary benefit",
                   f"${result['net_monetary_benefit']:,.0f}")
    st.subheader(result["verdict"])
    price = threshold_price(treatment, comparator, params)
    st.write(
        f"At a ${wtp:,} per QALY threshold, the price would need to be about "
        f"**${price:,.0f} a year** for this to count as cost-effective. "
        f"It's currently set to ${drug_cost:,}. Treating 1,000 patients "
        f"would add **${result['budget_impact_per_1000']:,.0f}** over "
        f"{horizon} years, not discounted."
    )

    summary = {
        "Arm": [result["comparator"]["arm"], result["treatment"]["arm"]],
        "Total cost": [result["comparator"]["total_cost"],
                           result["treatment"]["total_cost"]],
        "Total QALYs": [result["comparator"]["total_qaly"],
                        result["treatment"]["total_qaly"]],
    }
    st.dataframe(summary, hide_index=True)

    trace = result["treatment"]["trace"]
    fig = px.area(trace, x="month", y=STATES,
                  title="Where patients on the CGRP drug end up over time",
                  labels={"value": "Share of patients", "month": "Month"})
    st.plotly_chart(fig, use_container_width=True)

with tab_sens:
    st.subheader("Tornado chart")
    st.caption(
        "Each bar shows what happens to the ICER when one input moves up or "
        "down by 20% (utilities move by 0.05 instead). Longer bar means that "
        "input matters more."
    )
    tornado = one_way_sensitivity(treatment, comparator, params)
    fig = go.Figure()
    fig.add_bar(y=tornado["parameter"], x=tornado["icer_high"] - tornado["icer_low"],
                base=tornado["icer_low"], orientation="h")
    fig.add_vline(x=wtp, line_dash="dash", annotation_text="willingness-to-pay threshold")
    fig.update_layout(xaxis_title="ICER ($ per QALY)", yaxis_title="",
                      yaxis={"categoryorder": "array",
                             "categoryarray": list(tornado["parameter"])[::-1]})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Probabilistic sensitivity analysis (PSA)")
    st.caption(
        "Instead of trusting the default inputs, this samples them from "
        "distributions and reruns the model a few hundred times. Each dot "
        "below is one run."
    )
    n = st.select_slider("Number of simulations", [200, 500, 1000], 500)
    if st.button("Run PSA"):
        psa = probabilistic_sensitivity(treatment, comparator, params, n_sims=n)
        pct = psa["cost_effective_100k"].mean() * 100 if wtp == 100_000 else None
        fig = px.scatter(psa, x="incremental_qaly", y="incremental_cost",
                         title="Cost-effectiveness plane (one dot per simulation)",
                         labels={"incremental_qaly": "Extra QALYs",
                                 "incremental_cost": "Extra cost ($)"})
        fig.add_hline(y=0, line_dash="dot")
        fig.add_vline(x=0, line_dash="dot")
        st.plotly_chart(fig, use_container_width=True)
        curve = ceac(psa)
        fig = px.line(curve, x="wtp_threshold", y="prob_cost_effective",
                      title="Chance it's cost-effective, by threshold (CEAC)",
                      labels={"wtp_threshold": "Willingness to pay ($ per QALY)",
                              "prob_cost_effective": "Share of runs cost-effective"})
        st.plotly_chart(fig, use_container_width=True)
        if pct is not None:
            st.write(f"It came out cost-effective at $100,000 per QALY in **{pct:.0f}%** of runs.")

with tab_methods:
    st.markdown(
        """
### How the model is set up
- Cohort Markov model, monthly cycles, half-cycle correction
- Four states: Responder (at least 50% fewer migraine days), Non-responder,
  Discontinued, Dead
- US payer perspective, so only medical costs count. Costs and QALYs are
  discounted at 3% a year.
- Outputs: ICER, net monetary benefit, threshold price, and budget impact
  per 1,000 patients

### Assumptions worth knowing about
1. Response is decided at the start. Nobody responds late, which isn't
   quite real. Adding a stopping rule at month 3, where non-responders come
   off the drug, would improve the ICER.
2. Once someone discontinues, they only get acute treatment. No switching
   to a different preventive, even though in real life people switch.
3. No missed-work or productivity costs. Migraine knocks out a lot of
   workdays, so counting those would help the treatment's case.
4. The numbers are illustrative. I picked values in the range published
   CGRP analyses report (ICER's reports, mainly), but they don't describe
   any specific drug. Using sourced trial or label values is the next step.

### What actually drives the answer
Response rate and responder utility, then price. The savings from fewer ER
visits and less acute medication barely register. So the case for these
drugs is mostly quality of life, not cost offsets, which matches what the
published migraine literature finds too.
"""
    )
