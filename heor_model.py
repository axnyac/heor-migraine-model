"""
HEOR cost-effectiveness model: CGRP-targeted preventive vs. standard oral
preventive for episodic migraine.

Model type
----------
Cohort Markov model, monthly cycles, 4 health states:

    Responder       >=50% reduction in monthly migraine days (MMD), on therapy
    Non-responder   <50% reduction, still on therapy
    Discontinued    off preventive therapy (acute treatment only)
    Dead            absorbing (background mortality)

Patients enter split between Responder / Non-responder according to each
arm's response probability. Each month, patients on therapy may discontinue,
responders may lose response, and everyone faces a small background
mortality risk. Costs and QALYs are discounted at 3%/year (US reference
case convention) with half-cycle correction.

All default parameters are ILLUSTRATIVE, chosen to be in the range reported
in the published migraine HEOR literature (e.g. ICER's CGRP inhibitor
reports) so the model behaves realistically. They are not estimates for any
specific branded product. Every parameter is exposed so a reviewer can
replace it with a sourced value -- that is the point of the exercise.

Author: Aanya Chakraborty (UC Berkeley) -- portfolio project.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

STATES = ["Responder", "Non-responder", "Discontinued", "Dead"]


@dataclass(frozen=True)
class ArmParams:
    """Parameters for one treatment arm."""

    name: str
    annual_drug_cost: float        # acquisition cost while on therapy
    response_prob: float           # P(>=50% MMD reduction) at entry
    monthly_discontinuation: float # hazard of stopping therapy, per month
    monthly_loss_of_response: float  # responder -> non-responder, per month


@dataclass(frozen=True)
class ModelParams:
    """Shared (arm-independent) parameters."""

    horizon_years: float = 5.0
    discount_rate_annual: float = 0.03
    # Utilities (0-1) by state
    utility_responder: float = 0.86
    utility_nonresponder: float = 0.71
    utility_discontinued: float = 0.69
    # Monthly non-drug healthcare cost by state (acute meds, ED/urgent care,
    # outpatient visits). Responders use less acute care -> cost offset.
    monthly_care_cost_responder: float = 70.0
    monthly_care_cost_nonresponder: float = 190.0
    monthly_care_cost_discontinued: float = 210.0
    # Adverse-event burden while on therapy (utility decrement + monthly cost)
    ae_utility_decrement: float = 0.005
    ae_monthly_cost: float = 15.0
    # Background mortality, per month (~0.1%/yr, young/middle-aged cohort)
    monthly_mortality: float = 0.00008
    # Willingness-to-pay threshold for net monetary benefit
    wtp_threshold: float = 100_000.0


# Default arms: illustrative CGRP-like therapy vs. generic oral preventive.
TREATMENT = ArmParams(
    name="CGRP-targeted preventive",
    annual_drug_cost=7_200.0,
    response_prob=0.45,
    monthly_discontinuation=0.020,
    monthly_loss_of_response=0.005,
)
COMPARATOR = ArmParams(
    name="Standard oral preventive",
    annual_drug_cost=600.0,
    response_prob=0.25,
    monthly_discontinuation=0.035,
    monthly_loss_of_response=0.008,
)
DEFAULTS = ModelParams()


def transition_matrix(arm: ArmParams, p: ModelParams) -> np.ndarray:
    """Monthly transition matrix, rows = from-state, cols = to-state."""
    d = arm.monthly_discontinuation
    lor = arm.monthly_loss_of_response
    m = p.monthly_mortality
    # Responder: stay / lose response / discontinue / die
    # Non-responder: stay / discontinue / die (no late response in base case)
    # Discontinued: stay / die. Dead: absorbing.
    return np.array(
        [
            [1 - lor - d - m, lor, d, m],
            [0.0, 1 - d - m, d, m],
            [0.0, 0.0, 1 - m, m],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def run_arm(arm: ArmParams, p: ModelParams = DEFAULTS) -> dict:
    """Run one arm; return discounted totals and the cohort trace."""
    cycles = int(round(p.horizon_years * 12))
    P = transition_matrix(arm, p)
    cohort = np.array([arm.response_prob, 1 - arm.response_prob, 0.0, 0.0])

    utilities = np.array(
        [p.utility_responder, p.utility_nonresponder, p.utility_discontinued, 0.0]
    )
    care_costs = np.array(
        [
            p.monthly_care_cost_responder,
            p.monthly_care_cost_nonresponder,
            p.monthly_care_cost_discontinued,
            0.0,
        ]
    )
    on_therapy = np.array([1.0, 1.0, 0.0, 0.0])
    monthly_drug_cost = arm.annual_drug_cost / 12.0

    trace, total_cost, total_qaly, undisc_cost = [], 0.0, 0.0, 0.0
    for t in range(cycles):
        nxt = cohort @ P
        # Half-cycle correction: average occupancy over the cycle.
        occupancy = 0.5 * (cohort + nxt)
        discount = (1 + p.discount_rate_annual) ** (-(t + 0.5) / 12.0)

        cycle_cost = float(
            occupancy @ care_costs
            + occupancy @ on_therapy * (monthly_drug_cost + p.ae_monthly_cost)
        )
        cycle_qaly = float(
            (occupancy @ utilities - occupancy @ on_therapy * p.ae_utility_decrement)
            / 12.0
        )
        total_cost += cycle_cost * discount
        total_qaly += cycle_qaly * discount
        undisc_cost += cycle_cost
        trace.append(
            {"month": t + 1, **dict(zip(STATES, cohort)),
             "cycle_cost": cycle_cost, "cycle_qaly": cycle_qaly}
        )
        cohort = nxt

    return {
        "arm": arm.name,
        "total_cost": total_cost,
        "total_qaly": total_qaly,
        "undiscounted_cost": undisc_cost,
        "trace": pd.DataFrame(trace),
    }


def compare(
    treatment: ArmParams = TREATMENT,
    comparator: ArmParams = COMPARATOR,
    p: ModelParams = DEFAULTS,
) -> dict:
    """Incremental analysis: ICER, net monetary benefit, dominance check."""
    t, c = run_arm(treatment, p), run_arm(comparator, p)
    d_cost = t["total_cost"] - c["total_cost"]
    d_qaly = t["total_qaly"] - c["total_qaly"]
    if d_qaly > 0 and d_cost < 0:
        verdict, icer = "Dominant (cheaper and more effective)", float("nan")
    elif d_qaly < 0 and d_cost > 0:
        verdict, icer = "Dominated (costlier and less effective)", float("nan")
    elif abs(d_qaly) < 1e-9:
        verdict, icer = "No QALY difference", float("inf")
    else:
        icer = d_cost / d_qaly
        verdict = (
            f"Cost-effective at ${p.wtp_threshold:,.0f}/QALY"
            if icer <= p.wtp_threshold
            else f"Not cost-effective at ${p.wtp_threshold:,.0f}/QALY"
        )
    return {
        "treatment": t,
        "comparator": c,
        "incremental_cost": d_cost,
        "incremental_qaly": d_qaly,
        "icer": icer,
        "net_monetary_benefit": p.wtp_threshold * d_qaly - d_cost,
        "verdict": verdict,
        # Budget impact of treating 1,000 patients, undiscounted
        "budget_impact_per_1000": 1000 * (t["undiscounted_cost"] - c["undiscounted_cost"]),
    }


def one_way_sensitivity(
    treatment: ArmParams = TREATMENT,
    comparator: ArmParams = COMPARATOR,
    p: ModelParams = DEFAULTS,
    swing: float = 0.20,
) -> pd.DataFrame:
    """Tornado data: ICER when each parameter moves +/- `swing` (relative).

    Probabilities/utilities are clipped to [0, 1]. Sorted by ICER range so
    the biggest driver sits on top of the tornado chart.
    """
    specs = [
        ("Treatment drug cost", "arm_t", "annual_drug_cost"),
        ("Treatment response prob.", "arm_t", "response_prob"),
        ("Comparator response prob.", "arm_c", "response_prob"),
        ("Treatment discontinuation", "arm_t", "monthly_discontinuation"),
        ("Responder utility", "model", "utility_responder"),
        ("Non-responder utility", "model", "utility_nonresponder"),
        ("Non-responder care cost", "model", "monthly_care_cost_nonresponder"),
        ("Discount rate", "model", "discount_rate_annual"),
    ]
    rows = []
    for label, where, field in specs:
        base = {"arm_t": treatment, "arm_c": comparator, "model": p}[where]
        value = getattr(base, field)
        icers = []
        for factor in (1 - swing, 1 + swing):
            # Utilities move +/-0.05 absolute (a relative swing would push
            # responder utility below non-responder utility, which is not a
            # meaningful scenario); everything else moves relatively.
            if field.startswith("utility"):
                varied = value + (0.05 if factor > 1 else -0.05)
            else:
                varied = value * factor
            if field.startswith(("response_prob", "utility")):
                varied = min(max(varied, 0.0), 1.0)
            changed = replace(base, **{field: varied})
            args = {
                "arm_t": (changed, comparator, p),
                "arm_c": (treatment, changed, p),
                "model": (treatment, comparator, changed),
            }[where]
            icers.append(compare(*args)["icer"])
        rows.append(
            {"parameter": label, "icer_low": min(icers), "icer_high": max(icers),
             "range": abs(icers[1] - icers[0])}
        )
    return pd.DataFrame(rows).sort_values("range", ascending=False).reset_index(drop=True)


def _beta(rng, mean, sd, size):
    var = sd**2
    alpha = mean * (mean * (1 - mean) / var - 1)
    beta = (1 - mean) * (mean * (1 - mean) / var - 1)
    return rng.beta(alpha, beta, size)


def probabilistic_sensitivity(
    treatment: ArmParams = TREATMENT,
    comparator: ArmParams = COMPARATOR,
    p: ModelParams = DEFAULTS,
    n_sims: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Monte Carlo PSA: sample parameters, return incremental cost/QALY pairs.

    Distributions (standard HEOR practice): beta for probabilities and
    utilities, gamma for costs (CV = 0.25).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_sims):
        t = replace(
            treatment,
            annual_drug_cost=float(rng.gamma(16, treatment.annual_drug_cost / 16)),
            response_prob=float(_beta(rng, treatment.response_prob, 0.05, 1)[0]),
            monthly_discontinuation=float(
                _beta(rng, treatment.monthly_discontinuation, 0.008, 1)[0]
            ),
        )
        c = replace(
            comparator,
            response_prob=float(_beta(rng, comparator.response_prob, 0.05, 1)[0]),
            monthly_discontinuation=float(
                _beta(rng, comparator.monthly_discontinuation, 0.010, 1)[0]
            ),
        )
        pp = replace(
            p,
            utility_responder=float(_beta(rng, p.utility_responder, 0.03, 1)[0]),
            utility_nonresponder=float(_beta(rng, p.utility_nonresponder, 0.04, 1)[0]),
            monthly_care_cost_nonresponder=float(
                rng.gamma(16, p.monthly_care_cost_nonresponder / 16)
            ),
        )
        result = compare(t, c, pp)
        rows.append(
            {
                "incremental_cost": result["incremental_cost"],
                "incremental_qaly": result["incremental_qaly"],
                "cost_effective_100k": result["net_monetary_benefit"] > 0,
            }
        )
    return pd.DataFrame(rows)


def threshold_price(
    treatment: ArmParams = TREATMENT,
    comparator: ArmParams = COMPARATOR,
    p: ModelParams = DEFAULTS,
    wtp: float | None = None,
) -> float:
    """Annual drug price at which the ICER exactly hits the WTP threshold.

    Solved by bisection -- the classic HEOR/market-access question:
    "what price makes this cost-effective?"
    """
    wtp = p.wtp_threshold if wtp is None else wtp
    lo, hi = 0.0, 200_000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        icer = compare(replace(treatment, annual_drug_cost=mid), comparator, p)["icer"]
        if icer != icer or icer > wtp:  # NaN (dominated) counts as too expensive
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def ceac(psa: pd.DataFrame, thresholds=None) -> pd.DataFrame:
    """Cost-effectiveness acceptability curve from PSA draws."""
    if thresholds is None:
        thresholds = np.arange(0, 200_001, 10_000)
    return pd.DataFrame(
        {
            "wtp_threshold": thresholds,
            "prob_cost_effective": [
                float((w * psa["incremental_qaly"] - psa["incremental_cost"] > 0).mean())
                for w in thresholds
            ],
        }
    )


if __name__ == "__main__":
    r = compare()
    for arm in (r["comparator"], r["treatment"]):
        print(f"{arm['arm']:<28} cost ${arm['total_cost']:>10,.0f}   "
              f"QALYs {arm['total_qaly']:.3f}")
    print(f"\nIncremental cost  ${r['incremental_cost']:,.0f}")
    print(f"Incremental QALY  {r['incremental_qaly']:.3f}")
    print(f"ICER              ${r['icer']:,.0f} / QALY")
    print(f"Verdict           {r['verdict']}")
    print(f"Budget impact     ${r['budget_impact_per_1000']:,.0f} per 1,000 patients "
          f"over {DEFAULTS.horizon_years:.0f} years (undiscounted)")
