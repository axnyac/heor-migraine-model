"""
Cost-effectiveness model for migraine prevention: a CGRP-targeted drug
vs. a standard oral preventive.

It's a cohort Markov model with monthly cycles and four states:

    Responder       at least 50% fewer monthly migraine days, on treatment
    Non-responder   less than that, but still on treatment
    Discontinued    stopped the preventive, acute meds only
    Dead            background mortality; once you're here you stay here

People start out as responders or non-responders based on each arm's
response rate. Every month, some people on treatment discontinue, some
responders lose their response, and everyone has a small chance of dying
from unrelated causes. Costs and QALYs get discounted at 3% a year (the
usual US convention) and I use a half-cycle correction.

One important caveat: the default numbers are illustrative. I picked
values in the range that published migraine HEOR papers report (ICER's
CGRP reports especially) so the model behaves sensibly, but they aren't
estimates for any actual branded drug. Everything is a parameter, so it's
easy to swap in sourced values. That was kind of the point of building it.

Aanya Chakraborty, UC Berkeley.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

STATES = ["Responder", "Non-responder", "Discontinued", "Dead"]


@dataclass(frozen=True)
class ArmParams:
    """The inputs that differ between the two treatment arms."""

    name: str
    annual_drug_cost: float        # acquisition cost while on therapy
    response_prob: float           # P(>=50% MMD reduction) at entry
    monthly_discontinuation: float # hazard of stopping therapy, per month
    monthly_loss_of_response: float  # responder -> non-responder, per month


@dataclass(frozen=True)
class ModelParams:
    """Inputs that are the same for both arms."""

    horizon_years: float = 5.0
    discount_rate_annual: float = 0.03
    # Utilities (0-1) by state
    utility_responder: float = 0.86
    utility_nonresponder: float = 0.71
    utility_discontinued: float = 0.69
    # Monthly non-drug healthcare cost by state: acute meds, ER/urgent care,
    # clinic visits. Responders need less of this, which is where the cost
    # offset from treatment comes from (spoiler: it's small).
    monthly_care_cost_responder: float = 70.0
    monthly_care_cost_nonresponder: float = 190.0
    monthly_care_cost_discontinued: float = 210.0
    # Side effects while on treatment: a small utility hit plus a monthly cost
    ae_utility_decrement: float = 0.005
    ae_monthly_cost: float = 15.0
    # Background mortality per month, roughly 0.1% a year. Migraine patients
    # skew young, so this is deliberately low.
    monthly_mortality: float = 0.00008
    # How much a QALY is worth, for net monetary benefit
    wtp_threshold: float = 100_000.0
    # Stopping rule: 0 means off (the base case). If set to, say, 3, then
    # after 3 months on treatment everyone who still hasn't responded is
    # taken off the preventive and moves to Discontinued. This is how a lot
    # of payers actually handle these drugs -- you get a trial period, and
    # coverage continues only if it's working. It applies to both arms, so
    # the comparison stays like-for-like instead of only helping the
    # expensive drug. It's a one-time check, not ongoing: someone who
    # responds at month 3 and loses response later stays on treatment.
    stopping_rule_month: int = 0


# The two arms. Again, illustrative numbers, not a specific product.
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
    """Monthly transition probabilities. Rows are where you start the month,
    columns are where you end it, in STATES order."""
    d = arm.monthly_discontinuation
    lor = arm.monthly_loss_of_response
    m = p.monthly_mortality
    # Responders can lose response, discontinue, or die. Non-responders can
    # discontinue or die, but they never become responders later (that's a
    # simplification, real patients sometimes respond late). Once someone
    # discontinues they stay discontinued, and Dead is absorbing, meaning
    # that row is all zeros except a 1 on the diagonal.
    return np.array(
        [
            [1 - lor - d - m, lor, d, m],
            [0.0, 1 - d - m, d, m],
            [0.0, 0.0, 1 - m, m],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def run_arm(arm: ArmParams, p: ModelParams = DEFAULTS) -> dict:
    """Run one arm through the model. Returns discounted total cost and
    QALYs, plus a month-by-month trace of where the cohort is."""
    if p.stopping_rule_month < 0:
        raise ValueError("stopping_rule_month must be 0 (off) or positive")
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
        # Half-cycle correction. People don't all transition on the first day
        # of the month, so instead of charging a full month of costs based on
        # where people start (or end), I average the start and end of the
        # cycle. Without this the model slightly overcounts time on treatment.
        occupancy = 0.5 * (cohort + nxt)
        # Discounting: a dollar (or a QALY) next year counts for a bit less
        # than one today. The t + 0.5 puts each cycle's costs at mid-month,
        # which matches the half-cycle averaging above.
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
        # Stopping rule check, at the end of the assessment month: anyone
        # still a non-responder comes off the drug before the next cycle,
        # so they pay for the full trial period but not beyond it.
        if p.stopping_rule_month and t + 1 == p.stopping_rule_month:
            cohort[2] += cohort[1]
            cohort[1] = 0.0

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
    """Compare the two arms: extra cost, extra QALYs, the ICER, and a plain
    English verdict. Dominance gets checked first because if treatment is
    cheaper and better (or pricier and worse), the ICER ratio is meaningless
    and I return NaN for it."""
    t, c = run_arm(treatment, p), run_arm(comparator, p)
    d_cost = t["total_cost"] - c["total_cost"]
    d_qaly = t["total_qaly"] - c["total_qaly"]
    if d_qaly > 0 and d_cost < 0:
        verdict, icer = "Cheaper and more effective, easy call", float("nan")
    elif d_qaly < 0 and d_cost > 0:
        verdict, icer = "More expensive and less effective", float("nan")
    elif abs(d_qaly) < 1e-9:
        verdict, icer = "Basically no difference in QALYs", float("inf")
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
        # What treating 1,000 patients does to the budget. Undiscounted on
        # purpose, since budget impact is about actual cash out the door.
        "budget_impact_per_1000": 1000 * (t["undiscounted_cost"] - c["undiscounted_cost"]),
    }


def one_way_sensitivity(
    treatment: ArmParams = TREATMENT,
    comparator: ArmParams = COMPARATOR,
    p: ModelParams = DEFAULTS,
    swing: float = 0.20,
) -> pd.DataFrame:
    """Data for the tornado chart: move each parameter up and down by
    `swing` (20% by default), one at a time, and record the ICER each way.
    Sorted so the parameter that moves the ICER most ends up on top.
    Probabilities and utilities get clipped to [0, 1] so a swing can't
    produce something impossible like a 110% response rate.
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
            # Utilities move by a flat 0.05 instead of 20%. A relative swing
            # on responder utility (0.86) would drag it below non-responder
            # utility, which doesn't make sense as a scenario.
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


# numpy's beta takes shape parameters, not a mean and sd, so this converts.
# Beta is the standard choice for probabilities and utilities because it
# lives on [0, 1], so sampled values can never be impossible.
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
    """Probabilistic sensitivity analysis. Instead of trusting the default
    numbers, sample the uncertain ones from distributions, rerun the model,
    and repeat a few hundred times. Each row of the result is one simulated
    world: how much extra it cost and how many extra QALYs it bought.

    Costs get a gamma distribution (shape 16, so a coefficient of variation
    of 0.25) because costs can't go negative and tend to be right-skewed.
    Probabilities and utilities get beta distributions, see _beta above.
    The seed is fixed so the results are reproducible.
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
    """The annual price where the ICER exactly equals the willingness-to-pay
    threshold. This is the number I actually care about, since it answers
    "okay, so what should this cost?"

    Solved by bisection: try the midpoint price, check whether the ICER is
    above or below the threshold, throw away half the range, repeat. The
    ICER rises smoothly with price, so this converges fast. 60 iterations
    is way more than enough, it just makes the answer exact to the cent.
    """
    wtp = p.wtp_threshold if wtp is None else wtp
    lo, hi = 0.0, 200_000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        icer = compare(replace(treatment, annual_drug_cost=mid), comparator, p)["icer"]
        # NaN means dominated (pricier and worse), which definitely counts
        # as too expensive, so treat it the same as ICER above threshold.
        if icer != icer or icer > wtp:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def ceac(psa: pd.DataFrame, thresholds=None) -> pd.DataFrame:
    """Cost-effectiveness acceptability curve. For each possible
    willingness-to-pay threshold, what share of the PSA simulations came
    out cost-effective? The curve only goes up as the threshold rises,
    since a higher threshold is easier to clear."""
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
    print(f"\nExtra cost        ${r['incremental_cost']:,.0f}")
    print(f"Extra QALYs       {r['incremental_qaly']:.3f}")
    print(f"ICER              ${r['icer']:,.0f} per QALY")
    print(f"Verdict           {r['verdict']}")
    print(f"Budget impact     ${r['budget_impact_per_1000']:,.0f} per 1,000 patients "
          f"over {DEFAULTS.horizon_years:.0f} years (not discounted)")
