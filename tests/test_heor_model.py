"""Test suite for the HEOR model.

Layers, from cheapest to most expensive:
  1. Structural invariants  -- transition rows / cohort trace sum to 1,
     states stay in [0, 1], dead is absorbing and non-decreasing.
  2. Golden values          -- base-case ICER / costs / QALYs pinned so any
     refactor that silently changes results fails loudly.
  3. Economic logic         -- dominance, threshold price, monotonicity
     (higher price -> higher ICER; better response -> lower ICER),
     discounting direction, horizon scaling.
  4. Sensitivity & PSA      -- tornado ordering/finiteness, PSA
     reproducibility under a fixed seed, CEAC monotonicity and bounds.
  5. Randomized sweep       -- seeded parameter draws across the plausible
     space; invariants must hold for every draw (property-style testing
     without an extra dependency).

Run: python -m pytest tests/ -q   (or plain `python tests/test_heor_model.py`)
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from heor_model import (  # noqa: E402
    COMPARATOR,
    DEFAULTS,
    STATES,
    TREATMENT,
    ceac,
    compare,
    one_way_sensitivity,
    probabilistic_sensitivity,
    run_arm,
    threshold_price,
    transition_matrix,
)

# --------------------------------------------------------------- 1. structure
def test_transition_rows_sum_to_one():
    for arm in (TREATMENT, COMPARATOR):
        P = transition_matrix(arm, DEFAULTS)
        assert P.shape == (4, 4)
        assert np.abs(P.sum(axis=1) - 1).max() < 1e-9
        assert (P >= 0).all() and (P <= 1).all()


def test_dead_is_absorbing():
    P = transition_matrix(TREATMENT, DEFAULTS)
    assert P[3].tolist() == [0.0, 0.0, 0.0, 1.0]


def test_cohort_trace_invariants():
    for arm in (TREATMENT, COMPARATOR):
        trace = run_arm(arm)["trace"]
        assert len(trace) == 60  # 5 years, monthly cycles
        assert np.abs(trace[STATES].sum(axis=1) - 1).max() < 1e-9
        assert (trace[STATES] >= -1e-12).all().all()
        assert (trace[STATES] <= 1 + 1e-12).all().all()
        # Mortality only accumulates; nobody un-dies.
        assert trace["Dead"].is_monotonic_increasing
        # Discontinued share never shrinks (no re-entry in base case).
        assert trace["Discontinued"].is_monotonic_increasing


def test_entry_split_matches_response_probability():
    trace = run_arm(TREATMENT)["trace"]
    assert abs(trace.iloc[0]["Responder"] - TREATMENT.response_prob) < 1e-9
    assert trace.iloc[0]["Discontinued"] == 0.0


# ------------------------------------------------------------ 2. golden values
def test_base_case_golden_values():
    """Pinned Dec 2026. If these move, a model change moved them -- update
    deliberately and say why in the commit message."""
    r = compare()
    assert abs(r["treatment"]["total_cost"] - 29_588) < 25
    assert abs(r["comparator"]["total_cost"] - 12_140) < 25
    assert abs(r["treatment"]["total_qaly"] - 3.405) < 0.005
    assert abs(r["comparator"]["total_qaly"] - 3.292) < 0.005
    assert abs(r["icer"] - 155_307) < 750
    assert abs(threshold_price() - 4_922) < 25


# ------------------------------------------------------------ 3. economic logic
def test_cheap_effective_drug_wins():
    cheap = replace(TREATMENT, annual_drug_cost=100.0, response_prob=0.80)
    r = compare(cheap)
    assert r["net_monetary_benefit"] > 0
    assert r["incremental_qaly"] > 0


def test_expensive_ineffective_drug_is_dominated():
    bad = replace(TREATMENT, annual_drug_cost=50_000.0, response_prob=0.05,
                  monthly_discontinuation=0.09)
    r = compare(bad)
    assert r["incremental_cost"] > 0
    assert r["net_monetary_benefit"] < 0


def test_icer_increases_with_price():
    icers = [compare(replace(TREATMENT, annual_drug_cost=p))["icer"]
             for p in (2_000, 4_000, 6_000, 8_000, 12_000)]
    assert icers == sorted(icers)


def test_icer_decreases_with_response_rate():
    icers = [compare(replace(TREATMENT, response_prob=p))["icer"]
             for p in (0.30, 0.40, 0.50, 0.60)]
    assert icers == sorted(icers, reverse=True)


def test_threshold_price_hits_wtp():
    for wtp in (50_000, 100_000, 150_000):
        price = threshold_price(wtp=wtp)
        r = compare(replace(TREATMENT, annual_drug_cost=price))
        assert abs(r["icer"] - wtp) < 500


def test_threshold_price_increases_with_wtp():
    prices = [threshold_price(wtp=w) for w in (50_000, 100_000, 150_000)]
    assert prices == sorted(prices)


def test_discounting_reduces_present_value():
    undiscounted = run_arm(TREATMENT, replace(DEFAULTS, discount_rate_annual=0.0))
    discounted = run_arm(TREATMENT, DEFAULTS)
    assert discounted["total_cost"] < undiscounted["total_cost"]
    assert discounted["total_qaly"] < undiscounted["total_qaly"]
    # Undiscounted total matches the raw cycle sum.
    assert abs(undiscounted["total_cost"]
               - undiscounted["undiscounted_cost"]) < 1.0


def test_longer_horizon_accumulates_more():
    short = run_arm(TREATMENT, replace(DEFAULTS, horizon_years=1.0))
    long = run_arm(TREATMENT, replace(DEFAULTS, horizon_years=10.0))
    assert len(short["trace"]) == 12 and len(long["trace"]) == 120
    assert long["total_cost"] > short["total_cost"]
    assert long["total_qaly"] > short["total_qaly"]


def test_identical_arms_have_no_incremental_effect():
    r = compare(TREATMENT, TREATMENT)
    assert abs(r["incremental_cost"]) < 1e-6
    assert abs(r["incremental_qaly"]) < 1e-9


def test_budget_impact_sign_and_scale():
    r = compare()
    assert r["budget_impact_per_1000"] > 0
    # Roughly 1,000x the per-patient undiscounted increment.
    per_patient = (r["treatment"]["undiscounted_cost"]
                   - r["comparator"]["undiscounted_cost"])
    assert abs(r["budget_impact_per_1000"] - 1000 * per_patient) < 1.0


# ---------------------------------------------------------- 3b. stopping rule
def test_stopping_rule_moves_nonresponders_off_treatment():
    trace = run_arm(TREATMENT, replace(DEFAULTS, stopping_rule_month=3))["trace"]
    # Month 3 is the last trial month: non-responders are still on drug.
    assert trace.iloc[2]["Non-responder"] > 0.4
    # By month 4 they have all moved to Discontinued, and nobody vanishes.
    assert trace.iloc[3]["Non-responder"] == 0.0
    assert trace.iloc[3]["Discontinued"] > 0.5
    assert np.abs(trace[STATES].sum(axis=1) - 1).max() < 1e-9
    # One-time check only: responders who lose response later reappear as
    # non-responders and stay on treatment.
    assert trace.iloc[4]["Non-responder"] > 0.0


def test_stopping_rule_improves_icer_at_small_qaly_cost():
    base = compare()
    ruled = compare(p=replace(DEFAULTS, stopping_rule_month=3))
    # Pinned Dec 2026, same spirit as the base-case golden values.
    assert abs(ruled["icer"] - 74_385) < 750
    assert ruled["icer"] < base["icer"]
    # The gain is almost all cost: extra QALYs dip slightly (non-responders
    # lose a small utility edge over discontinued patients) but stay close.
    assert ruled["incremental_cost"] < base["incremental_cost"]
    assert 0 < ruled["incremental_qaly"] < base["incremental_qaly"]
    assert base["incremental_qaly"] - ruled["incremental_qaly"] < 0.01
    # So the drug can cost more and still clear $100k/QALY.
    assert threshold_price(p=replace(DEFAULTS, stopping_rule_month=3)) \
        > threshold_price()


def test_stopping_rule_off_or_beyond_horizon_matches_base():
    base_icer = compare()["icer"]
    assert compare(p=replace(DEFAULTS, stopping_rule_month=0))["icer"] == base_icer
    assert compare(p=replace(DEFAULTS, stopping_rule_month=99))["icer"] == base_icer
    try:
        run_arm(TREATMENT, replace(DEFAULTS, stopping_rule_month=-1))
    except ValueError:
        pass
    else:
        raise AssertionError("negative stopping_rule_month should raise")


def test_later_assessment_helps_less():
    # The longer non-responders stay on an expensive drug, the less the
    # rule saves, so the ICER climbs with the assessment month.
    icers = [compare(p=replace(DEFAULTS, stopping_rule_month=m))["icer"]
             for m in (1, 3, 6, 12)]
    assert icers == sorted(icers)


# --------------------------------------------------------- 4. sensitivity / PSA
def test_tornado_sorted_finite_and_brackets_base():
    tornado = one_way_sensitivity()
    base = compare()["icer"]
    assert tornado["icer_low"].notna().all()
    assert tornado["icer_high"].notna().all()
    assert (tornado["icer_low"] <= tornado["icer_high"]).all()
    assert list(tornado["range"]) == sorted(tornado["range"], reverse=True)
    # Every one-way swing should bracket (or touch) the base-case ICER.
    assert ((tornado["icer_low"] <= base + 1)
            & (tornado["icer_high"] >= base - 1)).all()


def test_tornado_top_driver_is_response_or_utility():
    top = one_way_sensitivity().iloc[0]["parameter"]
    assert top in {"Treatment response prob.", "Responder utility"}


def test_psa_reproducible_under_seed():
    a = probabilistic_sensitivity(n_sims=100, seed=7)
    b = probabilistic_sensitivity(n_sims=100, seed=7)
    assert a.equals(b)
    c = probabilistic_sensitivity(n_sims=100, seed=8)
    assert not a.equals(c)


def test_psa_distribution_is_sane():
    psa = probabilistic_sensitivity(n_sims=500, seed=42)
    assert len(psa) == 500
    assert psa["incremental_cost"].mean() > 0
    assert psa["incremental_qaly"].mean() > 0
    # Base case: minority of draws cost-effective at $100k/QALY.
    assert 0.02 < psa["cost_effective_100k"].mean() < 0.50


def test_ceac_bounds_and_monotonicity():
    psa = probabilistic_sensitivity(n_sims=300, seed=3)
    curve = ceac(psa)
    assert curve["prob_cost_effective"].between(0, 1).all()
    assert curve["prob_cost_effective"].is_monotonic_increasing
    # At a $0 threshold, cost-effectiveness requires cost savings.
    assert curve.iloc[0]["prob_cost_effective"] <= 0.05


# ------------------------------------------------------------ 5. randomized sweep
def test_randomized_parameter_sweep_invariants():
    """Property-style: invariants hold across the plausible parameter space."""
    rng = np.random.default_rng(2026)
    for _ in range(60):
        arm = replace(
            TREATMENT,
            annual_drug_cost=float(rng.uniform(0, 30_000)),
            response_prob=float(rng.uniform(0.05, 0.9)),
            monthly_discontinuation=float(rng.uniform(0, 0.1)),
            monthly_loss_of_response=float(rng.uniform(0, 0.05)),
        )
        params = replace(
            DEFAULTS,
            utility_responder=float(rng.uniform(0.75, 0.98)),
            utility_nonresponder=float(rng.uniform(0.5, 0.85)),
            horizon_years=float(rng.choice([1, 3, 5, 10])),
            stopping_rule_month=int(rng.choice([0, 3, 6])),
        )
        result = run_arm(arm, params)
        trace = result["trace"]
        assert np.abs(trace[STATES].sum(axis=1) - 1).max() < 1e-8
        assert result["total_cost"] >= 0
        assert 0 <= result["total_qaly"] <= params.horizon_years
        assert math.isfinite(result["total_cost"])


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    print(f"\n{failures} failure(s).")
    raise SystemExit(1 if failures else 0)
