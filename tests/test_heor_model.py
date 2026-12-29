"""Sanity tests for the HEOR model. Run: python -m pytest tests/ -q
(or plain `python tests/test_heor_model.py` without pytest)."""

import sys
from dataclasses import replace
from pathlib import Path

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


def test_transition_rows_sum_to_one():
    P = transition_matrix(TREATMENT, DEFAULTS)
    assert abs(P.sum(axis=1) - 1).max() < 1e-9


def test_cohort_trace_sums_to_one():
    trace = run_arm(TREATMENT)["trace"]
    assert abs(trace[STATES].sum(axis=1) - 1).max() < 1e-9
    assert len(trace) == 60  # 5 years, monthly


def test_base_case_icer_in_expected_range():
    r = compare()
    assert 100_000 < r["icer"] < 220_000
    assert r["incremental_qaly"] > 0


def test_cheap_effective_drug_is_dominant_or_cost_effective():
    cheap = replace(TREATMENT, annual_drug_cost=100.0, response_prob=0.80)
    r = compare(cheap)
    assert r["net_monetary_benefit"] > 0


def test_threshold_price_hits_wtp():
    price = threshold_price()
    r = compare(replace(TREATMENT, annual_drug_cost=price))
    assert abs(r["icer"] - DEFAULTS.wtp_threshold) < 500
    assert 1_000 < price < TREATMENT.annual_drug_cost  # below current price


def test_tornado_sorted_and_finite():
    tornado = one_way_sensitivity()
    assert tornado["icer_low"].notna().all()
    assert list(tornado["range"]) == sorted(tornado["range"], reverse=True)


def test_psa_and_ceac():
    psa = probabilistic_sensitivity(n_sims=100, seed=1)
    assert len(psa) == 100
    curve = ceac(psa)
    # Probability cost-effective is non-decreasing in the WTP threshold.
    assert curve["prob_cost_effective"].is_monotonic_increasing


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("All tests passed.")
