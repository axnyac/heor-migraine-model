# Is a CGRP preventive worth it? A migraine cost-effectiveness model

An interactive HEOR (health economics & outcomes research) model comparing a
CGRP-targeted migraine preventive against a standard oral preventive, built
by **Aanya Chakraborty** (UC Berkeley — Data Science, Neuroscience, Public
Health).

**Base-case result:** ICER ≈ **$155,000/QALY** — not cost-effective at a
$100,000/QALY threshold at a $7,200/year price. The threshold price is
≈ **$4,900/year**. In probabilistic sensitivity analysis, the therapy is
cost-effective at $100,000/QALY in ~15% of simulations.

## What it does

- **Cohort Markov model** (monthly cycles, 4 states: Responder,
  Non-responder, Discontinued, Dead), half-cycle correction, 3% discounting
  of costs and QALYs (US reference case).
- **Outputs:** incremental cost, incremental QALYs, ICER, net monetary
  benefit, **threshold price** (price at which the ICER hits the WTP
  threshold, solved by bisection), and **budget impact** per 1,000 patients.
- **One-way sensitivity analysis** with a tornado chart.
- **Probabilistic sensitivity analysis** (Monte Carlo; beta distributions for
  probabilities/utilities, gamma for costs) with a cost-effectiveness plane
  and a **CEAC** (cost-effectiveness acceptability curve).
- Every parameter is a slider in the UI — no hard-coded answers.

## Key finding

Response rate and responder utility drive the ICER more than anything else;
avoided acute-care costs barely move it. The value story in migraine is
quality of life, not cost offsets — which matches the published HEOR
literature on CGRP inhibitors.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Core model only (no UI): `python heor_model.py`
Tests: `python tests/test_heor_model.py`

## Methods & limitations

- US payer perspective; no productivity/absenteeism costs. A societal
  perspective would favor treatment.
- Response assessed at entry; no late response and no treatment switching
  after discontinuation. A 3-month stopping rule would improve the ICER.
- Parameters are **illustrative**, calibrated to ranges in published migraine
  HEOR analyses (e.g. ICER's CGRP reports), not estimates for any specific
  branded product. Next step: replace defaults with sourced trial/label
  values and add a stopping rule + switching.

## Resume bullets

- Built an interactive cost-effectiveness (Markov) model in Python/Streamlit
  comparing a CGRP migraine preventive vs. standard care; computed ICER
  (~$155k/QALY), threshold price (~$4.9k/yr at $100k/QALY), and budget
  impact per 1,000 patients.
- Implemented one-way and probabilistic sensitivity analyses (tornado chart,
  Monte Carlo PSA, CEAC) to identify value drivers; found response rate and
  responder utility dominate avoided acute-care cost offsets.

## Testing

21 tests in five layers (`python -m pytest tests/ -q`, CI on every push):
structural invariants (transition/cohort sums, absorbing states), pinned
golden values so refactors can't silently move the ICER, economic logic
(dominance, threshold price, monotonicity, discounting), sensitivity/PSA
checks (tornado bracketing, seeded reproducibility, CEAC monotonicity), and
a randomized parameter sweep asserting invariants across the plausible
parameter space.
