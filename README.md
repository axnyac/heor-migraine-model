# Migraine cost-effectiveness model

I'm a sophomore at UC Berkeley (data science, neuroscience, and public
health), and I built this to get a feel for how HEOR models actually work.
It compares a CGRP migraine preventive against a standard oral preventive
and asks a pretty simple question: at a given price, is the extra health
benefit worth the extra cost?

Short answer with the default settings: not quite. The ICER comes out
around **$155k per QALY**, which is above the usual $100k/QALY threshold.
The drug would need to cost about **$4.9k a year** (instead of the $7,200
I set as the default) to hit that threshold. When I ran the probabilistic
sensitivity analysis, it was cost-effective at $100k/QALY in only about
15% of simulations.

Then I added a stopping rule, and the answer flips. A lot of payers
basically say: try the drug for a few months, and we'll keep paying only
if it's working. So with a rule that takes non-responders off treatment
after month 3 (both arms, to keep it fair), the ICER drops to about
**$74k per QALY**, under the threshold, and the threshold price rises to
about **$9.3k a year**. The PSA flips too: cost-effective in about 73% of
simulations instead of 15%. Almost all of that is cost, not health.
Extra QALYs barely move (0.112 without the rule, 0.111 with it), because
in this model non-responders get almost no benefit from staying on the
drug. We're mostly just not paying $7,200 a year for people it isn't
helping. There's a toggle and an assessment-month slider in the app, and
the Results tab shows both scenarios side by side. The base case stays
rule-free so the numbers above don't move.

## How it works

It's a cohort Markov model with monthly cycles and four states: Responder,
Non-responder, Discontinued, and Dead. Everyone starts as either a
responder or a non-responder depending on the arm's response rate, and
each month some people stop treatment, some responders lose response, and
a small number die from background mortality. Costs and QALYs are
discounted at 3% a year, with a half-cycle correction.

The app lets you move sliders for price, response rates, utilities, time
horizon, and the willingness-to-pay threshold, and it recomputes
everything live. Besides the ICER, it shows net monetary benefit, the
threshold price (solved by bisection, basically: what price makes this
cost-effective?), and budget impact per 1,000 patients.

There are two sensitivity tabs. The tornado chart moves one parameter at a
time to see which ones matter. The PSA samples a bunch of parameters at
once (beta distributions for probabilities and utilities, gamma for costs)
and plots the results on a cost-effectiveness plane plus a CEAC.

The thing that surprised me a little: response rate and responder utility
move the ICER way more than avoided acute-care costs do. So the argument
for these drugs is mostly about quality of life, not about saving money on
ER visits. From what I've read, that's also what the published CGRP
analyses tend to find, so at least the model isn't doing anything weird.

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

If you just want the numbers without the UI, `python heor_model.py` prints
the base case. Tests are in `tests/` and run with
`python -m pytest tests/ -q`.

## Limitations

A few things to keep in mind before taking any of this too seriously:

- The parameters are illustrative. I picked values in the range reported
  in published migraine HEOR work (ICER's CGRP reports, mostly), but they
  aren't estimates for any specific drug. Swapping in real trial or label
  numbers is the obvious next step.
- It's a US payer perspective, so no productivity or missed-work costs.
  Migraine hits people on workdays a lot, so a societal perspective would
  probably look better for treatment.
- Response is decided at the start. Nobody responds late, and once someone
  discontinues they just get acute treatment, no switching to something
  else. That first part flatters the stopping rule: if some month-3
  non-responders would have responded by month 6, stopping them loses real
  benefit the model never counts. The rule is also a one-time check, so
  someone who responds at month 3 and loses response later stays on the
  drug, where a real continuation policy might stop them too. And the size
  of the ICER improvement depends on non-responders getting almost no
  benefit while on treatment. If they get partial benefit, the rule looks
  worse than it does here.

## Tests

There are 25 tests, and CI runs them on every push. They check that the
transition rows and cohort shares sum to 1, that Dead is really absorbing,
and that the base-case numbers haven't drifted (I pinned them so a refactor
can't quietly change the ICER). The rest cover dominance cases, threshold
price, discounting, the stopping rule (non-responders actually leave at the
assessment month, the ICER improvement is pinned, later assessment helps
less), the tornado and PSA behaving sensibly, and a random
parameter sweep to make sure nothing breaks across plausible inputs.
