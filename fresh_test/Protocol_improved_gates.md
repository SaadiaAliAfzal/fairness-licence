# Test plan: improved gates on fresh data
Written on 28 December 2026, after seeing all results of the first study and before any model was trained on the data below.
Only label and group counts of the new data had been looked at, to check that each setting is large enough.

## Why a new rule
In the first study Gates 1-4 released 0 unfair models of 49 but only 6 of 355 fair ones. Two causes: the certificate was asked for twice
on two separate samples, and repair was tried only after a clear Fail. Many cells were also too small.
Eight versions were compared on the first study's data (development data, own limits, planted bias). The chosen one released 239 of 355 fair
candidates with 49 of 478 releases unfair (10%). These development numbers are not evidence for the rule.

## The improved gates (primary rule)
1. Every group-by-outcome cell >= 30, else Hold.
2. Flip the group; if > 5% of decisions change, refit without it.
3. Certificate on held-out and trial data together: 95th percentile of the gap (2,000 binomial resamples) <= L.
4. The gap in the trial period alone <= L (point estimate).
If the model as built does not pass 1, 3 and 4 (fail or hold), the repaired model (exponentiated gradient, as before) may pass them instead,
if it keeps 95% of the held-out balanced accuracy.

## Rules compared
One-time; Toolkit; Original Gates 1-4; Improved gates; and as extra rules: Strict (certificate on the trial period alone and held-out gap <= L)
and Toolkit twice (always repair; held-out gap <= L and trial gap <= L, no certificate).

## Fresh data, chosen for size before any model was trained
Rule for choice: public, dated, not used by us before, and smallest held-out cell at least the number needed at its limit (131, 295, 1189).
| Setting | Harm, undo, appeal, number | Limit |
| Commute of 20 min or less, sex (Georgia census survey) | 0,0,0,1 = 1 Low | 0.15 |
| Public health coverage, Black/White (same survey) | 1,1,0,2 = 4 Moderate | 0.10 |
| Employment, sex (same survey) | 1,1,0,1 = 3 Moderate | 0.10 |
| Income above $50,000, Black/White (same survey) | 2,1,1,2 = 6 High | 0.05 |
| Home loans Georgia, Black/White and Female/Male | 2,1,1,2 = 6 High | 0.05 |
Survey: build 2016-17, trial 2018, later 2019 and 2021. Loans: build 2018-19, trial 2020, later 2021-22, 60,000 records drawn at random per year.
No Very high setting met the size rule, so none is included; limit 0.03 is still reported for all.

## Models and bias
Same code as the first study: three resamples, three model types, with and without the group; clean, flip, remove, proxy, fault and audit
at 0.2, 0.4, 0.6. 6 x 16 x 18 = 1,728 models. The later period keeps its recorded labels and is the judge.

## Success criteria (planted bias without the biased audit, own limits unless stated)
F1 Improved gates: unfair share of releases at most 10%, and lower than One-time and Toolkit.
F2 Improved gates release at least 50% of the fair candidates.
F3 With limit 0.10, and again with 0.15, in every setting: lower unfair share than Toolkit, and at least 80% as many fair candidates released.
F4 Lower unfair share than One-time in at least 4 of 6 settings (a setting without releases does not count as lower).
The data are used once. All criteria are reported whether met or not.
