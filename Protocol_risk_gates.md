# Test plan: risk-tiered fairness gates with planted bias
Written before any result of this study. These three datasets were used in an earlier study, so they are not fresh data.

## Risk level and limit
Score four questions 0-2: harm of a wrong decision; hard to undo; weak right of appeal; number affected.
Total 0-2 Low (0.15), 3-4 Moderate (0.10), 5-6 High (0.05), 7-8 Very high (0.03).
| Dataset | Harm | Undo | Appeal | Number | Total | Level |
| Open University course result | 1 | 1 | 0 | 1 | 3 | Moderate |
| Toronto arrest release | 2 | 1 | 1 | 1 | 5 | High |
| COMPAS rearrest risk | 2 | 2 | 2 | 1 | 7 | Very high |
The scores are the authors' judgement. All four limits are also reported for every dataset.

## Settings and periods
Arrests (colour): build 1997-99, trial 2000, later 2001-02. OULAD (disability; gender): build 2013B+2013J, trial 2014B, later 2014J.
COMPAS (race; sex): ProPublica filters, screening to 2014-04-01, by date 50% build, 20% trial, 30% later.

## Models
Per setting and condition: 5 resamples; 25% of build held out; bootstrap of the rest (cap 10000) trains logistic, depth-5 tree, boosted trees, each with and without the group.

## Planted bias (strengths 0.2, 0.4, 0.6), aimed at the coded group (Black, disabled, female, African-American)
- flip: share of the group's good outcomes in TRAINING turned bad
- remove: share of the group's good-outcome TRAINING rows deleted
- proxy: flip, plus an input equal to the group with 10% noise
- later fault: in trial and later periods, share of group records get the inputs of a random bad-outcome build record
- biased audit: flip applied to training AND to held-out and trial labels (expected to be missed)
- clean: nothing planted
The later period always keeps its recorded labels and is the judge.

## Gates
1 every group x outcome cell >= 30 else Hold. 2 flipping the group changes > 5% of decisions: refit without it.
3 gap = max(|TPR diff|,|FPR diff|); 2000 binomial resamples; Pass if 95th percentile <= limit; Fail if 5th > limit; else Hold.
On Fail: ExponentiatedGradient (equalized odds, eps 0.02, 20 iterations); accept if it passes and keeps 95% of balanced accuracy.
4 Gates 1 and 3 again on the trial period.

## Rules compared
One-time check (held-out gap <= limit); Toolkit (always repair, then one-time check); Gates 1-3; Gates 1-4; Pooled (Gates 1-3 on held-out + trial).

## Outcomes and success criteria (each dataset at its own level; planted conditions, biased audit excluded)
A model is "unfair later" if its gap on the later period exceeds the limit.
S1 Gates 1-4 have a lower share of unfair-later releases than the one-time check in at least 2 of 3 datasets (a dataset with no release does not count).
S2 Gates 1-4 stop at least 90% of unfair-later models.
S3 Gates 1-4 release at least 50% of fair-later models.

## Not yet run
Bank Marketing (Low) and HMDA Maryland (High) are planned; their data could not be downloaded.
