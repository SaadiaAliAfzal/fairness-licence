# Addendum: Bank Marketing and HMDA Maryland
Written after the data were downloaded and before any model was trained on them. These two datasets were not used before.
Everything else follows Protocol_risk_gates.md (models, planted bias, gates, rules, success criteria).

## Levels
| Dataset | Harm | Undo | Appeal | Number | Total | Level |
| Bank telemarketing (who gets an offer) | 0 | 0 | 1 | 1 | 2 | Low (0.15) |
| HMDA mortgage approval | 2 | 1 | 1 | 2 | 6 | High (0.05) |

## Bank (UCI, bank-additional-full.csv, ordered by date)
Outcome: subscribed. Group: age 30 or under (coded group) against older. Inputs: all except age, duration (known only after the call) and the outcome.
Periods by row order: first 50% build, next 20% trial, last 30% later.

## HMDA (Maryland, home purchase, 2018-2022)
Outcome: originated (action 1) against denied (action 3). Settings: race (Black against White) and sex (Female against Male), other rows dropped.
Inputs: loan type, lien status, loan amount, income, debt-to-income band, occupancy, applicant age band, units, loan term, conforming flag, product type,
business purpose, neighbourhood minority share and income share. Property value and loan-to-value are left out because they are often blank for denials.
Missing numbers take the build-period median. Build 2018-2019, trial 2020, later 2021-2022.

## Success criteria for these two datasets
S1-S3 as before; S1 asks for both datasets.
