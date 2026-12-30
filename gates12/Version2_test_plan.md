# Frozen test plan: version 2 on all remaining US states

Written on 30 December 2026, before any model was trained on the four regions. Not registered with an outside body.
Authors: Saadia Afzal Rana, Zati Hakim Azizul.

## Data
All US states that no earlier part of this work had used, and Washington DC, joined into the four official census regions; no state is picked by hand:
Northeast (CT ME MA NH RI VT), Midwest (IN IA KS MN MO NE ND SD WI), South (AL AR DE DC KY LA MS OK SC TN WV), West (AK AZ CO HI ID MT NV NM OR UT WY).
Left out: Georgia, California, Florida, Pennsylvania, Illinois, Ohio, North Carolina, Michigan, New Jersey, Virginia, Washington (used), Maryland (mortgages used in the
first study), Texas and New York (kept). Census ACS persons: build 2016-17, trial 2018, later 2019 and 2021. HMDA home-purchase loans: build 2018-19,
trial 2020, later 2021 and 2022. At most 120,000 cases a year per setting, drawn at random. Seven settings and their levels as before: full-time work by sex
(Low); public coverage by race, employment by sex (Moderate); income by race, income by sex, loans by race, loans by sex (High).
Seen before freezing: group counts only (counts.csv).

## What is new in version 2 (built on the eleven used states)
1. Stability margin: half of the change in the gap between the held-out data and the silent trial is added to the certified gap, for the strict and the loose limit.
2. Early warning after release: human review of decisions starts when some window that ends now has a gap at least one standard error above the loose limit
   and at least 3 standard errors above the gap of the trial. Withdrawal still needs the risk-budgeted scan.
3. Path diagnosis: the change in the log-odds of approval between the approved version and the present one is explained by the variables of the published map
   (sex, marital status, education, job). The variable that explains most beyond chance is named (at least 0.02, 2.5 times its chance value, 1.25 times the runner-up),
   else "unclear". Chance comes from the approved model trained again on other people. The map tells whether the path is one called unfair.
Everything else is as in version 1 (three answers, ranges 0.13-0.20, 0.08-0.12, 0.04-0.07, 0.02-0.03; budgets 1%, 5%, 10%, 10%; renewal; accuracy floor 0.60).

## Models
4 regions x 7 settings x 60 = 1,680 models (clean and four planted biases at 0.4). After release: approved clean models, record fault 0, 0.2, 0.4, 0.6 from batch 7,
24 batches in real year order, all, 30% and 10% of the cases. Path test: 4 regions x 3 resamples x 6 models x 7 updates; an update learns from other people than the
approved version (harder than in version 1); one of the seven updates has no planted bias.

## Rivals
Release: One-time check, Repair toolkit, Two plain checks, Version 1; and version 2 without each part. After release: point check, point check tuned to the same
budget as the scan on the used states (margins.json), betting test (Chugg et al. 2023), scan alone. Paths: version 1 diagnosis on the same models.

## Targets (scored once; all reported, met or not)
V1 At most 1% of full releases clearly unfair.
V2 At most 3% of all approvals clearly unfair.
V3 At least 85% of the fair and useful models approved.
V4 Lower unfair share of approvals than every rival overall, and than One-time and Toolkit in every region.
V5 Withdrawals: scan within its budget at every level and batch size.
V6 In every region (full batches): scan leaves less unfair time than the betting test, and scan with early warning less unguarded unfair time than the tuned check.
V7 With early warning: at most 20% of unfair time unguarded and at most 10% false warnings (full batches).
V8 Renewal: at most 5% of the unfair models left in service get a plain renewal, at most 5% of the fair ones are ended.
V9 Paths: at least 90% of all named paths right, at least 70% of the cases of every path found, a path named in at most 15% of honest updates.
No target, always reported: every setting judged at every level, results by region, setting and bias.

## Known limits
As in version 1. Early warnings may exceed the withdrawal budget at the Low level and in small batches (seen on the used states).

## File fingerprints (SHA-256)

Frozen at 2026-12-30 00:58 UTC.

| File | SHA-256 |
|---|---|
| `prep.py` | `b699b085eba17e236ad26b0f0283c7e029d1b91ffcf528e315d48fa4c71d60e9` |
| `count.py` | `336b45e3fca08b855ba69beab0b424ef6cef14f32e59be893bc7217c8b73c269` |
| `run_v2.py` | `5b3fe2ab547f7e634b0f71080dbf264fbf6ac0d6f682c2b033e3e04965a582e8` |
| `run_map_v2.py` | `06a5d43c2d4ae43cced46e017fbbe0b8f6574ae42eb88b1e4fada7af25f3ca29` |
| `causal_map.py` | `46fbe97f3e3ed6c9c96eef311f2a1d0f9bc5c27e5701670c8aa2d937cf45eddd` |
| `change_map.py` | `8b194b743f86ac135e84732d46f7fa0e28e76199d1240d2f4ca6cbd2f4f25210` |
| `score_v2.py` | `af3b0a8122e40003974ac8360929dd47d3c0f220131e8664710e3e77563325df` |
| `scan.py` | `d377d288ddd38503be490d81de66b6c27ec69671ff817ebc11faa84639b9986a` |
| `betting.py` | `30aa905d8339e01db422cad1d9b0ff4421ca9d64d7a8d090513a296339b90bab` |
| `gates.py` | `b303544be175a7a877cc72e390620caa4fade02eef9fc5c900a4bd7d517cc564` |
| `margins.json` | `744896e3091b79ca581e4539c7eb616e1288c9f151ebef91d0bdb04cc798a749` |
| `counts.csv` | `daf15645915735e89f9aa5283228b31091bebfa55285737a29bdb401855ddf2f` |
| `data/acs_midwest.pkl` | `464f46cfa2575025d5bc2ada9183fbfc3b52141ec5d812ebf5f517c39d0dfea2` |
| `data/acs_northeast.pkl` | `fe9f1525b8a802bed0cad60ab3d5ba9bdf84f4c979e3d5468be60fdb0e45d1d7` |
| `data/acs_south.pkl` | `305c0d073b00cee0f856ef695f4cbd5d1bbceafdfb02884e5ab05db4c401939e` |
| `data/acs_west.pkl` | `f6a13dc4093ebd5700337dd215f39252cb58dba6ecf0761faeae43685b856225` |
| `data/hmda_midwest_race.csv.gz` | `50b3c452f333c8c2a0c94a8cc625e0c0851725784c377a39953885e515aeedec` |
| `data/hmda_midwest_sex.csv.gz` | `10e4b6166680d64025cd0df422f583c956d4b4e7610447671004c6922e077301` |
| `data/hmda_northeast_race.csv.gz` | `288e68fd50c9d87e3d14d2c40ab86e532fb796ad7ee4382b0157c125792823a9` |
| `data/hmda_northeast_sex.csv.gz` | `33c84bbd11ea1a5eba1cf810495a4ef4997f2a356f73cdfd62e2ba67820bcc1b` |
| `data/hmda_south_race.csv.gz` | `22f2aba8d77e4d2ff59ccac01d3dba28f99b4f929079b8f2bd3882a2568f735b` |
| `data/hmda_south_sex.csv.gz` | `e2784c50f6ab0d6918b7342f07566d6cbb72b6fc6f9ee271e2055cc099cd7643` |
| `data/hmda_west_race.csv.gz` | `92d5fbcaec45e1721efaf7f58100e3b14fdde09c81c0f74f1aeea13779cb11e9` |
| `data/hmda_west_sex.csv.gz` | `84ecaf925404b16272ecdc837950a7af19d643d69174848534ce798f0ed37f0c` |
