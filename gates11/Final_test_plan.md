# Frozen test plan: the full method on four unseen states

Written on 30 December 2026, before any model was trained on the four states. Not registered with an outside body.
Authors: Saadia Afzal Rana, Zati Hakim Azizul.

## Method tested
1. Risk level: the four impact levels of Canada's Directive on Automated Decision-Making. The directive gives no numbers.
2. Each level has a range of limits on the error-rate gap (strict, loose): Low 0.13-0.20, Moderate 0.08-0.12, High 0.04-0.07, Very high 0.02-0.03.
3. Basic checks: every group-by-outcome cell of the held-out and trial data has at least 30 cases; held-out balanced accuracy at least 0.60;
   a model that changes over 5% of decisions when the group is flipped is refitted without it.
4. Fairness checks at a limit: 95th percentile of the resampled gap on held-out plus trial data within the limit, and trial gap within it.
   If the model misses, a repaired version (exponentiated gradient, equalized odds) may pass if it keeps 95% of balanced accuracy.
5. Three answers: passes the strict limit = release; passes only the loose limit = release with human review; else hold.
6. After release: the risk-budgeted scan at the loose limit, false-withdrawal budget 1% (Low), 5% (Moderate), 10% (High, Very high).
7. Yearly renewal: on a random half of the year's cases, end if the gap is above the loose limit, renew if the 95th percentile is within it,
   else renew with human review.
8. Path diagnosis (income by sex): published map (Nabi and Shpitser 2018; Chiappa 2019) and two changed versions. The path whose effect rose most
   since the approved version is named if all three maps agree and it leads by 1 percentage point; else "unclear". It never decides a release.

## Data seen before freezing
Used data, on which the method was built: Georgia, California, Florida, Pennsylvania, Illinois, Ohio, North Carolina. The limits' ranges, the
accuracy floor, the renewal rule and the margins of the tuned check (margins.json) were set there. For the four test states only cell counts were
seen (counts.csv). States: the next largest by population after those used (Michigan, New Jersey, Virginia, Washington). Texas and New York are kept.
Census ACS persons (at most 80,000 drawn a year): build 2016-17, trial 2018, later 2019 and 2021. HMDA home-purchase loans (at most 60,000 a year
per setting): build 2018-19, trial 2020, later 2021 and 2022.
Settings: full-time work by sex (Low); public coverage by race, employment by sex (Moderate); income by race, income by sex, loans by race,
loans by sex (High). No Very high setting; all settings are also judged with the range of every level.

## Models
4 states x 7 settings x 60 = 1,680 models: three model types, with and without the group, two resamples; clean, and four kinds of planted bias at 0.4
(flipped labels, removed rows, hidden proxy, record fault from the trial on).
Path test: 4 states x 3 resamples x 6 models x 6 plants. Bias of strength 0.3 or 0.6 is planted against women (direct), unmarried people (marital)
or people in occupations with over 60% women (job). A model without the group has no direct path, so its direct plants are not scored.

## Judging
Later gap above the loose limit = clearly unfair. Fair and useful = later gap of the model as built within the strict limit and later balanced
accuracy at least 0.60. Rivals get the same three answers at the same limits: One-time check, Repair toolkit, Two plain checks (held-out and trial
gap as point values, repair allowed). The method is also run without each part. After release: 24 batches in real year order, planted record fault
0, 0.2, 0.4, 0.6 from batch 7, full, 30% and 10% of the cases; rivals: no monitoring, point check, tuned check, betting test (Chugg et al. 2023).

## Targets (scored once; all reported, met or not)
T1 At most 2% of full releases are clearly unfair.
T2 At most 5% of all approvals (release and release with review) are clearly unfair.
T3 At least 80% of the fair and useful models are approved.
T4 Lower unfair share of approvals than One-time and Toolkit in every state, and than Two plain checks overall.
T5 Scan within its false-withdrawal budget at every level and batch size.
T6 Scan leaves less unfair time in service than the tuned check and than the betting test in every state (full batches).
T7 Among models the scan left in service, at most 5% of the unfair ones get a plain renewal and at most 5% of the fair ones are ended.
T8 At least 80% of the named paths are right. The share of "unclear" is reported.

## Known limits
Models in a setting share data; the state is the unit that repeats. Outcomes are recorded ones and may be biased; no error-rate check can see that.
Planted bias is simpler than real bias. The limits are the authors' choice.

## Results on the used data (disclosed): all eight targets met; see score_dev.txt.

## File fingerprints (SHA-256)

Frozen at 2026-12-29 23:55 UTC.

| File | SHA-256 |
|---|---|
| `prep.py` | `129686adc226b05b9873e7829f0bd061b822471809286ecdcc3176cc0f937071` |
| `count.py` | `c2b671f3c088ad684f01a69fa52b2c0a62812f3bd8cc8c996118e11f4dbfbd0f` |
| `run_final.py` | `bb0519288001fd8313900cc98a749bbf08f196782d920626bce61a68db724a61` |
| `run_map.py` | `67ced77709828b109512a92d462740c5105ee9cbe0575fdfce9780e36fbecf56` |
| `causal_map.py` | `46fbe97f3e3ed6c9c96eef311f2a1d0f9bc5c27e5701670c8aa2d937cf45eddd` |
| `score_final.py` | `7fbdf6d9a0ff36fe56424c9488da467e7482caba805ecfed5d98df426fe51686` |
| `scan.py` | `d377d288ddd38503be490d81de66b6c27ec69671ff817ebc11faa84639b9986a` |
| `betting.py` | `30aa905d8339e01db422cad1d9b0ff4421ca9d64d7a8d090513a296339b90bab` |
| `gates.py` | `b303544be175a7a877cc72e390620caa4fade02eef9fc5c900a4bd7d517cc564` |
| `margins.json` | `98cdd6ba991e49ef179423e54d4acc02c3091a0c9411d5224df120846e9f4236` |
| `counts.csv` | `09897268a9884f258b38d703388cc901b7913efd92712ce3168708e4c07d7c80` |
| `data/acs_mi.csv.gz` | `480b00ca5fbd242be23b42decc7c2b0d8bb5874e45400c41219422be2a8f9651` |
| `data/acs_nj.csv.gz` | `47bf6d949143b0a997f8b4a7e4d49f60a57481623d6ed997231a133f2848a6fb` |
| `data/acs_va.csv.gz` | `ba2af7a116ad9e270c01b8b724fe2256f80c7b55d15e9340b8a914dddae9d1bf` |
| `data/acs_wa.csv.gz` | `3698a8ce6319e12650ae6657210a4d4c253b46e0bed724159957991174865de3` |
| `data/hmda_mi.csv.gz` | `fca26769771db97a920fe0d4a4870463d45cb3984aea175536aa50fd6815c260` |
| `data/hmda_nj.csv.gz` | `c47749a266ff26410cd18d739c31db498ccd0e5b2668c3d53370b3dbe2fd4560` |
| `data/hmda_va.csv.gz` | `90742c5d8326532ab7ea083eee5baf9115db460161e57100a5eed3d5509bdb94` |
| `data/hmda_wa.csv.gz` | `981523b6e148d06d981a62f08e9a9aa509907b9e3ab7d158fc4cb1ee84cc4226` |
