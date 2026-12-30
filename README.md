# A fairness licence for machine learning: code, test plan and results

    pip install -r requirements.txt
    python unpack_data.py      # once: restores three large data files (needed for the development studies only)

## gates12/ : the study reported in the paper (36 US states and Washington DC)

    python gates12/score_v2.py test                 # all release, monitoring, diagnosis and target tables (seconds)
    python gates12/paper_numbers.py test            # more numbers quoted in the text
    python gates12/figures_paper.py                 # Figures 1 to 5, saved in the current folder
    python gates12/after_test/intervals.py          # 95% ranges of Tables 4 and 6
    python gates12/after_test/extra_checks.py       # additional analyses of Section 5.6

`Version2_test_plan.md` is the plan written before the test, with SHA-256 fingerprints of the code and data. The files in it were not changed afterwards.
Everything in after_test/ was made after the planned test, as the paper says.

Names in the code and in the paper: "Full method" = the licence; "Version 1" = the licence without stability margin; "Two plain checks" = two simple
checks; "Risk-budgeted scan" = withdrawal scan; "clear" = unfair later; result_v1 and named_v1 = path-effect comparison.

Full rerun: download the public files for the states listed in prep.py (census ACS 1-year person files csv_p<state>.zip, saved as <state><year>.zip; HMDA
home-purchase loans, actions 1 and 3, saved as hmda_<state>_<year>.csv), then `python gates12/prep.py <folder>`, `python gates12/run_v2.py northeast west midwest south`
(about 9 minutes a region on two cores), `python gates12/run_map_v2.py northeast west midwest south`, and `python gates12/after_test/rerun.py <folder>`.
The raw state files are not in this pack because of their size.

# Development studies

The rules were developed and revised in the studies below. Their results, met and missed targets included, are not reported as evidence in the paper.

## Development 1: five public datasets (files at the top of this folder)

    pip install -r requirements.txt
    python run_all.py --check   # quick: reruns the clean models and compares with the saved results
    python run_all.py           # full: retrains all 3,840 models (long), overwrites the result files
    python report.py            # result tables
    python make_figures.py      # figures, and the 19-limit check (limit_sweep.csv)
    python sample_size.py       # cases needed to pass

| Dataset (folder data/) | Groups | Source |
|---|---|---|
| bank-additional-full.csv | age | UCI Bank Marketing, https://doi.org/10.24432/C5K306 |
| hmda_md_2018_2022.csv | race, sex | FFIEC HMDA, https://ffiec.cfpb.gov/ (Maryland home purchase) |
| oulad.csv | disability, gender | Open University, https://doi.org/10.1038/sdata.2017.171 (pass/fail records, preprocessed) |
| arrests.csv | colour | `Arrests` data of the R package carData |
| compas.csv | race, sex | ProPublica two-year file |

Only the columns the code uses are kept. Check each source's terms before you put the data in a public repository.
The test plans (Protocol_*.md) were written before the results.

## Development 2: Georgia (folder fresh_test/)

    python fresh_test/analyse_fresh.py       # result tables and targets of the improved gates
    python fresh_test/make_fresh_figures.py  # limit figure and group-size figure
    python fresh_test/run_fresh.py           # retrains 1,728 models (about 45 minutes on two cores), overwrites out_fresh.csv

| Dataset | Settings | Source |
|---|---|---|
| acs_ga_raw.csv | commute, public coverage, employment, income | U.S. Census Bureau, ACS 1-year PUMS, Georgia, 2016-2019 and 2021 |
| hmda_ga_2018_2022.csv | home loans by race and by sex | FFIEC HMDA, https://ffiec.cfpb.gov/ (Georgia home purchase) |

Protocol_improved_gates.md was written before any model was trained on these data.

## Plain rule (added after the fresh results were seen)
Run `python fresh_test/plain_rule.py`. It gives the "Two plain checks" counts in Tables 3-5. Note: the written plan required target F3 in every setting; analyse_fresh.py pooled the settings, so its F3 = True does not follow the plan. F3 failed.

## Development 3: monitor/ (first simulations of the control in use)
`python run_mon.py dev` trains the Georgia models and records monthly counts; `python score_mon.py dev` gives Table 6;
`python simulate.py` gives the simulation numbers of Section 5.5. `calibration.json` holds the margins of the tuned check,
set on the same data. These are development results, not a test.

## Development 4 and 5: gates10/ (six states) and gates11/ (Georgia, Michigan, New Jersey, Virginia, Washington)

    python gates11/score_final.py test      # all tables and targets from the saved model results (seconds)
    python gates11/paper_numbers.py test    # numbers of this study
    python gates11/make_figures.py test     # figures of this study

Full rerun: download the public files, `python gates11/prep.py <folder>`, `python gates11/run_final.py mi nj va wa` (about 7 minutes a state on two
cores), `python gates11/run_map.py mi nj va wa`, then the lines above. Files needed: census ACS 1-year person files csv_p<state>.zip for 2016-2019 and
2021 (www2.census.gov, saved as <state><year>.zip) and HMDA home-purchase loans, actions 1 and 3, 2018-2022 (ffiec.cfpb.gov data browser, saved as
hmda_<state>_<year>.csv). The raw state files are not in this pack because of their size.

`Final_test_plan.md` is the plan frozen before the test, with SHA-256 fingerprints. `score_final_frozen.py` is the scorer as frozen; `score_final.py`
differs in one place (ignore_index=True when the four map files are joined), because the frozen one stopped with an error at the last table.
`Six_state_test_plan.md` in gates10/ is the plan of the earlier six-state test (five of six targets met; see score_test.txt there).
