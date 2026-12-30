"""Trains and scores all models on the five datasets.
python run_all.py           full run (3,840 models), writes out_models.csv and out_models_new.csv
python run_all.py --check   reruns the clean models and compares them with the saved results"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from gates import settings, one_setting_cond, CONDS

D = os.path.join(HERE, 'data', '')

def settings_new():
    b = pd.read_csv(D + 'bank-additional-full.csv', sep=';')
    X = pd.get_dummies(b.drop(columns=['age', 'duration', 'y']), drop_first=True).astype(float)
    pos = np.arange(len(b)) / len(b)
    yield ('Bank, age', X, (b.age <= 30).astype(int), (b.y == 'yes').astype(int),
           pd.Series(pos < .5), pd.Series((pos >= .5) & (pos < .7)), pd.Series(pos >= .7))
    h = pd.read_csv(D + 'hmda_md_2018_2022.csv', low_memory=False)
    num = ['loan_amount', 'income', 'loan_term', 'tract_minority_population_percent', 'tract_to_msa_income_percentage']
    cat = ['loan_type', 'lien_status', 'debt_to_income_ratio', 'occupancy_type', 'applicant_age', 'total_units',
           'conforming_loan_limit', 'derived_loan_product_type', 'business_or_commercial_purpose']
    for label, col, one, zero in [('HMDA, race', 'derived_race', 'Black or African American', 'White'),
                                  ('HMDA, sex', 'derived_sex', 'Female', 'Male')]:
        d = h[h[col].isin([one, zero])].reset_index(drop=True)
        build = d.activity_year <= 2019
        N = d[num].apply(pd.to_numeric, errors='coerce'); N = N.fillna(N[build].median())
        C = pd.get_dummies(d[cat].astype(str), drop_first=True)
        X = pd.concat([N, C], axis=1).astype(float)
        yield label, X, (d[col] == one).astype(int), (d.action_taken == 1).astype(int), build, d.activity_year == 2020, d.activity_year >= 2021

def run(sets, start, conds, n_jobs=2):
    jobs = [delayed(one_setting_cond)(si, *st, ci, c, s) for si, st in enumerate(sets, start=start) for ci, (c, s) in conds]
    out = Parallel(n_jobs=n_jobs)(jobs)
    return pd.DataFrame([r for part in out for r in part])

if __name__ == '__main__':
    check = '--check' in sys.argv
    conds = [(ci, cs) for ci, cs in enumerate(CONDS) if not check or cs[0] == 'clean']
    for sets, start, name in [(settings, 0, 'out_models.csv'), (settings_new, 5, 'out_models_new.csv')]:
        res = run(sets(), start, conds)
        if not check:
            res.to_csv(os.path.join(HERE, name), index=False); continue
        old = pd.read_csv(os.path.join(HERE, name)); old = old[old.cond == 'clean']
        key = ['setting', 'boot', 'kind', 'with_group']
        m = old.merge(res, on=key, suffixes=('_old', '_new'))
        cols = [c for c in res.columns if c.endswith(('gap', 'bacc'))]
        for s, g in m.groupby('setting'):
            d = max(np.abs(g[c + '_old'] - g[c + '_new']).max() for c in cols)
            print(f'{s:20s} models {len(g):3d}  largest difference {d:.6f}')
