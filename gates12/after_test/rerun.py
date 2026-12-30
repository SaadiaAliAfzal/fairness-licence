"""Extra checks made AFTER the final test, on the same four regions. They explain weak points; they are not new evidence of success.
(a) Loans by race with every Black applicant's record kept for the checks (the test used a random sample of 120,000 cases a year).
    Training still uses 10,000 cases in the natural mix of the groups, so only the amount of checking data changes.
(b) The settings and regions with an unfair approval in the test, same seeds and models, now with batch counts for planted models too,
    so that these approvals can be followed after release.
Usage: python rerun.py <folder with the loan files>"""
import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, '..'); sys.path[:0] = [HERE, G]
import numpy as np, pandas as pd
from joblib import Parallel, delayed
src = open(os.path.join(G, 'run_v2.py')).read().split("if __name__ == '__main__':")[0].replace('os.path.dirname(os.path.abspath(__file__))', repr(os.path.abspath(G)))
def edit(s, a, b):
    assert s.count(a) == 1, a; return s.replace(a, b)
follow = edit(edit(src, "                if cond == 'clean':\n                    for f in FAULTS:", "                if True:\n                    for f in (FAULTS if cond == 'clean' else (0.0,)):"), 'def one(', 'def one_follow(')
loans = edit(edit(src, 'def one(st, si, name, X, g, y, yr, Y, ci, cond, s, b):', 'def one_loans(st, si, name, X, g, y, yr, Y, ci, cond, s, b, W):'),
             'train = rng.choice(rest, size=min(len(rest), 10000), replace=True)', 'w = W[rest]; train = rng.choice(rest, size=min(len(rest), 10000), replace=True, p=w / w.sum())')
OWN = HERE; exec(follow); exec(loans); HERE = OWN
from prep_regions import REGION, hm

def loan_race(st, folder):
    P = []
    for y in range(2018, 2023):
        d = pd.concat([pd.read_csv(os.path.join(folder, f'hmda_{s}_{y}.csv'), usecols=hm, low_memory=False) for s in REGION[st].split()])
        b = d[d.derived_race == 'Black or African American']; w = d[d.derived_race == 'White']; k = w.sample(min(len(w), CAP), random_state=0)
        P += [b.assign(W=1.), k.assign(W=len(w) / len(k))]
    d = pd.concat(P, ignore_index=True)
    num = ['loan_amount', 'income', 'loan_term', 'tract_minority_population_percent', 'tract_to_msa_income_percentage']
    cat = ['loan_type', 'lien_status', 'debt_to_income_ratio', 'occupancy_type', 'applicant_age', 'total_units', 'conforming_loan_limit', 'derived_loan_product_type', 'business_or_commercial_purpose']
    M = d[num].apply(pd.to_numeric, errors='coerce'); M = M.fillna(M[d.activity_year <= 2019].median())
    X = pd.concat([M, pd.get_dummies(d[cat].astype(str), drop_first=True)], axis=1).astype('float32')
    return ('Loans, race', X, (d.derived_race == 'Black or African American').astype(int), (d.action_taken == 1).astype(int), d.activity_year, ((2018, 2019), 2020, 2021, 2022)), d.W.values

def go(jobs, name):
    t = time.time(); rows, arrays = [], {}
    for r, a in Parallel(n_jobs=2, pre_dispatch=2, return_as='generator')(jobs): rows += r; arrays.update(a)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, name + '_models.csv'), index=False); np.savez_compressed(os.path.join(HERE, name + '_counts.npz'), **arrays)
    print(name, len(rows), 'models', round(time.time() - t), 's', flush=True)

if __name__ == '__main__':
    for st in ('west', 'northeast', 'midwest', 'south'):
        if os.path.exists(os.path.join(HERE, f'loans_{st}_counts.npz')): continue
        S, W = loan_race(st, sys.argv[1]); print(st, 'loans', len(W), 'records, Black', int(S[2].sum()), flush=True)
        go((delayed(one_loans)(st, 5, *S, ci, c, s, b, W) for b in range(NB) for ci, (c, s) in enumerate(CONDS)), f'loans_{st}'); del S, W
    old = pd.read_csv(os.path.join(G, 'out', 'test_answers.csv')); u = old[(old.rule == 'Full method') & (old.answer != 'hold') & old.clear]
    for st, names in u.groupby('state').setting.unique().items():
        if os.path.exists(os.path.join(HERE, f'follow_{st}_counts.npz')): continue
        def jobs():
            for si, S in enumerate(settings(st)):
                if S[0] in names:
                    for b in range(NB):
                        for ci, (c, s) in enumerate(CONDS): yield delayed(one_follow)(st, si, *S, ci, c, s, b)
        go(jobs(), f'follow_{st}')
    print('ALL DONE', flush=True)
