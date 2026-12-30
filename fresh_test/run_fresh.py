"""Runs the fresh test. One file per setting and condition in parts/, then out_fresh.csv."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pandas as pd
from joblib import Parallel, delayed
import gates
from gates import CONDS
from fresh import settings
P = os.path.join(HERE, 'parts'); os.makedirs(P, exist_ok=True)

def job(si, st, ci, c, s):
    f = os.path.join(P, f'{si}_{ci}.csv')
    if os.path.exists(f): return
    gates.NB = 3
    t = time.time(); r = pd.DataFrame(gates.one_setting_cond(si, *st, ci, c, s)); r.to_csv(f + '.tmp', index=False); os.replace(f + '.tmp', f)
    print(si, ci, c, s, round(time.time() - t), flush=True)

if __name__ == '__main__':
    for si, st in enumerate(settings(), start=8):
        Parallel(n_jobs=2)(delayed(job)(si, st, ci, c, s) for ci, (c, s) in enumerate(CONDS))
    pd.concat([pd.read_csv(os.path.join(P, f'{si}_{ci}.csv')) for si in range(8, 14) for ci in range(len(CONDS))]).to_csv(os.path.join(HERE, 'out_fresh.csv'), index=False)
    print('done', flush=True)
