"""Tests the path diagnosis: bias is planted on a known path and the diagnosis has to name it. Version 1 (three maps) and version 2 (which variable changed) are run on the same models. Usage: python run_map_v2.py <region ...>"""
import os, sys, warnings
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from gates import base, KINDS
import causal_map as CM, change_map as CH
from run_v2 import dummies, cap, CODE, OUT
OLD = {'ga': 0, 'mi': 7, 'nj': 8, 'wa': 10}

def people(st):
    if st in OLD:
        sys.path.append(os.path.join(HERE, '..', 'gates11')); from run_final import acs_file
        return pd.read_csv(acs_file(st), low_memory=False)
    return pd.read_pickle(os.path.join(HERE, 'data', f'acs_{st}.pkl')).reset_index(drop=True)
PLANTS = [('approved', 0.0), ('twin', 0.0), ('nothing', 0.0)]      # approved version; the same again on other people; an honest update without bias
PLANTS += [(p, s) for p in ('direct', 'marital', 'job') for s in (0.3, 0.6)]

def run(st, NB=3):
    warnings.filterwarnings('ignore'); a = people(st); code = OLD.get(st, CODE.get(st))
    d = a[(a.year <= 2018) & (a.AGEP > 16) & (a.PINCP > 100) & (a.WKHP > 0)]; d = cap(d); d['OCC'] = d.OCCP.fillna(0).astype(float) // 1000
    X = dummies(d, ['AGEP', 'SCHL', 'WKHP'], ['MAR', 'RAC1P', 'COW', 'OCC', 'NATIVITY']); g = (d.SEX == 2).astype(int).values; y = (d.PINCP > 50000).astype(int).values
    cols = {b: [c for c in X.columns if any(c == v or c.startswith(v + '_') for v in vs)] for b, vs in CM.BLOCK.items()}; K = CM.coarse(d)
    share = pd.Series(g).groupby(d.OCC.values).mean(); women_jobs = d.OCC.map(share).values > .6; alone = d.MAR.values != 1
    build = np.flatnonzero(d.year <= 2017); trial = np.flatnonzero(d.year == 2018); rows = []
    for b in range(NB):
        rng = np.random.default_rng([code, b, 21]); tr = rng.permutation(build)[:30000]; women = rng.permutation(trial[g[trial] == 1])[:8000]; ev = rng.permutation(trial)[:20000]; B = CH.blocks(d.iloc[ev])
        for kind in KINDS:
            for wg in (True, False):
                approved = None
                for plant, s in PLANTS:
                    prng = np.random.default_rng([code, b, 22]); yt = y.copy()
                    none = np.zeros(len(y), bool); train = {'approved': tr[:10000], 'twin': tr[20000:]}.get(plant, tr[10000:20000])      # an update learns from other people
                    who = {'approved': none, 'twin': none, 'nothing': none, 'direct': g == 1, 'marital': alone, 'job': women_jobs}[plant]
                    yt[who & (y == 1) & (prng.random(len(y)) < s)] = 0
                    Z = X.iloc[train].copy()
                    if wg: Z['_group'] = g[train]
                    sc = StandardScaler().fit(Z); f = lambda A: sc.transform(A) if kind == 'logistic' else A.values
                    mod = base(kind).fit(f(Z), yt[train])
                    def predict(A, grp):
                        if wg: A = A.assign(_group=grp)
                        return mod.predict(f(A))
                    e = CM.effects(predict, X, cols, K, g, women, np.random.default_rng([code, b, 23]))
                    E = X.iloc[ev].copy()
                    if wg: E['_group'] = g[ev]
                    p = mod.predict_proba(f(E))[:, 1]
                    if plant == 'approved': approved, p0 = e, p; continue
                    if plant == 'twin': pt = p; continue
                    named, share_ = CH.name_change(p0, p, pt, B)
                    rows.append(dict(state=st, boot=b, kind=kind, with_group=wg, plant=plant, strength=s, named=named, named_v1=CM.name_path(e, approved), **{f'explains_{k}': x for k, x in share_.items()},
                                     **{f'{k}_{p}': e[k][p] for k in CM.MAPS for p in CM.PATHS}))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'{st}_map.csv'), index=False); print(st, 'map done', flush=True)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for st in sys.argv[1:]: run(st)
