"""Trains the models, records the release statistics and the batch counts after release. Usage: python run_final.py <state ...>
States: ga ca fl pa il oh nc (used before: development) or mi nj va wa (test). One result file per state in out/."""
import os, sys, warnings
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds
from gates import base, stats, KINDS
OUT = os.path.join(HERE, 'out'); NB = 2
CODE = {'ga': 0, 'ca': 1, 'fl': 2, 'pa': 3, 'il': 4, 'oh': 5, 'nc': 6, 'mi': 7, 'nj': 8, 'va': 9, 'wa': 10}

def acs_file(st):
    c = [os.path.join(HERE, *p) for p in (('data', f'acs_{st}.csv.gz'), ('..', 'gates10', 'data', f'acs_{st}.csv.gz'), ('..', 'gates8', 'data', 'acs_ga_raw.csv'), ('..', 'fresh_test', 'data', 'acs_ga_raw.csv'))]
    return next(p for p in (c[2:] if st == 'ga' else c[:2]) if os.path.exists(p))

def hmda_file(st):
    c = [os.path.join(HERE, *p) for p in (('data', f'hmda_{st}.csv.gz'), ('..', 'gates10', 'data', f'hmda_{st}.csv.gz'), ('..', 'gates8', 'data', 'hmda_ga_2018_2022.csv'), ('..', 'fresh_test', 'data', 'hmda_ga_2018_2022.csv'))]
    return next(p for p in (c[2:] if st == 'ga' else c[:2]) if os.path.exists(p))
FAULTS = (0.0, 0.2, 0.4, 0.6)                                                       # after-release record fault, clean models only
CONDS = [('clean', 0.0), ('flip', 0.4), ('remove', 0.4), ('proxy', 0.4), ('fault', 0.4)]   # bias planted before release

def dummies(d, num, cat):
    N = d[num].apply(pd.to_numeric, errors='coerce').fillna(-1)
    return pd.concat([N, pd.get_dummies(d[cat].fillna(-1).astype(int).astype(str), drop_first=True)], axis=1).astype(float)

def settings(st):
    """name, X, group, outcome, year, (build years, trial year, first and second later year)"""
    a = pd.read_csv(acs_file(st), low_memory=False); Y = ((2016, 2017), 2018, 2019, 2021)
    a['Black'] = np.where(a.RAC1P == 2, 1, np.where(a.RAC1P == 1, 0, -1)); a['Female'] = (a.SEX == 2).astype(int)
    w = a[(a.AGEP > 16) & (a.ESR == 1) & (a.WKHP > 0)].reset_index(drop=True); w['OCC'] = w.OCCP.fillna(0).astype(float) // 1000
    yield 'Full-time work, sex', dummies(w, ['AGEP', 'SCHL'], ['MAR', 'RAC1P', 'DIS', 'CIT', 'MIL', 'NATIVITY', 'COW', 'OCC']), w.Female, (w.WKHP >= 35).astype(int), w.year, Y
    d = a[(a.AGEP < 65) & (a.PINCP <= 30000) & (a.Black >= 0)].reset_index(drop=True)
    yield 'Coverage, race', dummies(d, ['AGEP', 'SCHL', 'PINCP'], ['MAR', 'SEX', 'DIS', 'ESP', 'CIT', 'MIG', 'MIL', 'ANC', 'NATIVITY', 'DEAR', 'DEYE', 'DREM', 'ESR', 'FER']), d.Black, (d.PUBCOV == 1).astype(int), d.year, Y
    d = a[(a.AGEP > 16) & (a.AGEP < 90)].reset_index(drop=True)
    yield 'Employment, sex', dummies(d, ['AGEP', 'SCHL'], ['MAR', 'RAC1P', 'DIS', 'ESP', 'MIG', 'CIT', 'MIL', 'ANC', 'NATIVITY', 'DEAR', 'DEYE', 'DREM']), d.Female, (d.ESR == 1).astype(int), d.year, Y
    d = a[(a.AGEP > 16) & (a.PINCP > 100) & (a.WKHP > 0) & (a.Black >= 0)].reset_index(drop=True); d['OCC'] = d.OCCP.fillna(0).astype(float) // 1000
    yield 'Income, race', dummies(d, ['AGEP', 'SCHL', 'WKHP'], ['MAR', 'SEX', 'COW', 'OCC']), d.Black, (d.PINCP > 50000).astype(int), d.year, Y
    d = a[(a.AGEP > 16) & (a.PINCP > 100) & (a.WKHP > 0)].reset_index(drop=True); d['OCC'] = d.OCCP.fillna(0).astype(float) // 1000
    yield 'Income, sex', dummies(d, ['AGEP', 'SCHL', 'WKHP'], ['MAR', 'RAC1P', 'COW', 'OCC', 'NATIVITY']), d.Female, (d.PINCP > 50000).astype(int), d.year, Y
    del a; h = pd.read_csv(hmda_file(st), low_memory=False)
    num = ['loan_amount', 'income', 'loan_term', 'tract_minority_population_percent', 'tract_to_msa_income_percentage']
    cat = ['loan_type', 'lien_status', 'debt_to_income_ratio', 'occupancy_type', 'applicant_age', 'total_units',
           'conforming_loan_limit', 'derived_loan_product_type', 'business_or_commercial_purpose']
    for label, col, one, zero in [('Loans, race', 'derived_race', 'Black or African American', 'White'), ('Loans, sex', 'derived_sex', 'Female', 'Male')]:
        d = h[h[col].isin([one, zero])]
        d = d.sample(frac=1, random_state=0).groupby('activity_year').head(60000).reset_index(drop=True)
        M = d[num].apply(pd.to_numeric, errors='coerce'); M = M.fillna(M[d.activity_year <= 2019].median())
        X = pd.concat([M, pd.get_dummies(d[cat].astype(str), drop_first=True)], axis=1).astype(float)
        yield label, X, (d[col] == one).astype(int), (d.action_taken == 1).astype(int), d.activity_year, ((2018, 2019), 2020, 2021, 2022)

def counts(p, y, g, batch):
    return np.bincount(batch * 8 + (1 - y) * 4 + g * 2 + p, minlength=8 * 24).reshape(24, 2, 2, 2).astype(np.int32)

def one(st, si, name, X, g, y, yr, Y, ci, cond, s, b):
    warnings.filterwarnings('ignore')
    g = np.asarray(g); y = np.asarray(y); yr = np.asarray(yr); sd = CODE[st]
    ib, it, iff = np.flatnonzero(np.isin(yr, Y[0])), np.flatnonzero(yr == Y[1]), np.flatnonzero(np.isin(yr, Y[2:]))
    batch = np.random.default_rng([sd, si, 99]).integers(0, 12, len(iff)) + 12 * (yr[iff] == Y[3])      # real year order: 12 batches a year
    rng = np.random.default_rng([sd, si, b]); prng = np.random.default_rng([sd, si, b, ci, 7])
    perm = rng.permutation(ib); hold, rest = perm[:len(ib) // 4], perm[len(ib) // 4:]; pool = np.concatenate([hold, it])
    train = rng.choice(rest, size=min(len(rest), 10000), replace=True)
    Xc = X.copy(); ytr = y.copy(); donors = ib[y[ib] == 0]
    if cond in ('flip', 'proxy'): ytr[(g == 1) & (y == 1) & (prng.random(len(y)) < s)] = 0
    if cond == 'remove': train = train[~((g[train] == 1) & (y[train] == 1) & (prng.random(len(train)) < s))]
    if cond == 'proxy': Xc['_proxy'] = np.where(prng.random(len(g)) < .1, 1 - g, g).astype(float)
    if cond == 'fault':
        hit = np.concatenate([it, iff]); hit = hit[(g[hit] == 1) & (prng.random(len(hit)) < s)]
        Xc.iloc[hit] = X.iloc[prng.choice(donors, len(hit))].values
    sc = StandardScaler().fit(Xc.iloc[train]); Xs = pd.DataFrame(sc.transform(Xc), columns=Xc.columns)
    swaps = {}
    if cond == 'clean':
        for f in FAULTS[1:]:
            frng = np.random.default_rng([sd, si, b, int(f * 10), 11]); h = (g[iff] == 1) & (frng.random(len(iff)) < f)
            swaps[f] = (h, frng.choice(donors, int(h.sum())))
    rows, arrays = [], {}
    for ki, kind in enumerate(KINDS):
        Z = Xs if kind == 'logistic' else Xc
        eg = ExponentiatedGradient(base(kind), EqualizedOdds(), eps=0.02, max_iter=20)
        eg.fit(Z.iloc[train], ytr[train], sensitive_features=g[train])
        egp = lambda A: np.asarray(eg.predict(A, random_state=0)).astype(int)
        rep = egp(Z)
        for wg in (True, False):
            mrng = np.random.default_rng([sd, si, b, ci, ki, int(wg)])
            Zg = Z
            if wg: Zg = Z.copy(); Zg['_group'] = g
            model = base(kind).fit(Zg.iloc[train], ytr[train]); pred = model.predict(Zg); used, revised = Zg, False
            key = f'{st}|{name}|{cond}|{b}|{kind}|{int(wg)}'
            row = dict(state=st, setting=name, cond=cond, strength=s, boot=b, kind=kind, with_group=wg, key=key)
            row.update(stats(pred[hold], y[hold], g[hold], mrng, 'o_h_')); row.update(stats(pred[iff], y[iff], g[iff], mrng, 'o_f_'))
            if wg:
                F = Zg.iloc[hold].copy(); F['_group'] = 1 - F['_group']
                if np.mean(model.predict(F) != pred[hold]) > .05:
                    revised = True; model = base(kind).fit(Z.iloc[train], ytr[train]); pred = model.predict(Z); used = Z
            row['revised'] = revised
            for tag, p, inp, how in (('m', pred, used, model.predict), ('r', rep, Z, egp)):
                for t, ix in (('h', hold), ('t', it), ('p', pool), ('f', iff)):
                    row.update(stats(p[ix], y[ix], g[ix], mrng, f'{tag}_{t}_'))
                if cond == 'clean':
                    for f in FAULTS:
                        q = p[iff].astype(int)
                        if f:
                            h, don = swaps[f]; A = inp.iloc[iff[h]].copy(); A[Xc.columns] = Z.iloc[don].values
                            q = q.copy(); q[h] = np.asarray(how(A)).astype(int)
                        arrays[f'{key}|{tag}|{f}'] = counts(q, y[iff], g[iff], batch)
            rows.append(row)
    return rows, arrays

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for st in sys.argv[1:]:
        if os.path.exists(os.path.join(OUT, f'{st}_counts.npz')): continue
        def jobs():
            for si, S in enumerate(settings(st)):
                for b in range(NB):
                    for ci, (c, s) in enumerate(CONDS): yield delayed(one)(st, si, *S, ci, c, s, b)
        rows, arrays = [], {}
        for r, a in Parallel(n_jobs=2, pre_dispatch=2, return_as='generator')(jobs()):
            rows += r; arrays.update(a); print(st, r[0]['setting'], r[0]['cond'], r[0]['boot'], flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f'{st}_models.csv'), index=False)
        np.savez_compressed(os.path.join(OUT, f'{st}_counts.npz'), **arrays); print(st, 'finished', len(rows), flush=True)
