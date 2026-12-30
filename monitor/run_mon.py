"""Trains the models, records the release-gate statistics and, for the period after release, monthly counts of
(true outcome, group, decision) under no fault and under a record fault that can be switched on after release.
Usage: python run_mon.py dev|texas|ny"""
import os, sys, warnings
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds
from gates import base, stats, KINDS
D = os.path.join(os.environ.get('NY_DIR') or os.path.join(HERE, 'data'), '')
OUT = os.environ.get('OUT_DIR') or os.path.join(HERE, 'out')
LEVEL = {'Commute, sex': .15, 'Coverage, race': .10, 'Employment, sex': .10, 'Income, race': .05, 'Loans, race': .05,
         'Loans, sex': .05, 'NY pretrial, race': .03}
FAULTS = (0.0, 0.2, 0.4, 0.6)
CONDS = {'dev': [('clean', 0.0)], 'texas': [('clean', 0.0)], 'ny': [('clean', 0.0)]}   # faults are switched on after release

def dummies(d, num, cat):
    N = d[num].apply(pd.to_numeric, errors='coerce').fillna(-1)
    return pd.concat([N, pd.get_dummies(d[cat].fillna(-1).astype(int).astype(str), drop_first=True)], axis=1).astype(float)

def survey_and_loans(acs_file, hmda_file):
    """The six settings of fresh.py, for the state whose files are given. After-release cases are put into 24 random batches."""
    a = pd.read_csv(acs_file, low_memory=False)
    a['Black'] = np.where(a.RAC1P == 2, 1, np.where(a.RAC1P == 1, 0, -1)); a['Female'] = (a.SEX == 2).astype(int)
    def cut(d, X, g, y): return X, g, y, d.year <= 2017, d.year == 2018, d.year >= 2019
    d = a[(a.AGEP > 16) & (a.ESR == 1) & a.JWMNP.notna()].reset_index(drop=True)
    yield ('Commute, sex', *cut(d, dummies(d, ['AGEP', 'SCHL', 'POVPIP'], ['MAR', 'RAC1P', 'DIS', 'ESP', 'MIG', 'CIT', 'PUMA']), d.Female, (d.JWMNP <= 20).astype(int)))
    d = a[(a.AGEP < 65) & (a.PINCP <= 30000) & (a.Black >= 0)].reset_index(drop=True)
    yield ('Coverage, race', *cut(d, dummies(d, ['AGEP', 'SCHL', 'PINCP'], ['MAR', 'SEX', 'DIS', 'ESP', 'CIT', 'MIG', 'MIL', 'ANC', 'NATIVITY', 'DEAR', 'DEYE', 'DREM', 'ESR', 'FER']), d.Black, (d.PUBCOV == 1).astype(int)))
    d = a[(a.AGEP > 16) & (a.AGEP < 90)].reset_index(drop=True)
    yield ('Employment, sex', *cut(d, dummies(d, ['AGEP', 'SCHL'], ['MAR', 'RAC1P', 'DIS', 'ESP', 'MIG', 'CIT', 'MIL', 'ANC', 'NATIVITY', 'DEAR', 'DEYE', 'DREM']), d.Female, (d.ESR == 1).astype(int)))
    d = a[(a.AGEP > 16) & (a.PINCP > 100) & (a.WKHP > 0) & (a.Black >= 0)].reset_index(drop=True)
    d['OCC'] = d.OCCP.fillna(0).astype(float) // 1000
    yield ('Income, race', *cut(d, dummies(d, ['AGEP', 'SCHL', 'WKHP'], ['MAR', 'SEX', 'COW', 'OCC']), d.Black, (d.PINCP > 50000).astype(int)))
    h = pd.read_csv(hmda_file, low_memory=False)
    num = ['loan_amount', 'income', 'loan_term', 'tract_minority_population_percent', 'tract_to_msa_income_percentage']
    cat = ['loan_type', 'lien_status', 'debt_to_income_ratio', 'occupancy_type', 'applicant_age', 'total_units',
           'conforming_loan_limit', 'derived_loan_product_type', 'business_or_commercial_purpose']
    for label, col, one, zero in [('Loans, race', 'derived_race', 'Black or African American', 'White'), ('Loans, sex', 'derived_sex', 'Female', 'Male')]:
        d = h[h[col].isin([one, zero])]
        d = d.groupby('activity_year').sample(60000, random_state=0).reset_index(drop=True)
        b = d.activity_year <= 2019
        M = d[num].apply(pd.to_numeric, errors='coerce'); M = M.fillna(M[b].median())
        X = pd.concat([M, pd.get_dummies(d[cat].astype(str), drop_first=True)], axis=1).astype(float)
        yield label, X, (d[col] == one).astype(int), (d.action_taken == 1).astype(int), b, d.activity_year == 2020, d.activity_year >= 2021

def new_york():
    d = pd.read_csv(D + 'ny.csv.gz', low_memory=False)
    cat = ['arr_sex', 'arr_class', 'arr_vfo', 'arr_firearm', 'arr_region', 'arrest_type', 'pvfo_cnt', 'pnonvfo_cnt', 'pmisd_cnt',
           'pfireconv_yn', 'pfirearr_yn', 'prearraign_bw_2yrs', 'prearraign_bw_5yrs', 'pend_vfo', 'pend_nonvfo', 'pend_misd']
    X = pd.concat([d[['arr_age']].fillna(d.arr_age.median()), pd.get_dummies(d[cat].astype(str), drop_first=True)], axis=1).astype(float)
    month = ((d.larg_yr - 2021) * 12 + d.larg_mo - 1).astype(int).values
    later = (d.larg_yr >= 2021).values
    yield ('NY pretrial, race', X, (d.arr_re_combi == 'Black').astype(int), 1 - d.rearrest, d.larg_yr == 2019, d.larg_yr == 2020, later), month[later]

def all_settings(which):
    if which == 'ny':
        yield from new_york(); return
    if which == 'dev':
        files = (os.path.join(HERE, 'data', 'acs_ga_raw.csv'), os.path.join(HERE, 'data', 'hmda_ga_2018_2022.csv'))
        if not os.path.exists(files[0]):
            files = tuple(os.path.join(HERE, '..', 'fresh_test', 'data', os.path.basename(f)) for f in files)
    else:
        files = (os.path.join(HERE, 'data', 'acs_tx.csv.gz'), os.path.join(HERE, 'data', 'hmda_tx.csv.gz'))
    for si, s in enumerate(survey_and_loans(*files)):
        n = int(np.asarray(s[6]).sum())
        yield s, np.random.default_rng([si, 99]).integers(0, 24, n)

def counts(p, y, g, month, T):
    """[month, outcome (1, 0), group (0, 1), decision (0, 1)]"""
    idx = month * 8 + (1 - y) * 4 + g * 2 + p
    return np.bincount(idx, minlength=8 * T).reshape(T, 2, 2, 2).astype(np.int32)

def one(which, si, name, X, g, y, build, trial, later, month, ci, cond, s, b):
    warnings.filterwarnings('ignore')
    X = X.reset_index(drop=True); g = np.asarray(g); y = np.asarray(y)
    ib, it, iff = [np.flatnonzero(np.asarray(m)) for m in (build, trial, later)]
    T = int(month.max()) + 1
    rng = np.random.default_rng([si, b]); prng = np.random.default_rng([si, b, ci, 7])
    perm = rng.permutation(ib); hold, rest = perm[:len(ib) // 4], perm[len(ib) // 4:]
    train = rng.choice(rest, size=min(len(rest), 10000), replace=True)
    Xc = X.copy(); ytr = y.copy(); yaud = y.copy()
    if cond in ('flip', 'proxy', 'audit'):
        bad = (g == 1) & (y == 1) & (prng.random(len(y)) < s); ytr[bad] = 0
        if cond == 'audit': yaud[bad] = 0
    if cond == 'remove':
        train = train[~((g[train] == 1) & (y[train] == 1) & (prng.random(len(train)) < s))]
    if cond == 'proxy':
        Xc['_proxy'] = np.where(prng.random(len(g)) < .1, 1 - g, g).astype(float)
    sc = StandardScaler().fit(Xc.iloc[train])
    Xs = pd.DataFrame(sc.transform(Xc), columns=Xc.columns)
    donors = ib[y[ib] == 0]
    faults = FAULTS if which != 'ny' else (0.0,)
    swaps = {}                       # later-period inputs after a record fault of strength f (same cases for every model)
    for f in faults[1:]:
        frng = np.random.default_rng([si, b, int(f * 10), 11])
        hit = (g[iff] == 1) & (frng.random(len(iff)) < f)
        swaps[f] = (hit, frng.choice(donors, int(hit.sum())))
    rows, arrays = [], {}
    for ki, kind in enumerate(KINDS):
        for wg in (True, False):
            mrng = np.random.default_rng([si, b, ci, ki, int(wg)])
            Z = Xs if kind == 'logistic' else Xc
            Zg = Z.copy()
            if wg: Zg['_group'] = g
            model = base(kind).fit(Zg.iloc[train], ytr[train]); pred = model.predict(Zg)
            used, revised = Zg, False
            if wg:
                F = Zg.iloc[hold].copy(); F['_group'] = 1 - F['_group']
                if np.mean(model.predict(F) != pred[hold]) > .05:
                    revised = True; model = base(kind).fit(Z.iloc[train], ytr[train]); pred = model.predict(Z); used = Z
            eg = ExponentiatedGradient(base(kind), EqualizedOdds(), eps=0.02, max_iter=20)
            eg.fit(Z.iloc[train], ytr[train], sensitive_features=g[train])
            rep = np.asarray(eg.predict(Z, random_state=0)).astype(int)
            key = f'{name}|{cond}|{s}|{b}|{kind}|{int(wg)}'
            row = dict(setting=name, cond=cond, strength=s, boot=b, kind=kind, with_group=wg, revised=revised, key=key)
            for tag, p, mdl, inp, how in (('m', pred, model, used, lambda A: model.predict(A)),
                                          ('r', rep, eg, Z, lambda A: np.asarray(eg.predict(A, random_state=0)))):
                row.update(stats(p[hold], yaud[hold], g[hold], mrng, tag + '_h_'))
                row.update(stats(p[it], yaud[it], g[it], mrng, tag + '_t_'))
                pool = np.concatenate([hold, it]); row.update(stats(p[pool], yaud[pool], g[pool], mrng, tag + '_p_'))
                row.update(stats(p[iff], y[iff], g[iff], mrng, tag + '_f_'))
                for f in faults:
                    q = p[iff].astype(int)
                    if f:
                        hit, don = swaps[f]
                        A = inp.iloc[iff[hit]].copy(); cols = Xc.columns
                        A[cols] = (Xs if kind == 'logistic' else Xc).iloc[don].values
                        q = q.copy(); q[hit] = how(A).astype(int)
                    arrays[f'{key}|{tag}|{f}'] = counts(q, y[iff], g[iff], month, T)
            rows.append(row)
    return rows, arrays

if __name__ == '__main__':
    which = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    jobs = ((which, si, *s, month, ci, c, st, b) for si, (s, month) in enumerate(all_settings(which))
            for b in range(3) for ci, (c, st) in enumerate(CONDS[which]))
    rows, arrays = [], {}
    for k, (r, a) in enumerate(Parallel(n_jobs=2, pre_dispatch=2, return_as='generator')(delayed(one)(*j) for j in jobs)):
        rows += r; arrays.update(a); print(which, 'job', k + 1, 'done', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'{which}_models.csv'), index=False)
    np.savez_compressed(os.path.join(OUT, f'{which}_counts.npz'), **arrays)
    print('finished', len(rows), 'models')
