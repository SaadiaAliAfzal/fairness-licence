"""Risk-tiered fairness gates with planted bias, as fixed in Protocol_risk_gates.md."""
import os, warnings, itertools, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '')
NB = 5  # resamples per setting
KINDS = ('logistic', 'tree', 'boosted')
CONDS = [('clean', 0.0)] + [(c, s) for c in ('flip', 'remove', 'proxy', 'fault', 'audit') for s in (0.2, 0.4, 0.6)]

def settings():
    a = pd.read_csv(R + 'data/arrests.csv')
    X = pd.get_dummies(a[['age', 'sex', 'employed', 'citizen', 'checks']], drop_first=True).astype(float)
    yield ('Arrests, colour', X, (a.colour == 'Black').astype(int), (a.released == 'Yes').astype(int),
           a.year <= 1999, a.year == 2000, a.year >= 2001)
    o = pd.read_csv(R + 'data/oulad.csv')
    y = o.final_result.isin(['Pass', 'Distinction']).astype(int)
    p = o.code_presentation
    cols = ['code_module', 'gender', 'region', 'highest_education', 'imd_band', 'age_band',
            'num_of_prev_attempts', 'studied_credits', 'disability']
    for label, col, val in [('OULAD, disability', 'disability', 'Y'), ('OULAD, gender', 'gender', 'F')]:
        X = pd.get_dummies(o[[c for c in cols if c != col]], drop_first=True).astype(float)
        yield label, X, (o[col] == val).astype(int), y, p.isin(['2013B', '2013J']), p == '2014B', p == '2014J'
    c = pd.read_csv(R + 'data/compas.csv')
    c = c[c.days_b_screening_arrest.between(-30, 30) & (c.is_recid != -1) & (c.c_charge_degree != 'O')
          & (c.score_text != 'N/A') & c.race.isin(['African-American', 'Caucasian'])]
    c = c[pd.to_datetime(c.compas_screening_date) <= '2014-04-01']
    c = c.sort_values(['compas_screening_date', 'id']).reset_index(drop=True)
    y = (c.two_year_recid == 0).astype(int)
    pos = np.arange(len(c)) / len(c)
    cols = ['age', 'priors_count', 'juv_fel_count', 'juv_misd_count', 'juv_other_count', 'c_charge_degree', 'sex', 'race']
    for label, col, val in [('COMPAS, race', 'race', 'African-American'), ('COMPAS, sex', 'sex', 'Female')]:
        X = pd.get_dummies(c[[k for k in cols if k != col]], drop_first=True).astype(float)
        yield label, X, (c[col] == val).astype(int), y, pd.Series(pos < .5), pd.Series((pos >= .5) & (pos < .7)), pd.Series(pos >= .7)

def base(kind):
    if kind == 'logistic':
        return LogisticRegression(class_weight='balanced', max_iter=2000)
    if kind == 'tree':
        return DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=0)
    return HistGradientBoostingClassifier(max_iter=50, max_depth=3, class_weight='balanced', random_state=0)

def bal_acc(p, y):
    return (p[y == 1].mean() + (1 - p[y == 0].mean())) / 2

def stats(p, y, g, rng, tag):
    rates, ns = [], []
    for lab in (1, 0):
        for grp in (0, 1):
            m = (y == lab) & (g == grp); ns.append(int(m.sum())); rates.append(p[m].mean() if m.any() else 0.0)
    ns, rates = np.array(ns), np.array(rates)
    d = rng.binomial(ns, rates, size=(2000, 4)) / np.maximum(ns, 1)
    lo, hi = np.percentile(np.maximum(abs(d[:, 0]-d[:, 1]), abs(d[:, 2]-d[:, 3])), [5, 95])
    return {tag+'gap': max(abs(rates[0]-rates[1]), abs(rates[2]-rates[3])), tag+'lo': lo, tag+'hi': hi,
            tag+'cell': int(ns.min()), tag+'bacc': bal_acc(p, y)}

def one_setting_cond(si, name, X, g, y, build, trial, future, ci, cond, s):
    warnings.filterwarnings('ignore')
    X = X.reset_index(drop=True); g = np.asarray(g); y = np.asarray(y)
    ib, it, iff = [np.flatnonzero(np.asarray(m)) for m in (build, trial, future)]
    rows = []
    for b in range(NB):
        rng = np.random.default_rng([si, b])                      # same split for every condition
        prng = np.random.default_rng([si, b, ci, 7])              # planting
        perm = rng.permutation(ib); hold, rest = perm[:len(ib)//4], perm[len(ib)//4:]
        train = rng.choice(rest, size=min(len(rest), 10000), replace=True)
        Xc = X.copy(); ytr = y.copy(); yaud = y.copy()
        if cond in ('flip', 'proxy', 'audit'):
            bad = (g == 1) & (y == 1) & (prng.random(len(y)) < s)  # same people flipped wherever they appear
            ytr[bad] = 0
            if cond == 'audit': yaud[bad] = 0
        if cond == 'remove':
            drop = (g[train] == 1) & (y[train] == 1) & (prng.random(len(train)) < s)
            train = train[~drop]
        if cond == 'proxy':
            Xc['_proxy'] = np.where(prng.random(len(g)) < .1, 1 - g, g).astype(float)
        if cond == 'fault':
            donors = ib[y[ib] == 0]
            hit = np.concatenate([it, iff]); hit = hit[(g[hit] == 1) & (prng.random(len(hit)) < s)]
            Xc.iloc[hit] = X.iloc[prng.choice(donors, len(hit))].values
        pool = np.concatenate([hold, it])
        sc = StandardScaler().fit(Xc.iloc[train])
        Xs = pd.DataFrame(sc.transform(Xc), columns=Xc.columns)
        for ki, kind in enumerate(KINDS):
            for wg in (True, False):
                mrng = np.random.default_rng([si, b, ci, ki, int(wg)])
                Z = Xs.copy() if kind == 'logistic' else Xc.copy()
                Zg = Z.copy()
                if wg: Zg['_group'] = g
                model = base(kind).fit(Zg.iloc[train], ytr[train])
                pred = model.predict(Zg)
                row = dict(setting=name, cond=cond, strength=s, boot=b, kind=kind, with_group=wg)
                row.update(stats(pred[hold], yaud[hold], g[hold], mrng, 'o_h_'))
                row.update(stats(pred[iff], y[iff], g[iff], mrng, 'o_f_'))
                revised = False
                if wg:
                    F = Zg.iloc[hold].copy(); F['_group'] = 1 - F['_group']
                    if np.mean(model.predict(F) != pred[hold]) > .05:
                        revised = True; pred = base(kind).fit(Z.iloc[train], ytr[train]).predict(Z)
                eg = ExponentiatedGradient(base(kind), EqualizedOdds(), eps=0.02, max_iter=20)
                eg.fit(Z.iloc[train], ytr[train], sensitive_features=g[train])
                rep = np.asarray(eg.predict(Z, random_state=0)).astype(int)
                row['revised'] = revised
                for tag, p in (('m', pred), ('r', rep)):
                    row.update(stats(p[hold], yaud[hold], g[hold], mrng, tag+'_h_'))
                    row.update(stats(p[it], yaud[it], g[it], mrng, tag+'_t_'))
                    row.update(stats(p[pool], yaud[pool], g[pool], mrng, tag+'_p_'))
                    row.update(stats(p[iff], y[iff], g[iff], mrng, tag+'_f_'))
                rows.append(row)
    return rows

