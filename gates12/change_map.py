"""Which variable changed? Compares a model with its approved version person by person and finds the variable that best explains
where the odds of approval moved. The published map (causal_map.py) then says which path from sex that variable lies on and whether
the path is called unfair there."""
import numpy as np, pandas as pd
PATHS = ('direct', 'marital', 'education', 'job'); UNFAIR = ('direct', 'marital')

def blocks(d):
    """One category code per person for each variable of the map."""
    f = lambda *a: pd.factorize(pd.Series(list(zip(*a))))[0]
    hours = np.digitize(d.WKHP.values, [20, 35, 45])
    return dict(direct=(d.SEX.values == 2).astype(int), marital=pd.factorize(d.MAR.values)[0], education=np.digitize(d.SCHL.fillna(0).values, [16, 18, 20, 21, 22]),
                job=f(d.OCC.values, hours))

def explained(code, y, folds=5, seed=0):
    """Cross-validated share of the variance of y explained by the category means."""
    n = len(y); fold = np.random.default_rng(seed).integers(0, folds, n); pred = np.zeros(n); k = code.max() + 1
    for q in range(folds):
        tr = fold != q; s = np.bincount(code[tr], y[tr], k); c = np.bincount(code[tr], minlength=k); mu = y[tr].mean()
        pred[~tr] = ((s + 20 * mu) / (c + 20))[code[~tr]]
    return 1 - np.mean((y - pred) ** 2) / np.var(y) if np.var(y) > 0 else 0.0

def logit(p): p = np.clip(p, .01, .99); return np.log(p / (1 - p))

def moved(p_before, p_after, B):
    """Variance of the change in log-odds that each variable explains."""
    y = logit(p_before) - logit(p_after); return pd.Series({k: max(explained(B[k], y), 0) * np.var(y) for k in PATHS})

def name_change(p_approved, p_now, p_twin, B, times=2.5, lead=1.25, least=.02):
    """p_twin: the approved model trained again on other people from the same data, so that p_approved against p_twin shows the change
    expected by chance. A path is named if its variable explains the largest change beyond chance, at least `least`, at least `times` its
    chance value and at least `lead` times the runner-up; otherwise 'unclear'."""
    now, chance = moved(p_approved, p_now, B), moved(p_approved, p_twin, B); x = (now - chance).sort_values(ascending=False); k = x.index[0]
    ok = now[k] >= times * chance[k] and x.iloc[0] >= lead * max(x.iloc[1], 1e-12) and x.iloc[0] >= least
    return (k if ok else 'unclear'), {**{f'now_{a}': now[a] for a in PATHS}, **{f'chance_{a}': chance[a] for a in PATHS}}
