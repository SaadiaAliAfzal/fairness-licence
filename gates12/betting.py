"""After-release monitor for an error-rate gap limit L.

Cases arrive in batches (months). In each batch, among cases with the same true outcome, members of the two groups are
paired at random; D = decision(group 1) - decision(group 0) lies in [-1, 1]. Four one-sided null hypotheses are tested
(TPR and FPR, both directions): E[D] <= L. A bet 1 + lam (D - L), 0 < lam <= 1/(1+L), has expectation at most 1 under the
null, so the running product is a test supermartingale. It is mixed over a grid of lam, over restart months (so that a
fault that begins late is not masked by earlier evidence) and over the four hypotheses. By Ville's inequality the chance
that the mixture ever reaches 1/alpha, when every gap stays within L, is at most alpha. This is the betting construction
of Chugg et al. (2023) with a tolerance and restarts; it is not a new test."""
import numpy as np

GRID = np.array([.02, .05, .1, .2, .4, .8])

def pairs(p, y, g, rng):
    """D values of one batch, for true outcome 1 and 0."""
    out = []
    for lab in (1, 0):
        a, b = p[(y == lab) & (g == 1)], p[(y == lab) & (g == 0)]
        n = min(len(a), len(b))
        out.append(rng.permutation(a)[:n].astype(float) - rng.permutation(b)[:n] if n else np.zeros(0))
    return out

def logfactors(batches, L):
    """batches: list of [D_tpr, D_fpr]. Returns array (months, 4 hypotheses, grid) of log bet factors."""
    lam = GRID / (1 + L)
    F = np.zeros((len(batches), 4, len(lam)))
    for t, (dt, df) in enumerate(batches):
        for h, x in enumerate((dt, -dt, df, -df)):
            if len(x):
                c = np.array([(x == v).sum() for v in (-1., 0., 1.)], float)   # D takes three values
                F[t, h] = c @ np.log1p(np.outer(np.array([-1., 0., 1.]) - L, lam))
    return F

def log_e(F):
    """log of the mixture e-process after each month. Restart weight for month k is 1/(k(k+1))."""
    T = len(F); w = 1 / (np.arange(1, T + 1) * np.arange(2, T + 2))
    run = np.full((T,) + F.shape[1:], -np.inf)   # one process per restart month
    out = np.zeros(T)
    for t in range(T):
        run[t] = 0.0
        run[:t + 1] += F[t]
        x = run[:t + 1] + np.log(w[:t + 1])[:, None, None]
        m = x.max()
        live = np.exp(x - m).sum() / (F.shape[1] * F.shape[2])
        rest = 1 - w[:t + 1].sum()                # restarts not yet begun are worth 1
        out[t] = np.logaddexp(m + np.log(live), np.log(rest))
    return out

def first_alarm(logE, alpha):
    hit = np.flatnonzero(logE >= np.log(1 / alpha))
    return int(hit[0]) if len(hit) else None

def point_scores(P, window):
    """Repeated point check: excess-free gap over the last `window` months (inf = all months so far).
    P: list of (p, y, g) per month. Returns the gap after each month."""
    C = np.zeros((len(P), 2, 2, 2))   # month, outcome, group, (positives, n)
    for t, (p, y, g) in enumerate(P):
        for i, lab in enumerate((1, 0)):
            for gr in (0, 1):
                m = (y == lab) & (g == gr)
                C[t, i, gr] = p[m].sum(), m.sum()
    out = np.zeros(len(P))
    for t in range(len(P)):
        s = C[max(0, t + 1 - window) if window else 0:t + 1].sum(0)
        r = s[..., 0] / np.maximum(s[..., 1], 1)
        out[t] = np.abs(r[:, 1] - r[:, 0]).max()
    return out
