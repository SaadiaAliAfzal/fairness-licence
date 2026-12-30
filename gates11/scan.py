"""Risk-budgeted scan monitor.
After each batch t, every window of batches that ends at t is checked. For each true outcome, the rate difference between the
groups is tested against the limit L (score test: variance under a true difference of exactly L). The model is withdrawn when the
largest score passes z(alpha, T), the 1-alpha quantile of the same maximum for Gaussian noise over a review period of T batches and
two outcomes. alpha comes from the risk level. The false-alarm rate is therefore approximate, not exact."""
from functools import lru_cache
import numpy as np

@lru_cache(None)
def critical(T, alpha, n=400000, seed=5):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n // 50000):
        W = np.concatenate([np.zeros((50000, 2, 1)), np.cumsum(rng.standard_normal((50000, 2, T)), -1)], -1)
        m = np.full(50000, -9.)
        for t in range(1, T + 1):
            m = np.maximum(m, ((W[..., t:t + 1] - W[..., :t]) / np.sqrt(t - np.arange(t))).max((-1, -2)))
        out.append(m)
    return float(np.quantile(np.concatenate(out), 1 - alpha))

def scores(C, L):
    """C[batch, outcome, group, decision] -> largest score after each batch."""
    cs = np.concatenate([np.zeros((1,) + C.shape[1:]), np.cumsum(C, 0)]); out = np.full(len(C), -np.inf)
    for t in range(1, len(C) + 1):
        W = cs[t] - cs[:t]; n = W.sum(-1); x = W[..., 1]; N = n.sum(-1)
        r = x / np.maximum(n, 1); d = r[..., 1] - r[..., 0]
        hi = np.where(d >= 0, 1, 0)                               # group with the higher rate
        nh = np.where(hi == 1, n[..., 1], n[..., 0]); nl = N - nh
        pl = np.clip(x.sum(-1) / np.maximum(N, 1) - L * nh / np.maximum(N, 1), 0, 1 - L); ph = pl + L
        var = ph * (1 - ph) / np.maximum(nh, 1) + pl * (1 - pl) / np.maximum(nl, 1)
        ok = (np.minimum(nh, nl) >= 30) & (var > 0)
        z = np.where(ok, (np.abs(d) - L) / np.sqrt(np.where(var > 0, var, 1)), -np.inf)
        out[t - 1] = z.max()
    return out

def first_alarm(C, L, alpha):
    hit = np.flatnonzero(scores(C, L) > critical(len(C), alpha)); return int(hit[0]) if len(hit) else None
