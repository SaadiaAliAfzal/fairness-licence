"""Apply the five release rules to the model results, at any limit."""
import numpy as np, pandas as pd

import os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '')
LEVEL = {'Bank': 0.15, 'OULAD': 0.10, 'Arrests': 0.05, 'HMDA': 0.05, 'COMPAS': 0.03}
RULES = ['One-time', 'Toolkit', 'Gates 1-3', 'Gates 1-4', 'Pooled']

def load():
    parts = []
    for f in ('out_models.csv', 'out_models_new.csv'):
        try: parts.append(pd.read_csv(D + f))
        except FileNotFoundError: pass
    m = pd.concat(parts, ignore_index=True)
    m['data'] = m.setting.str.split(',').str[0]
    return m

def decide(m, L):
    """For each rule: released (bool) and the later gap of what was released (else NaN)."""
    L = np.broadcast_to(L, len(m))
    out = pd.DataFrame(index=m.index)
    def put(name, rel_m, rel_r, mf, rf):
        rel = rel_m | rel_r
        out[name] = rel
        out[name + ' gap'] = np.where(rel_m, m[mf], np.where(rel_r, m[rf], np.nan))
    none = np.zeros(len(m), bool)
    put('One-time', (m.o_h_gap <= L).values, none, 'o_f_gap', 'o_f_gap')
    put('Toolkit', none, (m.r_h_gap <= L).values, 'm_f_gap', 'r_f_gap')
    def gates(tag):
        h = lambda p, c: m[f'{p}_{tag}_{c}'].values
        ok_m = (h('m', 'cell') >= 30) & (h('m', 'hi') <= L)
        ok_r = (h('m', 'cell') >= 30) & (h('m', 'lo') > L) & (h('r', 'cell') >= 30) & (h('r', 'hi') <= L) & (h('r', 'bacc') >= .95 * h('m', 'bacc'))
        return ok_m, ok_r
    a, b = gates('h')
    put('Gates 1-3', a, b, 'm_f_gap', 'r_f_gap')
    ta = (m.m_t_cell >= 30).values & (m.m_t_hi.values <= L)
    tb = (m.r_t_cell >= 30).values & (m.r_t_hi.values <= L)
    put('Gates 1-4', a & ta, b & tb, 'm_f_gap', 'r_f_gap')
    pa, pb = gates('p')
    put('Pooled', pa, pb, 'm_f_gap', 'r_f_gap')
    return out

def summary(m, L, mask=None):
    """Counts per rule. 'unfair'/'fair' refer to the model as built (o_f_gap)."""
    L = np.broadcast_to(L, len(m)); d = decide(m, L)
    keep = np.ones(len(m), bool) if mask is None else np.asarray(mask)
    unfair = m.o_f_gap.values > L
    rows = []
    for r in RULES:
        rel = d[r].values & keep; bad = rel & (d[r + ' gap'].values > L)
        rows.append(dict(rule=r, candidates=int(keep.sum()), released=int(rel.sum()), unfair_released=int(bad.sum()),
                         unfair_candidates=int((unfair & keep).sum()), stopped_or_fixed=int((unfair & keep & ~bad).sum()),
                         fair_candidates=int((~unfair & keep).sum()), fair_released=int((~unfair & rel).sum())))
    return pd.DataFrame(rows)
