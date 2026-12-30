"""Applies the release rules of Protocol_improved_gates.md to a table of model results, at any limit."""
import os
import numpy as np, pandas as pd

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '')
LEVEL = {'Commute, sex': .15, 'Coverage, race': .10, 'Employment, sex': .10,
         'Income, race': .05, 'Loans GA, race': .05, 'Loans GA, sex': .05}
RULES = ['One-time', 'Toolkit', 'Toolkit twice', 'Original gates', 'Strict', 'Improved gates']
PLANTED = ['flip', 'remove', 'proxy', 'fault']

def decide(m, L):
    """For each rule: (released, gap in the later period of the released version)."""
    L = np.broadcast_to(L, len(m))
    v = lambda p, t, c: m[f'{p}_{t}_{c}'].values
    keeps = v('r', 'h', 'bacc') >= .95 * v('m', 'h', 'bacc')
    def pick(a, b):
        b = b & ~a
        return a | b, np.where(a, v('m', 'f', 'gap'), np.where(b, v('r', 'f', 'gap'), np.nan))
    none = np.zeros(len(m), bool)
    out = {'One-time': (v('o', 'h', 'gap') <= L, np.where(v('o', 'h', 'gap') <= L, v('o', 'f', 'gap'), np.nan)),
           'Toolkit': pick(none, v('r', 'h', 'gap') <= L),
           'Toolkit twice': pick(none, (v('r', 'h', 'gap') <= L) & (v('r', 't', 'gap') <= L))}
    cert = lambda p, t: (v(p, t, 'cell') >= 30) & (v(p, t, 'hi') <= L)
    fail = v('m', 'h', 'lo') > L
    out['Original gates'] = pick(cert('m', 'h') & cert('m', 't'), fail & (v('m', 'h', 'cell') >= 30) & cert('r', 'h') & cert('r', 't') & keeps)
    strict = lambda p: cert(p, 't') & (v(p, 'h', 'gap') <= L)
    out['Strict'] = pick(strict('m'), strict('r') & keeps)
    enough = lambda p: (v(p, 'h', 'cell') >= 30) & (v(p, 't', 'cell') >= 30)
    imp = lambda p: enough(p) & cert(p, 'p') & (v(p, 't', 'gap') <= L)
    out['Improved gates'] = pick(imp('m'), imp('r') & keeps)
    return out

def summary(m, L, mask=None):
    L = np.broadcast_to(L, len(m)); keep = np.ones(len(m), bool) if mask is None else np.asarray(mask)
    fair = m.o_f_gap.values <= L
    rows = []
    for r, (rel, gap) in decide(m, L).items():
        rel = rel & keep; bad = rel & (gap > L)
        rows.append(dict(rule=r, candidates=int(keep.sum()), released=int(rel.sum()), unfair=int(bad.sum()),
                         unfair_pct=round(100 * bad.sum() / max(1, rel.sum()), 1),
                         fair_candidates=int((fair & keep).sum()), fair_released=int((fair & rel).sum()),
                         fair_pct=round(100 * (fair & rel).sum() / max(1, (fair & keep).sum()), 1)))
    return pd.DataFrame(rows).set_index('rule')

def verdicts(m):
    own = m.setting.map(LEVEL).values; pl = m.cond.isin(PLANTED).values
    s = summary(m, own, pl); i = s.loc['Improved gates']; I = 'Improved gates'
    f1 = i.unfair_pct <= 10 and i.unfair_pct < s.unfair_pct['One-time'] and i.unfair_pct < s.unfair_pct['Toolkit']
    f2 = i.fair_released >= .5 * i.fair_candidates
    f3 = {}
    for l in (.10, .15):
        t = summary(m, l, pl); f3[l] = bool(t.unfair_pct[I] < t.unfair_pct['Toolkit'] and t.fair_released[I] >= .8 * t.fair_released['Toolkit'])
    f4 = 0
    for k in LEVEL:
        t = summary(m, own, pl & (m.setting == k).values)
        f4 += int(t.released[I] > 0 and t.unfair[I] / t.released[I] < t.unfair['One-time'] / max(1, t.released['One-time']))
    return dict(F1=bool(f1), F2=bool(f2), F3=f3, F4=f'{f4} of 6, met={f4 >= 4}')

if __name__ == '__main__':
    pd.set_option('display.width', 200)
    m = pd.read_csv(HERE + 'out_fresh.csv'); own = m.setting.map(LEVEL).values; pl = m.cond.isin(PLANTED).values
    print('Planted bias, own limits'); print(summary(m, own, pl).to_string())
    for c in ['clean', 'audit'] + PLANTED: print('\n' + c); print(summary(m, own, (m.cond == c).values).to_string())
    for k in LEVEL: print('\n' + k, LEVEL[k]); print(summary(m, own, pl & (m.setting == k).values).to_string())
    for l in (.15, .10, .05, .03): print('\nall settings at', l); print(summary(m, l, pl).to_string())
    print('\nCriteria', verdicts(m))
