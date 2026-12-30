"""95% bootstrap ranges for the release and monitoring results: the 28 region-setting pairs are drawn again 10,000 times. Usage: python intervals.py"""
import os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, '..'); sys.path.insert(0, G)
import numpy as np, pandas as pd
import score_v2 as S
m = pd.concat([S.load(s)[0] for s in S.TEST], ignore_index=True); cl = (m.state + '|' + m.setting).values; U = np.unique(cl); Q = {}
ci = lambda v: ' to '.join(f'{x:.1f}' for x in np.percentile(v, [2.5, 97.5]))
B = np.random.default_rng(1).integers(0, len(U), (10000, len(U)))
print('Unfair approvals (%), range over', len(U), 'region-setting pairs')
for r in S.RULES + S.PARTS:
    x = S.answers(m, r); a = (x.answer != 'hold').values; u = a & x.clear.values; t = np.array([[a[cl == c].sum(), u[cl == c].sum()] for c in U])
    Q[r] = 100 * t[B][:, :, 1].sum(1) / t[B][:, :, 0].sum(1); print(f'  {r}: {100 * t[:, 1].sum() / t[:, 0].sum():.1f} ({ci(Q[r])})')
for r in S.RULES[:3]: print(f'  {r} minus full: {ci(Q[r] - Q[S.FULL])}')
r = pd.read_csv(os.path.join(G, 'out', 'test_monitor.csv')); r = r[r['size'] == 1]; r['c'] = r.state + '|' + r.setting; V = np.unique(r.c)
e = r.pivot_table(index='c', columns='method', values='exposed', aggfunc='sum').loc[V]; un = r[r.method == 'No monitoring'].groupby('c').unfair.sum().loc[V].values
B = np.random.default_rng(2).integers(0, len(V), (10000, len(V))); den = un[B].sum(1); W = {k: 100 * e[k].values[B].sum(1) / den for k in e}
print('Undetected unfair time (%), range over', len(V), 'pairs with an approved model')
for k in e: print(f'  {k}: {100 * e[k].sum() / un.sum():.1f} ({ci(W[k])})')
print('  Tuned check minus scan with early warning:', ci(W['Tuned check'] - W['Scan with early warning'])); print('  Betting test minus scan:', ci(W['Betting test'] - W['Risk-budgeted scan']))
from scan import critical; print('Critical values of the scan for 1%, 5%, 10%:', [round(critical(24, a), 2) for a in (.01, .05, .10)])
