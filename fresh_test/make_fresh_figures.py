"""Draws the limit figure and the group-size figure of the paper from the saved results."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import analyse_fresh as af, analyse as an
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
m = pd.read_csv(os.path.join(HERE, 'out_fresh.csv')); pl = m.cond.isin(af.PLANTED).values
sw = pd.concat([af.summary(m, l, pl).reset_index().assign(limit=l) for l in np.round(np.arange(.02, .2001, .01), 2)])
STY = {'One-time': ('#B2452B', 'o', '-'), 'Toolkit': ('#C98A1B', 's', '--'), 'Toolkit twice': ('#5F8F6B', 'v', ':'), 'Original gates': ('#6A4C93', '^', '-.'), 'Improved gates': ('#1F4E79', 'D', '-')}
fig, axs = plt.subplots(2, 1, figsize=(3.3, 4), sharex=True)
for k, (c, mk, ls) in STY.items():
    q = sw[sw.rule == k]
    axs[0].plot(q.limit, q.unfair_pct.where(q.released >= 10), color=c, marker=mk, ls=ls, ms=3, lw=1.1, label=k); axs[1].plot(q.limit, q.fair_pct, color=c, marker=mk, ls=ls, ms=3, lw=1.1)
axs[0].set_ylabel('Unfair among released (%)'); axs[1].set_ylabel('Fair models released (%)'); axs[1].set_xlabel('Limit on the error-rate gap')
axs[0].legend(loc='lower center', bbox_to_anchor=(.45, 1), ncol=2); fig.savefig(os.path.join(HERE, 'fresh_limits.png')); plt.close(fig)
need = {.15: 131, .10: 295, .05: 1189, .03: 3281}; m1 = an.load()
A = m1.groupby('setting').m_h_cell.median().sort_values(); B = m.groupby('setting').m_h_cell.median().sort_values()
fig, ax = plt.subplots(figsize=(2.9, 3.1)); y = 0; names = []
for S, col, mk, lev in ((A, '#B2452B', 'o', lambda s: an.LEVEL[s.split(',')[0]]), (B, '#1F4E79', 'D', lambda s: af.LEVEL[s])):
    for s, v in S.items():
        n = need[lev(s)]; ax.plot([n, n], [y - .38, y + .38], 'k', lw=1.8); ax.plot(v, y, mk, color=col, ms=5); names.append((y, s)); y += 1
    y += 1
ax.set_yticks([a for a, _ in names], [b for _, b in names]); ax.set_xscale('log'); ax.set_xlabel('Cases in smallest test cell (bar: needed)'); fig.savefig(os.path.join(HERE, 'group_sizes.png'))
