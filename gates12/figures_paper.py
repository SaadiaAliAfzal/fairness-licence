"""Draws the five figures of the paper from the saved results. Usage: python figures_paper.py (figures are saved in the current folder)"""
import os, sys
sys.dont_write_bytecode = True
G = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd(); sys.path.insert(0, G)
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import score_v2 as S
if 'apply_figure_style' not in globals():
    def apply_figure_style(**k): plt.rcParams.update({'font.size': 8, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False})
    def check_figure(*a, **k): pass
apply_figure_style(sizes=(9, 8, 7.5))
NAME = {'One-time check': 'One-time check', 'Repair toolkit': 'Repair toolkit', 'Two plain checks': 'Two simple checks', S.FULL: 'Licence (proposed)'}
C = {'One-time check': '#8a8a8a', 'Repair toolkit': '#b08a3c', 'Two plain checks': '#4f86b5', S.FULL: '#b3202c'}
MK = {'One-time check': 's', 'Repair toolkit': '^', 'Two plain checks': 'D', S.FULL: 'o'}
SAVED = []
def save(fig, name):
    fig.savefig(name); check_figure(fig, name, final_width_in=3.5, min_pt=7, pictures=False); SAVED.append(name); plt.close(fig)
def grid(ax, axis='y'): ax.grid(axis=axis, lw=.4, color='#dddddd'); ax.set_axisbelow(True)

# ---- Figure 1: the framework
fig = plt.figure(figsize=(3.45, 4.15)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 100), ylim=(0, 122)); ax.axis('off')
def box(x, y, w, h, t, fc='white', ec='#555555'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.8', fc=fc, ec=ec, lw=.8, zorder=2)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=7.5, linespacing=1.15, zorder=3)
def arrow(a, b, rad=0): ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', lw=.9, color='#444444', shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={rad}'), zorder=4)
def band(y, h, t, fc):
    ax.add_patch(Rectangle((0, y), 100, h, fc=fc, ec='none', zorder=0)); ax.text(3.2, y + h / 2, t, rotation=90, ha='center', va='center', fontsize=8, color='#333333')
band(105, 17, 'Set-up', '#e9eff6'); band(47, 56, 'Before release', '#f3f3f3'); band(24.5, 20.5, 'In use', '#e9eff6'); band(0, 22.5, 'Each year', '#f3f3f3')
box(9, 107.5, 88, 12, 'Official risk level (I–IV) of the application\nfixes limits, alarm budget and renewal')
box(9, 90.5, 88, 10.5, 'Held-out data: enough cases, useful accuracy,\nno direct use of the group')
box(9, 73.5, 88, 11.5, 'Silent trial on later cases: gap within the limit,\nwith a margin if the gap has moved')
box(9, 50, 27, 15.5, 'Release\n(strict limit)', '#dcecdc', '#3c7a3c'); box(38, 50, 30, 15.5, 'Release with\nhuman review\n(loose limit)', '#fbf0d4', '#a67c1a'); box(70, 50, 27, 15.5, 'Hold\n(neither)', '#f6dcdc', '#a33a3a')
arrow((53, 107.5), (53, 101.2)); arrow((53, 90.5), (53, 85.2))
for x in (22.5, 53, 83.5): arrow((53, 73.5), (x, 65.8))
box(9, 27, 59, 15.5, 'Every batch is checked: early warning\ncalls a reviewer; strong evidence\nwithdraws the model')
arrow((22.5, 50), (22.5, 42.8)); arrow((53, 50), (53, 42.8))
box(9, 3, 59, 15.5, 'Renewal test: renew, renew with\nhuman review, or end'); arrow((22.5, 27), (22.5, 18.8))
box(73, 3, 24, 39.5, 'Diagnosis:\nwhich variable\nchanged the\nmodel, and on\nwhich path of\nthe causal\nmap?', '#eee6f3', '#6d4a86')
arrow((83.5, 50), (83.5, 42.8)); arrow((68, 34.7), (72.7, 34.7)); arrow((68, 10.7), (72.7, 10.7))
save(fig, 'figure1_framework.png')

# ---- Figure 2: every model judged at every risk level
m = pd.concat([S.load(s)[0] for s in S.TEST], ignore_index=True)
fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.5), sharex=True, layout='constrained'); LEVELS = []
for i, (lev, rg) in enumerate(S.RANGE.items()):
    d = pd.concat([S.answers(m, r, rg) for r in NAME]); a, b = S.summary(d), S.summary(d, ('state',))
    for j, r in enumerate(NAME):
        x = i + (j - 1.5) * .17
        for ax, c in zip(axs, ('approved_unfair_pct', 'good_pct')):
            v = b[c].xs(r, level='rule'); n = b['good'].xs(r, level='rule') if c == 'good_pct' else b['release'].xs(r, level='rule') + b['review'].xs(r, level='rule'); v = v[n > 0]
            ax.plot([x, x], [v.min(), v.max()], color=C[r], lw=1, alpha=.7); ax.plot(x, a[c][r], MK[r], color=C[r], ms=5.5 if r == S.FULL else 4, label=NAME[r] if i == 0 else None, zorder=3)
        LEVELS.append(dict(level=lev, rule=NAME[r], unfair=a.approved_unfair_pct[r], good=a.good_pct[r], good_n=int(a.good[r]), good_ok=int(a.good_approved[r])))
axs[0].set_ylabel('Unfair approvals (%)'); axs[1].set_ylabel('Good approved (%)'); axs[0].set_ylim(-3, None); axs[1].set_ylim(-4, 105)
axs[1].set_xticks(range(4), [f'{k}\n{a:.2f}–{b:.2f}' for k, (a, b) in S.RANGE.items()]); axs[1].set_xlabel('Risk level with strict and loose limit')
for ax in axs: grid(ax); ax.set_xlim(-.5, 3.5)
fig.legend(*axs[0].get_legend_handles_labels(), loc='outside upper center', ncols=2, handletextpad=.2, columnspacing=1.2)
save(fig, 'figure2_risk_levels.png'); LEVELS = pd.DataFrame(LEVELS)

# ---- Figure 3: monitoring in use
q = S.mon_table(pd.read_csv(os.path.join(G, 'out', 'test_monitor.csv')), ('size',)); fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.5), layout='constrained')
MC = {'Point check': ('Point check', '#8a8a8a', 's', ':'), 'Tuned check': ('Tuned check', '#4f86b5', 'D', '--'), 'Betting test': ('Betting test', '#b08a3c', '^', '-.'), 'Risk-budgeted scan': ('Withdrawal scan', '#7a5aa0', 'v', '-'), 'Scan with early warning': ('Scan with early warning', '#b3202c', 'o', '-')}
for ax, z, yl in zip(axs, ('false_pct', 'left_pct'), ('False alarms (%)', 'Undetected unfair\ntime (%)')):
    for k, (nm, c, mk, ls) in MC.items():
        hi = k == 'Scan with early warning'; ax.plot(range(3), [q.loc[(s, k), z] for s in S.SIZES], color=c, marker=mk, ls=ls, lw=1.7 if hi else 1.1, ms=5 if hi else 4, label=nm, clip_on=False, zorder=4 if hi else 3)
    ax.set_xticks(range(3), ['100', '30', '10']); ax.set_ylabel(yl); ax.set_ylim(-1.5 if z == 'false_pct' else 0, None); ax.set_xlim(-.2, 2.2); grid(ax)
fig.supxlabel('Share of the cases available (%)', fontsize=9); fig.legend(*axs[0].get_legend_handles_labels(), loc='outside upper center', ncols=2, handletextpad=.4, columnspacing=1.2)
save(fig, 'figure3_monitoring.png')

# ---- Figure 4: naming the source
d = S.diagnosis(S.TEST); order = ([(p, s) for p in ('direct', 'marital', 'job') for s in (.3, .6)] + [('nothing', 0.)])[::-1]
fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.3), sharey=True, layout='constrained')
for ax, col, ti in zip(axs, ('result_v1', 'result'), ('Path-effect comparison', 'Proposed diagnosis')):
    t = pd.crosstab([d.plant, d.strength], d[col]).reindex(columns=['right', 'unclear', 'wrong'], fill_value=0); n = t.sum(axis=1); left = np.zeros(7)
    for k, c, h_ in (('right', '#3c7a3c', ''), ('unclear', '#d9d9d9', ''), ('wrong', '#b3202c', '////')):
        w = np.array([100 * t.loc[o, k] / n[o] for o in order]); ax.barh(range(7), w, left=left, color=c, hatch=h_, edgecolor='white', lw=.5, height=.72, label=k); left += w
    ax.set_title(ti, fontsize=8); ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
axs[0].set_yticks(range(7), [f'{p} {s}' if s else 'no bias' for p, s in order]); fig.supxlabel('Share of model updates (%)', fontsize=9)
fig.legend(*axs[0].get_legend_handles_labels(), loc='outside upper center', ncols=3, handlelength=.9, handletextpad=.3, columnspacing=1)
save(fig, 'figure4_diagnosis.png')

# ---- Figure 5: other limits, and slow or absent reviewers
o = pd.read_csv(os.path.join(G, 'after_test', 'random_limits.csv')); rv = pd.read_csv(os.path.join(G, 'after_test', 'reviewer.csv')); tuned = q.loc[(1.0, 'Tuned check'), 'left_pct']
fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.7), height_ratios=(1, 1.6), layout='constrained'); ax = axs[0]
for i, r in enumerate(list(NAME)[::-1]):
    v = o[o.rule == r].pct; lo, q1, md, q3, hi = np.percentile(v, [0, 25, 50, 75, 100])
    ax.plot([lo, hi], [i, i], color=C[r], lw=1.1); ax.barh(i, q3 - q1, left=q1, height=.5, color=C[r], alpha=.55, edgecolor=C[r]); ax.plot(md, i, MK[r], color=C[r], ms=5, mec='white', mew=.6, zorder=4)
ax.set_yticks(range(4), [NAME[r] for r in list(NAME)[::-1]]); ax.set_xlabel('Unfair approvals (%)'); ax.set_xlim(-1, None); ax.set_ylim(-.6, 3.6); grid(ax, 'x')
ax = axs[1]; x = 100 * rv['share of warnings acted on']
for k, lab, mk, ls, c in ((0, 'reviewer acts at once', 'o', '-', '#b3202c'), (2, '2 batches later', 's', '--', '#7a5aa0'), (6, '6 batches later', '^', '-.', '#4f86b5')): ax.plot(x, rv[f'delay {k} batches'], marker=mk, ls=ls, color=c, lw=1.4, ms=4.5, label=lab, clip_on=False)
ax.axhline(tuned, color='#6b6b6b', lw=1.1, ls=':'); ax.text(99, tuned + .7, 'Tuned check', ha='right', va='bottom', fontsize=8, color='#555555')
ax.set_xlabel('Warnings that a reviewer acts on (%)'); ax.set_ylabel('Unfair time without\nany action (%)'); ax.set_ylim(0, 35.5); ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); grid(ax); ax.legend(loc='lower left', handlelength=2.4, labelspacing=.25, borderaxespad=.2)
save(fig, 'figure5_robustness.png')
