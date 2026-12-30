"""Draws the four figures of the paper. Run by exec with WHICH ('dev' or 'test') and PRE (file-name prefix) set, or: python make_figures.py test"""
import os, sys
if 'WHICH' not in globals(): WHICH, PRE = (sys.argv[1] if len(sys.argv) > 1 else 'test'), ''
sys.dont_write_bytecode = True
G = os.environ.get('GATES') or (os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()); sys.path.insert(0, G)
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import score_final as S
if 'apply_figure_style' not in globals():
    def apply_figure_style(**k): plt.rcParams.update({'font.size': 8, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False})
    def check_figure(*a, **k): pass
apply_figure_style(sizes=(9, 8, 7.5))
C = {'One-time check': '#8a8a8a', 'Repair toolkit': '#b08a3c', 'Two plain checks': '#4f86b5', 'Full method': '#b3202c'}
MK = {'One-time check': 's', 'Repair toolkit': '^', 'Two plain checks': 'D', 'Full method': 'o'}
STATES = S.TEST if WHICH == 'test' else S.USED
SAVED = []
def save(fig, name):
    p = PRE + name; fig.savefig(p); check_figure(fig, p, final_width_in=3.5, min_pt=7, pictures=False); SAVED.append(p); plt.close(fig)

# Shows: Method: flow diagram from risk level through checks to three answers, monitoring and yearly renewal.
# Methods:
# 1. Boxes follow the steps of Section 3; no data are shown.
fig = plt.figure(figsize=(3.45, 3.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 100), ylim=(0, 112)); ax.axis('off')
def box(x, y, w, h, t, fc='#f3f3f3', ec='#555555'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=2', fc=fc, ec=ec, lw=.8)); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=7.5, linespacing=1.15)
def arrow(a, b, rad=0): ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', lw=.9, color='#444444', shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={rad}'))
box(8, 99, 84, 12, 'Risk level from an official scale\nsets a range: strict limit to loose limit', '#e8eef5')
box(8, 81, 84, 12, 'Basic checks: enough cases, useful accuracy,\nno direct use of the group')
box(8, 63, 84, 12, 'Fairness check on test data, then in a\nsilent trial on later cases')
arrow((50, 99), (50, 93.3)); arrow((50, 81), (50, 75.3))
box(1, 40, 28, 16, 'Release\n(within the\nstrict limit)', '#dcecdc', '#3c7a3c'); box(33, 40, 34, 16, 'Release with\nhuman review\n(within the loose)', '#fbf0d4', '#a67c1a'); box(71, 40, 28, 16, 'Hold\n(outside\nboth)', '#f6dcdc', '#a33a3a')
for x in (15, 50, 85): arrow((50, 63), (x, 56.3))
box(1, 19, 66, 14, 'Monitor every batch: withdraw on\nclear evidence; the risk level\nsets the false-alarm budget')
arrow((15, 40), (15, 33.3)); arrow((50, 40), (50, 33.3))
box(1, 1, 66, 12, 'Yearly renewal: renew, renew\nwith human review, or end', '#e8eef5'); arrow((34, 19), (34, 13.3))
box(71, 13, 28, 20, 'Causal maps\nname the\nunfair path\nto fix', '#eee6f3', '#6d4a86'); arrow((85, 40), (85, 33.3)); arrow((67, 7), (85, 12.7), rad=.3)
save(fig, 'fig1_method.png')

# Shows: Risk ranges: two-panel dot plot, four risk levels across, share of approvals clearly unfair and share of fair and useful models approved up, four rules.
# Methods:
# 1. All models of the study (clean and planted) are judged with the range of limits of each risk level.
# 2. Approved = release or release with human review; clearly unfair = later gap above the loose limit of that level.
# 3. Fair and useful = later gap as built within the strict limit and later balanced accuracy at least 0.60.
# 4. Dots pool the states; lines run from the lowest to the highest state.
m = pd.concat([S.load(s)[0] for s in STATES], ignore_index=True)
fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.7), sharex=True, layout='constrained')
RG = []
for i, (lev, rg) in enumerate(S.RANGE.items()):
    d = pd.concat([S.answers(m, r, rg) for r in S.RULES]); a, b = S.summary(d), S.summary(d, ('state',))
    for j, r in enumerate(S.RULES):
        x = i + (j - 1.5) * .17
        for ax, c in zip(axs, ('approved_unfair_pct', 'good_pct')):
            v = b[c].xs(r, level='rule'); n = b['good' if c == 'good_pct' else 'release'].xs(r, level='rule') + (0 if c == 'good_pct' else b['review'].xs(r, level='rule')); v = v[n > 0]
            ax.plot([x, x], [v.min(), v.max()], color=C[r], lw=1, alpha=.7); ax.plot(x, a[c][r], MK[r], color=C[r], ms=5.5 if r == S.FULL else 4.5, label=r if i == 0 else None, zorder=3)
        RG.append(dict(level=lev, rule=r, **a.loc[r].to_dict(), **{f'{c}_{k}': getattr(b[c].xs(r, level='rule'), k)() for c in ('approved_unfair_pct', 'good_pct') for k in ('min', 'max')}))
axs[0].set_ylabel('Unfair approvals (%)'); axs[1].set_ylabel('Good approved (%)'); axs[0].set_ylim(-3, None); axs[1].set_ylim(-3, 105)
axs[1].set_xticks(range(4), [f'{k}\n{a:.2f}–{b:.2f}' for k, (a, b) in S.RANGE.items()]); axs[1].set_xlabel('Risk level and its range of limits')
for ax in axs: ax.grid(axis='y', lw=.4, color='#dddddd'); ax.set_axisbelow(True); ax.set_xlim(-.5, 3.5)
fig.legend(*axs[0].get_legend_handles_labels(), loc='outside upper center', ncols=2, handletextpad=.3, columnspacing=1.2)
save(fig, 'fig2_ranges.png'); RG = pd.DataFrame(RG)

# Shows: Monitoring by batch size: two line panels, share of cases seen across, fair models wrongly withdrawn and unfair time still in service up, four methods.
# Methods:
# 1. Models approved from the clean runs are followed over 24 batches; a record fault may start in batch 7.
# 2. Wrongly withdrawn = share of streams with a fair period that were withdrawn before they became unfair.
# 3. Unfair time in service = share of unfair batches in which the model was still in use.
# 4. The same streams are run with all, 30% and 10% of their cases.
r = pd.read_csv(os.path.join(G, 'out', f'{WHICH}_monitor.csv')); q = S.mon_table(r, ('size',)); fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.3), layout='constrained')
MC = {'Point check': ('#8a8a8a', 's', ':'), 'Tuned check': ('#4f86b5', 'D', '--'), 'Betting test': ('#b08a3c', '^', '-.'), 'Risk-budgeted scan': ('#b3202c', 'o', '-')}
for ax, z, yl in zip(axs, ('false_pct', 'left_pct'), ('Fair withdrawn (%)', 'Unfair time left (%)')):
    for k, (c, mk, ls) in MC.items(): ax.plot(range(3), [q.loc[(s, k), z] for s in S.SIZES], color=c, marker=mk, ls=ls, lw=1.6 if k[0] == 'R' else 1.1, ms=5 if k[0] == 'R' else 4, label=k, clip_on=False, zorder=4 if k[0] == 'R' else 3)
    ax.set_xticks(range(3), ['100', '30', '10']); ax.set_ylabel(yl); ax.set_ylim(-1.5 if z == 'false_pct' else 0, None); ax.set_xlim(-.2, 2.2); ax.grid(axis='y', lw=.4, color='#dddddd'); ax.set_axisbelow(True)
fig.supxlabel('Share of the cases available (%)', fontsize=9); fig.legend(*axs[0].get_legend_handles_labels(), loc='outside upper center', ncols=2, handletextpad=.4, columnspacing=1.2)
save(fig, 'fig3_monitor.png')

# Shows: Path diagnosis: stacked bars, planted path and strength up, share of models across, named right, unclear or wrong.
# Methods:
# 1. Bias is planted in training labels on one known path of the income-by-sex map.
# 2. The diagnosis compares the biased model with its clean version under three maps and names a path only if all agree.
# 3. Models without the group column have no direct path, so their direct plants are left out.
d = S.diagnosis(['ga'] if WHICH == 'dev' else STATES); t = pd.crosstab([d.plant, d.strength], d.result).reindex(columns=['right', 'unclear', 'wrong'], fill_value=0); n = t.sum(axis=1)
fig, (a0, ax) = plt.subplots(1, 2, figsize=(3.4, 2.15), width_ratios=(1.35, 1), layout='constrained'); a0.set(xlim=(0, 100), ylim=(0, 112)); a0.axis('off')
P = {'Sex': (7, 46), 'Marital\nstatus': (46, 74), 'Educa-\ntion': (46, 38), 'Job': (46, 4), 'Income': (88, 46)}
RED, GR = '#b3202c', '#999999'
def link(u, v, col, lw, rad=0): a0.annotate('', P[v], P[u], arrowprops=dict(arrowstyle='-|>', color=col, lw=lw, shrinkA=12, shrinkB=12, connectionstyle=f'arc3,rad={rad}'))
link('Sex', 'Marital\nstatus', RED, 1.4); link('Marital\nstatus', 'Income', RED, 1.4); link('Marital\nstatus', 'Educa-\ntion', RED, 1.4); link('Sex', 'Educa-\ntion', GR, .8); link('Sex', 'Job', GR, .8); link('Educa-\ntion', 'Income', GR, .8); link('Job', 'Income', GR, .8); link('Educa-\ntion', 'Job', GR, .8)
a0.annotate('', (88, 54), (7, 54), arrowprops=dict(arrowstyle='-|>', color=RED, lw=1.4, connectionstyle='arc3,rad=-.95')); a0.text(46, 98, 'direct', ha='center', va='bottom', fontsize=7.5, color=RED)
for k, (x, y) in P.items(): a0.text(x, y, k, ha='center', va='center', fontsize=7.5, bbox=dict(fc='white', ec='none', pad=.6))
order = [(p, s) for p in ('direct', 'marital', 'job') for s in (.3, .6)][::-1]; left = np.zeros(6)
for k, c, h_ in (('right', '#3c7a3c', ''), ('unclear', '#d9d9d9', ''), ('wrong', '#b3202c', '////')):
    w = np.array([100 * t.loc[o, k] / n[o] for o in order]); ax.barh(range(6), w, left=left, color=c, hatch=h_, edgecolor='white', lw=.5, height=.72, label=k); left += w
ax.set_yticks(range(6), [f'{p} {s}' for p, s in order]); ax.set_xlabel('Share of models (%)'); ax.set_xlim(0, 100); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
fig.legend(*ax.get_legend_handles_labels(), loc='outside upper right', ncols=3, handlelength=.9, handletextpad=.3, columnspacing=.8)
save(fig, 'fig4_paths.png')
