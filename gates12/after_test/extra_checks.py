"""Additional analyses of Section 5.6, made after the planned test on the same data. Usage: python extra_checks.py [output folder]
Writes random_limits.csv (2,000 random sets of limits), reviewer.csv (slow or absent reviewers), followed.csv (approvals followed in use) and prints the loan rerun."""
import os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, '..'); sys.path.insert(0, G)
import numpy as np, pandas as pd
import score_v2 as S
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE; F, T2 = S.FULL, 'Two plain checks'
m = pd.concat([S.load(s)[0] for s in S.TEST], ignore_index=True)

# 1. random limits
rng = np.random.default_rng(20261230); sets = list(S.LEVEL); idx = {s: np.flatnonzero(m.setting.values == s) for s in sets}; out = []
def outcome(rule, lo, hi):
    a, b = S.passes(m, lo, rule), S.passes(m, hi, rule); v = np.where(a != '', a, b); g = np.select([v == q for q in 'omr'], [m[f'{q}_f_gap'].values for q in 'omr'], 0.); ap = v != ''
    good = (m.o_f_gap.values <= lo) & (m.o_f_bacc.values >= .6); return ap.sum(), (ap & (g > hi)).sum(), (good & ap).sum(), good.sum(), (a != '').sum(), ((a != '') & (g > hi)).sum()
for i in range(2000):
    lo, hi = np.empty(len(m)), np.empty(len(m))
    for s in sets: l = rng.uniform(.02, .15); q = rng.uniform(1.25, 2.0); lo[idx[s]] = l; hi[idx[s]] = l * q
    for r in ('One-time check', 'Repair toolkit', T2, F): out.append((i, r, *outcome(r, lo, hi)))
o = pd.DataFrame(out, columns=['draw', 'rule', 'approved', 'unfair', 'good_ok', 'good', 'release', 'rel_unfair'])
o['pct'] = 100 * o.unfair / o.approved.clip(lower=1); o['goodpct'] = 100 * o.good_ok / o.good.clip(lower=1); o['relpct'] = 100 * o.rel_unfair / o.release.clip(lower=1)
o.to_csv(os.path.join(OUT, 'random_limits.csv'), index=False); w = o.pivot(index='draw', columns='rule', values='pct')
print('Licence lowest in', round(100 * (w[F] < w.drop(columns=F).min(axis=1)).mean(), 1), '% of the sets'); print(o.groupby('rule')[['pct', 'goodpct']].agg(['median', 'min', 'max']).round(1).to_string())

# 2. slow or absent reviewers
r = pd.read_csv(os.path.join(G, 'out', 'test_monitor.csv')); r = r[r['size'] == 1]; piv = r.pivot(index='key', columns='method', values='exposed'); U = r.drop_duplicates('key').unfair.sum()
W, X = piv['Scan with early warning'], piv['Risk-budgeted scan']
v = pd.DataFrame([{'share of warnings acted on': p, **{f'delay {k} batches': round(100 * (p * np.minimum(W + k, X) + (1 - p) * X).sum() / U, 1) for k in (0, 1, 2, 3, 6)}} for p in (1, .75, .5, .25, 0)])
v.to_csv(os.path.join(OUT, 'reviewer.csv'), index=False); print('\nUnfair time without any action (%)'); print(v.to_string(index=False))

# 3. approvals in the settings and regions with an unfair approval, followed in use
rows = []
for st in ('midwest', 'south', 'west'):
    mm = pd.read_csv(os.path.join(HERE, f'follow_{st}_models.csv')); Z = np.load(os.path.join(HERE, f'follow_{st}_counts.npz')); q = S.answers(mm, F)
    for x, a, ver, L in zip(mm.itertuples(), q.answer, q.version, q.hi):
        if a == 'hold': continue
        C = Z[f'{x.key}|{ver}|0.0']; ren = []
        for yr in (0, 1):
            H = S.seeded(f'{x.key}|renew{yr}').binomial(C[12 * yr:12 * yr + 12].sum(0), .5); n = H.sum(-1); p = S.seeded(f'{x.key}|b{yr}').binomial(n, H[..., 1] / np.maximum(n, 1), size=(2000, 2, 2)) / np.maximum(n, 1)
            ren.append('end' if S.gap(H) > L else 'renew' if np.percentile(np.abs(p[..., 1] - p[..., 0]).max(-1), 95) <= L else 'review')
        rows.append(dict(state=st, setting=x.setting, cond=x.cond, kind=x.kind, wg=x.with_group, boot=x.boot, answer=a, unfair=S.gap(C.sum(0)) > L, L=L, trial=getattr(x, ver + '_t_gap'), y1=S.gap(C[:12].sum(0)), y2=S.gap(C[12:].sum(0)),
                         scan=S.scan.first_alarm(C, L, S.ALPHA[S.LEVEL[x.setting]]), warn=S.warning(C, L, getattr(x, ver + '_t_gap'), getattr(x, ver + '_t_hi')), ren1=ren[0], ren2=ren[1]))
f = pd.DataFrame(rows); f.to_csv(os.path.join(OUT, 'followed.csv'), index=False); u = f[f.unfair]; k = f[(f.y1 <= f.L) & (f.y2 <= f.L)]; e = lambda t: int(((t.ren1 == 'end') | (t.ren2 == 'end')).sum())
print('\nUnfair approvals', len(u), '| warned', int(u.warn.notna().sum()), '| withdrawn', int(u.scan.notna().sum()), '| ended at a renewal', e(u), '\nApprovals that stayed fair', len(k), '| warned', int(k.warn.notna().sum()), '| withdrawn', int(k.scan.notna().sum()), '| ended', e(k))

# 4. loans by race with the records of all Black applicants
n = pd.concat([pd.read_csv(os.path.join(HERE, f'loans_{s}_models.csv')) for s in S.TEST], ignore_index=True); print('\nLoans by race, all records of Black applicants')
for rule in (T2, F):
    q = S.answers(n, rule); a = q[q.answer != 'hold']; print(f"  {rule}: full releases {(q.answer == 'release').sum()} (unfair {int(q[q.answer == 'release'].clear.sum())}), approvals {len(a)} (unfair {int(a.clear.sum())}), good approved {int((q.good & (q.answer != 'hold')).sum())} of {int(q.good.sum())}")
