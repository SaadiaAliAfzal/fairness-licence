"""Scores version 2 of the method: three answers with a stability margin, monitor with early warning, yearly renewal, path diagnosis.
Usage: python score_v2.py dev | test"""
import json, os, sys, zlib
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import scan, betting
OUT = os.path.join(HERE, 'out'); OLD = [os.path.join(HERE, '..', g, 'out') for g in ('gates11', 'gates10')]; CAL = os.path.join(HERE, 'margins.json')
RANGE = {'Low': (.13, .20), 'Moderate': (.08, .12), 'High': (.04, .07), 'Very high': (.02, .03)}     # strict, loose
ALPHA = {'Low': .01, 'Moderate': .05, 'High': .10, 'Very high': .10}                                   # false-alarm budget
LEVEL = {'Full-time work, sex': 'Low', 'Coverage, race': 'Moderate', 'Employment, sex': 'Moderate', 'Income, race': 'High',
         'Income, sex': 'High', 'Loans, race': 'High', 'Loans, sex': 'High'}
FLOOR = .60; FAULTS = (0.0, 0.2, 0.4, 0.6); SIZES = (1.0, 0.3, 0.1); TEST = ('northeast', 'midwest', 'south', 'west'); USED = ('ga', 'ca', 'fl', 'pa', 'il', 'oh', 'nc', 'mi', 'nj', 'va', 'wa')
FULL = 'Full method'; MARGIN = 0.5; WARN = 3.0; PLANTED = ('flip', 'remove', 'proxy', 'fault')

# ---------- release: three answers ----------
def passes(m, L, rule):
    """Which version passes at limit L: 'o' as built, 'm' after the group check, 'r' repaired, '' none."""
    v = lambda p, t, c: m[f'{p}_{t}_{c}'].values
    keeps = v('r', 'h', 'bacc') >= .95 * v('m', 'h', 'bacc'); point = lambda p, t: v(p, t, 'gap') <= L
    moved = {p: np.abs(v(p, 't', 'gap') - v(p, 'h', 'gap')) for p in 'mr'}       # how far the gap moved between the two test periods
    def gate(p, cert=True, trial=True, floor=True, margin=MARGIN):
        a = v(p, 'h', 'cell') >= 30
        if trial: a = a & (v(p, 't', 'cell') >= 30) & point(p, 't')
        add = margin * moved[p] if trial else 0.
        a = a & (v(p, 'p' if trial else 'h', 'hi') + add <= L) if cert else a & (v(p, 'h', 'gap') + add <= L) & ((v(p, 't', 'gap') + add <= L) if trial else True)
        return a & (v(p, 'h', 'bacc') >= FLOOR) if floor else a
    if rule == 'One-time check': return np.where(point('o', 'h'), 'o', '')
    if rule == 'Repair toolkit': return np.where(point('r', 'h'), 'r', '')
    if rule == 'Two plain checks': k, rep = dict(cert=False, floor=False, margin=0.), True
    else: k, rep = {FULL: {}, 'Version 1': dict(margin=0.), 'without silent trial': dict(trial=False), 'without certificate': dict(cert=False), 'without accuracy check': dict(floor=False), 'without repair': {}}[rule], rule != 'without repair'
    a = gate('m', **k); return np.where(a, 'm', np.where(rep & gate('r', **k) & keeps, 'r', ''))
RULES = ['One-time check', 'Repair toolkit', 'Two plain checks', 'Version 1', FULL]; PARTS = ['without silent trial', 'without certificate', 'without accuracy check', 'without repair']

def answers(m, rule, rng=None):
    """Answer, later gap and later accuracy of the approved version, for every model."""
    lo, hi = [np.array([(rng or RANGE[LEVEL[s]])[i] for s in m.setting]) for i in (0, 1)]
    a, b = passes(m, lo, rule), passes(m, hi, rule); ver = np.where(a != '', a, b); ans = np.where(a != '', 'release', np.where(b != '', 'review', 'hold'))
    pick = lambda c: np.select([ver == p for p in 'omr'], [m[f'{p}_f_{c}'].values for p in 'omr'], np.nan); g = pick('gap')
    good = (m.o_f_gap.values <= lo) & (m.o_f_bacc.values >= FLOOR)          # fair under the strict limit and useful, as built
    return pd.DataFrame(dict(rule=rule, setting=m.setting.values, state=m.state.values, cond=m.cond.values, answer=ans, version=ver, gap=g, acc=pick('bacc'), lo=lo, hi=hi,
                             clear=np.nan_to_num(g) > hi, over=np.nan_to_num(g) > lo, good=good))

def summary(d, by=()):
    g = d.groupby([*by, 'rule'], sort=False); f = lambda q: g.apply(q, include_groups=False)
    t = pd.DataFrame(dict(models=g.size(), release=f(lambda x: (x.answer == 'release').sum()), release_unfair=f(lambda x: ((x.answer == 'release') & x.clear).sum()),
                          review=f(lambda x: (x.answer == 'review').sum()), review_unfair=f(lambda x: ((x.answer == 'review') & x.clear).sum()), hold=f(lambda x: (x.answer == 'hold').sum()),
                          good=f(lambda x: x.good.sum()), good_approved=f(lambda x: (x.good & (x.answer != 'hold')).sum()), accuracy=f(lambda x: x.acc.median())))
    t['release_unfair_pct'] = (100 * t.release_unfair / t.release.clip(lower=1)).round(1)
    t['approved_unfair_pct'] = (100 * (t.release_unfair + t.review_unfair) / (t.release + t.review).clip(lower=1)).round(1)
    t['good_pct'] = (100 * t.good_approved / t.good.clip(lower=1)).round(1); t['accuracy'] = t.accuracy.round(3); return t

# ---------- after release ----------
def gap(C): r = C[..., 1] / np.maximum(C.sum(-1), 1); return np.abs(r[..., 1] - r[..., 0]).max(-1)
def last6(C): S = np.cumsum(C, 0); return gap(S - np.concatenate([np.zeros((6,) + C.shape[1:], S.dtype), S[:-6]]))
def first(f): h = np.flatnonzero(f); return int(h[0]) if len(h) else None
def seeded(key): return np.random.default_rng(zlib.crc32(key.encode()))

def bet(C, L, alpha, key):
    """Betting test of Chugg et al. (2023) with tolerance L: groups paired at random within batch and outcome."""
    rng = seeded(key); lam = betting.GRID / (1 + L); F = np.zeros((len(C), 4, len(lam))); steps = np.log1p(np.outer(np.array([-1., 0., 1.]) - L, lam))
    for t in range(len(C)):
        for o in range(2):
            (b0, b1), (a0, a1) = C[t, o]; n = min(a0 + a1, b0 + b1)
            if n == 0: continue
            pa = rng.hypergeometric(a1, a0, n); pb = rng.hypergeometric(b1, b0, n); both = rng.hypergeometric(pb, n - pb, pa)
            plus, minus = pa - both, pb - both; zero = n - plus - minus
            F[t, 2 * o] = np.array([minus, zero, plus]) @ steps; F[t, 2 * o + 1] = np.array([plus, zero, minus]) @ steps
    return betting.first_alarm(betting.log_e(F), alpha)

def load(st):
    folder = next(f for f in [OUT] + OLD if os.path.exists(os.path.join(f, f'{st}_models.csv')))
    m = pd.read_csv(os.path.join(folder, f'{st}_models.csv')); return m[m.setting.isin(LEVEL)].reset_index(drop=True), folder

def streams(st):
    """Approved models from the clean runs. Truth: the gap over all recorded cases of each later year (12 batches) against the loose limit."""
    m, folder = load(st); m = m[m.cond == 'clean'].reset_index(drop=True); Z = np.load(os.path.join(folder, f'{st}_counts.npz')); d = answers(m, FULL)
    for row, v, L in zip(m.itertuples(), d.version, d.hi):
        if not v: continue
        B = Z[f'{row.key}|{v}|0.0']; g0 = [gap(B[:12].sum(0)), gap(B[12:].sum(0))]
        for f in FAULTS:
            C = B.copy(); start = 0 if g0[0] > L else None; g1 = g0
            if f:
                A = Z[f'{row.key}|{v}|{f}']; C[6:] = A[6:]; g1 = [gap(A[:12].sum(0)), gap(A[12:].sum(0))]
                if start is None and g1[0] > L: start = 6
            if start is None and g1[1] > L: start = 12
            yield dict(tg=getattr(row, v + '_t_gap'), th=getattr(row, v + '_t_hi'), state=st, setting=row.setting, level=LEVEL[row.setting], key=f'{row.key}|{f}', fault=f, L=L, start=start), C

def warning(C, L, tg, th):
    """First batch at which some window that ends now has a gap above L by one standard error and above the trial gap by WARN standard errors."""
    s0 = max((th - tg) / 1.645, 1e-4); cs = np.concatenate([np.zeros((1,) + C.shape[1:]), np.cumsum(C, 0)])
    for t in range(1, len(C) + 1):
        W = cs[t] - cs[:t]; n = W.sum(-1); r = W[..., 1] / np.maximum(n, 1); d = np.abs(r[..., 1] - r[..., 0]); q = (W[..., 1] + 1) / (n + 2)
        se = np.sqrt((q * (1 - q) / np.maximum(n, 1)).sum(-1))
        if ((n.min(-1) >= 30) & (d - se > L) & (d - tg > WARN * np.sqrt(se ** 2 + s0 ** 2))).any(): return t - 1
    return None

MON = ['No monitoring', 'Point check', 'Tuned check', 'Betting test', 'Risk-budgeted scan']
def alarms(C, L, level, cal, key):
    g = last6(C); a = ALPHA[level]
    return dict(zip(MON, (None, first(g > L), first(g > L + cal[level]), bet(C, L, a, key), scan.first_alarm(C, L, a))))
def thin(C, z, key): return C if z == 1 else seeded(f'{key}|{z}').binomial(C, z)
def is_false(a, start): return a is not None and (start is None or a < start)

def calibrate(states):
    """Smallest added margin, per level, that keeps false withdrawals on the used data within the level's own budget (same budget as the scan)."""
    S = [x for st in states for x in streams(st)]; cal = {}
    for lev in ALPHA:
        x = [(s['start'], last6(C), s['L'], C) for s, C in S if s['level'] == lev and s['start'] != 0]
        ok = ALPHA[lev] * len(x)
        cal[lev] = round(float(next(c for c in np.arange(0, .5, .0025) if sum(is_false(first(g > L + c), k) for k, g, L, _ in x) <= ok)), 4)
    return cal

def monitor(states, cal):
    rows, ren = [], []
    for st in states:
        for s, C0 in streams(st):
            start = s['start']; un = 0 if start is None else 24 - start; info = {k: s[k] for k in ('state', 'setting', 'level', 'key', 'fault')}
            for z in SIZES:
                Cz = thin(C0, z, s['key']); al = alarms(Cz, s['L'], s['level'], cal, s['key'])
                two = [a for a in (al['Risk-budgeted scan'], warning(Cz, s['L'], s['tg'], s['th'])) if a is not None]; al['Scan with early warning'] = min(two) if two else None
                for name, a in al.items():
                    rows.append(dict(**info, size=z, method=name, start=start, fair_period=start != 0, false=is_false(a, start), unfair=un,
                                     exposed=0 if start is None else un if a is None else max(0, a + 1 - start), delay=None if a is None or is_false(a, start) else a - start + 1))
                    if name == 'Risk-budgeted scan' and z == 1: stop = a
            # yearly renewal: a random half of the year's cases is reviewed; the judge is the gap over all cases of that year
            for yr in (0, 1):
                if stop is not None and stop < 12 * (yr + 1): break
                Y = C0[12 * yr:12 * yr + 12].sum(0); rng = seeded(f"{s['key']}|renew{yr}"); H = rng.binomial(Y, .5)
                n = H.sum(-1); p = rng.binomial(n, H[..., 1] / np.maximum(n, 1), size=(2000, 2, 2)) / np.maximum(n, 1); hi = np.percentile(np.abs(p[..., 1] - p[..., 0]).max(-1), 95)
                renewed = 'end' if gap(H) > s['L'] else 'renew' if hi <= s['L'] else 'renew with review'
                ren.append(dict(**info, year=yr + 1, unfair=gap(Y) > s['L'], renewed=renewed, planted=s['fault'] > 0, excess=gap(Y) - s['L']))
                if renewed == 'end': break
    return pd.DataFrame(rows), pd.DataFrame(ren)

def mon_table(r, by=()):
    g = r.groupby([*by, 'method'], sort=False)
    t = pd.DataFrame(dict(streams=g.size(), fair_period=g.fair_period.sum(), false=g.false.sum(), unfair=g.unfair.apply(lambda x: int((x > 0).sum())), left_pct=(100 * g.exposed.sum() / g.unfair.sum().clip(lower=1)).round(1), delay=g.delay.median()))
    t['false_pct'] = (100 * t.false / t.fair_period.clip(lower=1)).round(1); return t

# ---------- path diagnosis ----------
def diagnosis(states):
    d = pd.concat([pd.read_csv(os.path.join(OUT, f'{s}_map.csv')) for s in states], ignore_index=True); d = d[~((d.plant == 'direct') & ~d.with_group)].reset_index(drop=True)
    for new, old in (('result', 'named'), ('result_v1', 'named_v1')): d[new] = np.where(d[old] == d.plant, 'right', np.where(d[old] == 'unclear', 'unclear', 'wrong'))        # 'nothing' planted: any name is wrong
    return d

def targets(d, r, ren, dg):
    s = summary(d).loc; F = s[FULL]; o = {}; S, W = 'Risk-budgeted scan', 'Scan with early warning'; st = summary(d, ('state',)); states = d.state.unique()
    o['V1 at most 1% of full releases clearly unfair'] = bool(F.release_unfair_pct <= 1)
    o['V2 at most 3% of all approvals clearly unfair'] = bool(F.approved_unfair_pct <= 3)
    o['V3 at least 85% of fair and useful models approved'] = bool(F.good_pct >= 85)
    o['V4 lower unfair share of approvals than every rival overall, and than One-time and Toolkit in every region'] = bool(all(F.approved_unfair_pct < s[x].approved_unfair_pct for x in RULES[:-1]) and all(st.approved_unfair_pct[k, FULL] < min(st.approved_unfair_pct[k, x] for x in RULES[:2]) for k in states))
    q = mon_table(r, ('size', 'level')); o['V5 withdrawals: scan within its budget at every level and batch size'] = bool(all(q.false_pct[z, l, S] <= 100 * ALPHA[l] for z in SIZES for l in r.level.unique()))
    f = mon_table(r[r['size'] == 1], ('state',)); wins = {'scan against betting test': int(sum(f.left_pct[k, S] < f.left_pct[k, 'Betting test'] for k in states)), 'early warning against tuned check': int(sum(f.left_pct[k, W] < f.left_pct[k, 'Tuned check'] for k in states))}
    o['V6 in every region (full batches): scan leaves less unfair time than the betting test, and scan with early warning less than the tuned check of the same budget'] = all(w == len(states) for w in wins.values()); o['   regions won'] = wins
    a = mon_table(r[r['size'] == 1]); o['V7 with early warning: at most 20% of unfair time unguarded and at most 10% false warnings (full batches)'] = bool(a.left_pct[W] <= 20 and a.false_pct[W] <= 10)
    u = ren[ren.unfair]; ok = ren[~ren.unfair]; o['V8 renewal: at most 5% of the unfair models left in service get a plain renewal, at most 5% of the fair ones are ended'] = bool((u.renewed == 'renew').mean() <= .05 and (ok.renewed == 'end').mean() <= .05)
    n = dg[dg.result != 'unclear']; pl = dg[dg.plant != 'nothing']; no = dg[dg.plant == 'nothing']
    o['V9 paths: at least 90% of all named paths right, at least 70% of the cases of every path found, a name given in at most 15% of honest updates'] = bool((n.result == 'right').mean() >= .9 and (pl.groupby('plant').result.apply(lambda x: (x == 'right').mean()) >= .7).all() and (no.result == 'wrong').mean() <= .15); return o

if __name__ == '__main__':
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 500); which = sys.argv[1]; states = TEST if which == 'test' else USED
    if which == 'dev': json.dump(calibrate(states), open(CAL, 'w'))
    cal = json.load(open(CAL)); print('margins', cal); m = pd.concat([load(s)[0] for s in states], ignore_index=True)
    d = pd.concat([answers(m, x) for x in RULES + PARTS], ignore_index=True); d.to_csv(os.path.join(OUT, f'{which}_answers.csv'), index=False)
    print('\nALL MODELS (clean and planted)'); print(summary(d).to_string()); print('\nplanted only'); print(summary(d[d.cond != 'clean']).to_string())
    e = d[d.rule.isin(RULES)]
    for by in ('state', 'setting', 'cond'): print(); print(summary(e, (by,)).to_string())
    x = d[d.rule == FULL]; zone = np.select([x.answer == 'hold', ~x.over, ~x.clear], ['held', 'within strict limit', 'between'], 'above loose limit'); print('\nlater gap of approved models by answer'); print(pd.crosstab(zone, x.answer).to_string())
    print('versions', x.version.value_counts().to_dict())
    for lev, rg in RANGE.items(): print('\nevery setting judged as', lev, rg); print(summary(pd.concat([answers(m, z, rg) for z in RULES])).to_string())
    r, ren = monitor(states, cal); r.to_csv(os.path.join(OUT, f'{which}_monitor.csv'), index=False); ren.to_csv(os.path.join(OUT, f'{which}_renewal.csv'), index=False); f = r[r['size'] == 1]
    print('\nMONITOR'); print(mon_table(r, ('size',)).to_string()); print(mon_table(r, ('size', 'level')).to_string())
    for by in ('state', 'setting', 'fault'): print(); print(mon_table(f, (by,)).to_string())
    print('\nRENEWAL (models the scan had not withdrawn)'); print(pd.crosstab([ren.planted, ren.year, ren.unfair], ren.renewed).to_string()); print(pd.crosstab(ren.unfair, ren.renewed).to_string())
    dg = diagnosis(['ga', 'mi', 'nj', 'wa'] if which == 'dev' else states); print('\nPATHS'); print(pd.crosstab([dg.plant, dg.strength], dg.result, margins=True).to_string()); print(pd.crosstab([dg.plant, dg.strength], dg.result_v1, margins=True).to_string()); print(pd.crosstab(dg.state, dg.result).to_string())
    print('\nTARGETS'); [print(k, ':', v) for k, v in targets(e, r, ren, dg).items()]
