"""Scores the after-release methods on the streams of released models. Usage: python score_mon.py dev|texas|ny"""
import json, os, sys, zlib
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from scipy.stats import norm
import monitor as M
from run_mon import LEVEL, FAULTS, OUT

ALPHA = {.15: .01, .10: .05, .05: .10, .03: .10}        # false-alarm budget by risk level
ONSET = 6                                                # planted faults switch on in the 7th batch
METHODS = ['No monitor', 'Point check, all months', 'Point check, last 6', 'Tuned point check, all months', 'Tuned point check, last 6',
           'Lower-bound check', 'Sequential monitor']
CAL = os.path.join(HERE, 'calibration.json')     # margins c of the tuned point check, fixed on development data

def release(m, L):
    """Improved gates of Protocol_improved_gates.md: version released ('m', 'r' or None) for every model."""
    v = lambda p, t, c: m[f'{p}_{t}_{c}'].values
    ok = lambda p: (v(p, 'h', 'cell') >= 30) & (v(p, 't', 'cell') >= 30) & (v(p, 'p', 'cell') >= 30) & (v(p, 'p', 'hi') <= L) & (v(p, 't', 'gap') <= L)
    a = ok('m'); b = ok('r') & (v('r', 'h', 'bacc') >= .95 * v('m', 'h', 'bacc')) & ~a
    return np.where(a, 'm', np.where(b, 'r', ''))

def rates(C):
    """C[..., outcome, group, decision] -> positive rate and n per outcome and group."""
    n = C.sum(-1); return C[..., 1] / np.maximum(n, 1), n

def gap(C):
    r, _ = rates(C); return np.abs(r[..., 1] - r[..., 0]).max(-1)

def windows(C, w):
    S = np.cumsum(C, axis=0)
    if w: S = S - np.concatenate([np.zeros((w,) + C.shape[1:], C.dtype), S[:-w]])[:len(S)]
    return S

def first(flags):
    hit = np.flatnonzero(flags); return int(hit[0]) if len(hit) else None

def bound_check(C, L, alpha):
    """Lower confidence bound of |difference| above L; alpha is spent over months (6/(pi^2 t^2)), 2 outcomes x 2 signs x 2 windows."""
    T = len(C); z = norm.isf(alpha * 6 / (np.pi ** 2 * np.arange(1, T + 1) ** 2) / 8)[:, None]
    flag = np.zeros(T, bool)
    for w in (0, 6):
        r, n = rates(windows(C, w)); s = (r * n + .5) / (n + 1)
        se = np.sqrt((s * (1 - s) / np.maximum(n, 1)).sum(-1))
        flag |= (np.abs(r[..., 1] - r[..., 0]) - z * se > L).any(-1) & (n.min((-1, -2)) > 0)
    return first(flag)

def paired_logfactors(C, L, rng):
    """monitor.logfactors, built from counts: pair the two groups at random within each batch and true outcome."""
    lam = M.GRID / (1 + L); F = np.zeros((len(C), 4, len(lam)))
    steps = np.log1p(np.outer(np.array([-1., 0., 1.]) - L, lam))
    for t in range(len(C)):
        for o in range(2):
            (b0, b1), (a0, a1) = C[t, o]            # group 0 = reference, group 1 = coded group
            n = min(a0 + a1, b0 + b1)
            if n == 0: continue
            pa = rng.hypergeometric(a1, a0, n); pb = rng.hypergeometric(b1, b0, n)
            both = rng.hypergeometric(pb, n - pb, pa)
            plus, minus = pa - both, pb - both; zero = n - plus - minus
            F[t, 2 * o] = np.array([minus, zero, plus]) @ steps
            F[t, 2 * o + 1] = np.array([plus, zero, minus]) @ steps
    return F

def alarms(C, L, alpha, key, cal=None):
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    cal = cal or {}
    tuned = {n: first(gap(windows(C, w)) > L + cal.get(n, {}).get(f'{L:.2f}', 0.0))
             for n, w in (('Tuned point check, all months', 0), ('Tuned point check, last 6', 6))}
    return {'No monitor': None, **tuned,
            'Point check, all months': first(gap(windows(C, 0)) > L),
            'Point check, last 6': first(gap(windows(C, 6)) > L),
            'Lower-bound check': bound_check(C, L, alpha),
            'Sequential monitor': M.first_alarm(M.log_e(paired_logfactors(C, L, rng)), alpha)}

def streams(which):
    m = pd.read_csv(os.path.join(OUT, f'{which}_models.csv'))
    Z = np.load(os.path.join(OUT, f'{which}_counts.npz'))
    L = m.setting.map(LEVEL).values; ver = release(m, L)
    faults = FAULTS if which != 'ny' else (0.0,)
    if which == 'ny' and not (ver != '').any():
        print('No New York model passed the gates: the monitor is shown on the models as first built (demonstration only).')
        ver = np.full(len(m), 'm')
    for row, lim, v in zip(m.itertuples(), L, ver):
        if not v: continue
        base_ = Z[f'{row.key}|{v}|0.0']
        for f in faults:
            C = base_.copy()
            if f: C[ONSET:] = Z[f'{row.key}|{v}|{f}'][ONSET:]
            T = len(C)
            if which == 'ny':      # truth by calendar year; labels arrive 6 months late
                start = next((12 * k for k in range(T // 12) if gap(C[12 * k:12 * k + 12].sum(0)) > lim), None); lag = 6
            else:                  # batches are random draws of the later period, so the whole period gives the true gap
                start = 0 if gap(base_.sum(0)) > lim else (ONSET if f and gap(Z[f'{row.key}|{v}|{f}'].sum(0)) > lim else None); lag = 0
            yield dict(setting=row.setting, key=row.key, cond=row.cond, fault=f, L=lim, T=T, start=start, lag=lag), C

def calibrate():
    """Smallest margin c, per limit and window, at which the point check makes no more false withdrawals on the development
    streams than the sequential monitor does."""
    S = list(streams('dev')); cal = {}
    allowed = {}
    for s, C in S:
        a = M.first_alarm(M.log_e(paired_logfactors(C, s['L'], np.random.default_rng(zlib.crc32(f"{s['key']}|{s['fault']}".encode())))), ALPHA[round(float(s['L']), 2)])
        k = f"{s['L']:.2f}"
        allowed[k] = allowed.get(k, 0) + bool(a is not None and s['start'] != 0 and (s['start'] is None or a < s['start']))
    for name, w in (('Tuned point check, all months', 0), ('Tuned point check, last 6', 6)):
        cal[name] = {}
        for k, n_ok in allowed.items():
            for c in np.arange(0, 0.5, 0.0025):
                false = 0
                for s, C in S:
                    if f"{s['L']:.2f}" != k or s['start'] == 0: continue
                    a = first(gap(windows(C, w)) > s['L'] + c)
                    false += bool(a is not None and (s['start'] is None or a < s['start']))
                if false <= n_ok: break
            cal[name][k] = round(float(c), 4)
    return cal

def score(which):
    cal = json.load(open(CAL))
    rows = []
    for s, C in streams(which):
        alpha = ALPHA[round(float(s['L']), 2)]; T, start = s['T'], s['start']
        for name, a in alarms(C, s['L'], alpha, f"{s['key']}|{s['fault']}", cal).items():
            a = None if a is None or a + s['lag'] >= T else a + s['lag']
            false = a is not None and (start is None or a < start)
            fair_period = start is None or start > 0
            unfair = 0 if start is None else T - start
            exposed = 0 if start is None else (unfair if a is None else max(0, a + 1 - start) if a >= start else 0)
            delay = None if (a is None or start is None or a < start) else a - start + 1
            rows.append(dict(**{k: s[k] for k in ('setting', 'key', 'cond', 'fault')}, method=name, alpha=alpha, fair_period=fair_period,
                             false=false and fair_period, unfair_months=unfair, exposed=exposed, delay=delay))
    return pd.DataFrame(rows)

def table(r):
    g = r.groupby('method', sort=False)
    t = pd.DataFrame({'streams': g.size(), 'with_fair_period': g.fair_period.sum(), 'false_withdrawals': g.false.sum(),
                      'unfair_streams': g.unfair_months.apply(lambda x: int((x > 0).sum())),
                      'unfair_time_left_pct': 100 * g.exposed.sum() / g.unfair_months.sum().clip(lower=1),
                      'median_delay': g.delay.median()})
    t['false_pct'] = 100 * t.false_withdrawals / t.with_fair_period.clip(lower=1)
    return t.reindex(METHODS).round(1)

def targets(r, rival):
    """rival: the tuned point check named in the frozen plan. A setting with no unfair stream cannot be judged for T2."""
    per = {k: table(x) for k, x in r.groupby('setting', sort=False)}; S = 'Sequential monitor'
    t1 = {k: bool(t.false_pct[S] <= 100 * r[r.setting == k].alpha.iloc[0]) for k, t in per.items() if t.with_fair_period[S] > 0}
    t2 = {k: bool(t.unfair_time_left_pct[S] < t.unfair_time_left_pct[rival]) for k, t in per.items() if t.unfair_streams[S] > 0}
    return dict(T1=dict(met=all(t1.values()) if t1 else None, by_setting=t1), T2=dict(met=all(t2.values()) if t2 else None, rival=rival, by_setting=t2),
                not_judged_T2=[k for k in per if k not in t2])

if __name__ == '__main__':
    which = sys.argv[1]; pd.set_option('display.width', 200)
    if which == 'dev' and not os.path.exists(CAL):
        json.dump(calibrate(), open(CAL, 'w'), indent=1)
    r = score(which)
    if not len(r):
        print('no model was released'); sys.exit()
    r.to_csv(os.path.join(OUT, f'{which}_streams.csv'), index=False)
    print('ALL'); print(table(r).to_string())
    for k, x in r.groupby('setting', sort=False): print('\n' + k); print(table(x).to_string())
    print('\nby fault strength'); 
    for f, x in r.groupby('fault'): print('fault', f); print(table(x).to_string())
    t = table(r)
    rival = min(('Tuned point check, all months', 'Tuned point check, last 6'), key=lambda n: t.unfair_time_left_pct[n]) if which == 'dev' else json.load(open(CAL))['rival']
    if which == 'dev':
        cal = json.load(open(CAL)); cal['rival'] = rival; json.dump(cal, open(CAL, 'w'), indent=1)
    print('\nTargets', targets(r, rival))
