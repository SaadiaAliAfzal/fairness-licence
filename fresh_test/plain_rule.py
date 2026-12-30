"""Plain rule, ADDED AFTER the fresh results had been seen (not part of the test plan):
the model is released if its gap is within the limit on the held-out data AND on the trial data (point values);
otherwise the repaired model may pass the same two checks if it keeps 95% of held-out balanced accuracy. No certificate, no group-size check."""
import os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import analyse_fresh as A

def plain(m, L):
    L = np.broadcast_to(L, len(m)); v = lambda p, t, c: m[f'{p}_{t}_{c}'].values
    ok = lambda p: (v(p, 'h', 'gap') <= L) & (v(p, 't', 'gap') <= L)
    a = ok('m'); b = ok('r') & (v('r', 'h', 'bacc') >= .95 * v('m', 'h', 'bacc')) & ~a
    return a | b, np.where(a, v('m', 'f', 'gap'), np.where(b, v('r', 'f', 'gap'), np.nan)), b

if __name__ == '__main__':
    m = pd.read_csv(os.path.join(HERE, 'out_fresh.csv')); own = m.setting.map(A.LEVEL).values; pl = m.cond.isin(A.PLANTED).values
    rel, gap, rep = plain(m, own); fair = m.o_f_gap.values <= own
    def line(name, mask):
        r = rel & mask
        print(f'{name:18s} unfair {int((r & (gap > own)).sum())} / released {int(r.sum())}; fair released {int((r & fair).sum())} of {int((fair & mask).sum())}')
    line('planted', pl)
    for k in A.LEVEL: line(k, pl & (m.setting == k).values)
    for c in ['clean', 'audit'] + A.PLANTED: line(c, (m.cond == c).values)

    # first study (development data), if its scorer is one folder up (code pack) or in ../gates7
    import importlib.util
    for f in (os.path.join(HERE, '..', 'analyse.py'), os.path.join(HERE, '..', 'gates7', 'analyse.py')):
        if os.path.exists(f):
            sp = importlib.util.spec_from_file_location('first', f); first = importlib.util.module_from_spec(sp); sp.loader.exec_module(first)
            d = first.load(); L1 = d.setting.str.split(',').str[0].map(first.LEVEL).values
            r1, g1, _ = plain(d, L1); r1 = r1 & d.cond.isin(A.PLANTED).values; fr = d.o_f_gap.values <= L1
            print('first study, planted: unfair', int((r1 & (g1 > L1)).sum()), '/ released', int(r1.sum()), '; fair released', int((r1 & fr).sum()), 'of', int((fr & d.cond.isin(A.PLANTED).values).sum()))
            break
