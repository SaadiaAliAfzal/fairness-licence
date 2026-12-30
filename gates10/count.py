"""Group-by-outcome cell counts only; no model is trained."""
import sys, os
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from run_states import settings
NEED = {'Commute, sex': 131, 'Coverage, race': 295, 'Employment, sex': 295, 'Income, race': 1189, 'Loans, race': 1189, 'Loans, sex': 1189}
rows = []
for st in ('ca', 'fl', 'pa', 'il', 'oh', 'nc'):
    for name, X, g, y, yr, Y in settings(st):
        g, y, yr = map(np.asarray, (g, y, yr)); r = dict(state=st, setting=name, records=len(y), need=NEED[name])
        for part, m, f in (('held', np.isin(yr, Y[0]), .25), ('trial', yr == Y[1], 1), ('later', np.isin(yr, Y[2:]), 1)):
            r[part] = min(int((m & (g == a) & (y == b)).sum() * f) for a in (0, 1) for b in (0, 1))
        r['pooled_ok'] = r['held'] + r['trial'] >= r['need']; rows.append(r)
t = pd.DataFrame(rows); t.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'counts.csv'), index=False); print(t.to_string(index=False))
