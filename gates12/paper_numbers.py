"""Prints every number that the paper quotes. Usage: python paper_numbers.py test|dev"""
import os, sys, json
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, score_v2 as S
w = sys.argv[1]; st = S.TEST if w == 'test' else S.USED; O = lambda f: pd.read_csv(os.path.join(HERE, 'out', f'{w}_{f}.csv'), keep_default_na=False, na_values=['', 'nan'])
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 50); pd.set_option('display.max_rows', 300)
d = O('answers'); d['version'] = d.version.fillna(''); keep = ['release', 'release_unfair', 'review', 'review_unfair', 'hold', 'good', 'good_approved', 'release_unfair_pct', 'approved_unfair_pct', 'good_pct', 'accuracy']
print('A. rules and parts'); print(S.summary(d)[keep].to_string()); e = d[d.rule.isin(S.RULES)]
for by in ('state', 'setting', 'cond'): t = S.summary(e, (by,)); print('\nB.', by, 'share unfair of approvals'); print(t.approved_unfair_pct.unstack('rule')[S.RULES].to_string()); print(t.loc[(slice(None), S.FULL), keep].to_string())
x = d[d.rule == S.FULL]; print('\nC. zones'); print(pd.crosstab(np.select([x.answer == 'hold', ~x.over, ~x.clear], ['held', 'within strict', 'between'], 'above loose'), x.answer).to_string()); print(x.version.value_counts().to_dict())
g = x[x.answer != 'hold']; print('excess gap of clearly unfair approvals: median', round((g.gap - g.hi)[g.clear].median(), 4), 'max', round((g.gap - g.hi)[g.clear].max(), 4))
m = pd.concat([S.load(s)[0] for s in st], ignore_index=True); print('\nD. levels')
for lev, rg in S.RANGE.items(): print(lev); print(S.summary(pd.concat([S.answers(m, r, rg) for r in S.RULES]))[keep].to_string())
r = O('monitor'); print('\nE. monitor'); t = S.mon_table(r, ('size',)); print(t.to_string()); print(S.mon_table(r, ('size', 'level'))[['fair_period', 'false', 'false_pct', 'left_pct']].to_string())
f = r[r['size'] == 1]; print(S.mon_table(f, ('state',)).false_pct.unstack('method').to_string()); print(S.mon_table(f, ('state',)).left_pct.unstack('method').to_string()); print(S.mon_table(f, ('fault',)).to_string())
n = O('renewal'); print('\nF. renewal'); print(pd.crosstab([n.planted, n.unfair], n.renewed, margins=True).to_string()); print(pd.crosstab(n.unfair, n.renewed, margins=True).to_string()); print('models', n.key.nunique())
q = S.diagnosis(['ga', 'mi', 'nj', 'wa'] if w == 'dev' else st); print('\nG. paths'); print(pd.crosstab([q.plant, q.strength], q.result, margins=True).to_string()); print(pd.crosstab(q.state, q.result).to_string()); print('earlier form'); print(pd.crosstab([q.plant, q.strength], q.result_v1, margins=True).to_string()); print(q[q.result == 'wrong'].groupby(['plant', 'named']).size().to_string())
print('\nTARGETS'); [print(k, ':', v) for k, v in S.targets(e, r, n, q).items()]
