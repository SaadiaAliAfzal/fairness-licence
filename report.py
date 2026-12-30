"""Prints the main result tables of the paper from the saved results."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyse as an
m = an.load(); ds = m.setting.str.split(',').str[0]; L = ds.map(an.LEVEL)
planted = m.cond.isin(['flip', 'remove', 'proxy', 'fault'])
for title, mask in [('Planted bias', planted), ('Clean data', m.cond == 'clean'), ('Biased audit', m.cond == 'audit')] + [(d, planted & (ds == d)) for d in an.LEVEL]:
    print('\n' + title); print(an.summary(m, L, mask).to_string(index=False))
