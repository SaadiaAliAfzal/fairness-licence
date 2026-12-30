"""False-alarm rate of the sequential monitor when the true gap is exactly L, and its delay when the gap rises to L + 0.05
after batch 24. Budget 5%, 48 batches, pairs drawn per batch for each true outcome. Usage: python simulate.py"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import monitor as M

def month(n, gap, rng):
    a = (rng.random(n) < .6 + gap).astype(float) - (rng.random(n) < .6)      # true-positive difference = gap
    b = (rng.random(n) < .3).astype(float) - (rng.random(n) < .3)            # false-positive difference = 0
    return [a, b]

for L in (.03, .10):
    for n in (100, 1000):
        for label, reps, late in (('gap = L', 2000, L), ('late fault', 500, L + .05)):
            rng = np.random.default_rng([int(L * 100), n, reps]); hits = []; delay = []
            for _ in range(reps):
                batches = [month(n, L if label == 'gap = L' or t < 24 else late, rng) for t in range(48)]
                a = M.first_alarm(M.log_e(M.logfactors(batches, L)), .05)
                if label == 'gap = L':
                    hits.append(a is not None)
                else:
                    hits.append(a is not None and a >= 24)
                    if a is not None and a >= 24: delay.append(a - 23)
            print(f'L={L} pairs={n} {label}: alarm share {np.mean(hits):.4f}' + (f', median delay {np.median(delay):.0f}' if delay else ''))
