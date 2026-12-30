"""Path diagnosis with published causal maps (income by sex).
Map A follows the graph used for the Adult census data by Nabi and Shpitser (2018) and Chiappa (2019):
sex -> marital status -> education -> job (occupation, class of work, hours) -> decision, with every earlier block also pointing to
every later one, and age and birthplace as background. Maps B and C change the disputed part (education before marriage; the two not linked).
Effect of a path = rise in the women's approval rate if that one arrow from sex worked as it does for men, while all later
blocks respond as they do for women. Blocks are drawn from real people with the same background (random donors)."""
import numpy as np, pandas as pd

MAPS = {'A': [('marital', ()), ('education', ('marital',)), ('job', ('marital', 'education'))],
        'B': [('education', ()), ('marital', ('education',)), ('job', ('marital', 'education'))],
        'C': [('marital', ()), ('education', ()), ('job', ('marital', 'education'))]}
PATHS = ('direct', 'marital', 'education', 'job')
BLOCK = {'marital': ('MAR',), 'education': ('SCHL',), 'job': ('OCC', 'COW', 'WKHP')}

def coarse(d):
    """Matching keys."""
    return dict(back=pd.cut(d.AGEP, [0, 25, 35, 45, 55, 65, 200], labels=False).values * 2 + (d.NATIVITY.values == 2),
                marital=np.select([d.MAR.values == 1, d.MAR.values == 5], [0, 1], 2),
                education=np.digitize(d.SCHL.fillna(0).values, [16, 18, 21]))

def draw(rng, donor_key, donors, want):
    """For each wanted key, a random donor row with that key (or, if none, any donor)."""
    o = np.argsort(donor_key, kind='stable'); k = donor_key[o]; a, b = np.searchsorted(k, want, 'left'), np.searchsorted(k, want, 'right')
    pick = a + (rng.random(len(want)) * (b - a)).astype(int); out = donors[o[np.minimum(pick, len(o) - 1)]]
    miss = a == b; out[miss] = rng.choice(donors, miss.sum()); return out

def simulate(rng, K, g, women, spec, switched):
    """Row number from which each block of each woman is taken."""
    now = {'back': K['back'][women]}; src = {}
    for block, parents in spec:
        pool = np.flatnonzero(g == (0 if block == switched else 1)); dk, wk = K['back'][pool].copy(), now['back'].copy()
        for p in parents: dk, wk = dk * 10 + K[p][pool], wk * 10 + now[p]
        src[block] = draw(rng, dk, pool, wk)
        if block != 'job': now[block] = K[block][src[block]]
    return src

def effects(predict, X, cols, K, g, women, rng):
    """{map: {path: effect in percentage points}}. predict(frame, group value) -> 0/1; X holds the model's inputs without the group."""
    def rate(src, grp=1):
        A = X.iloc[women].copy()
        for block, rows in src.items(): A[cols[block]] = X.iloc[rows][cols[block]].values
        return 100 * np.mean(predict(A, grp))
    out = {}
    for name, spec in MAPS.items():
        seed = int(rng.integers(1 << 31)); base = simulate(np.random.default_rng(seed), K, g, women, spec, None); r0 = rate(base)
        out[name] = {'direct': rate(base, 0) - r0, **{b: rate(simulate(np.random.default_rng(seed), K, g, women, spec, b)) - r0 for b, _ in spec}}
    return out

def name_path(suspect, approved, margin=1.0):
    """Path whose effect rose most since the approved version, if every map names the same one and it leads by the margin; else 'unclear'."""
    named = set()
    for k in MAPS:
        d = pd.Series({p: suspect[k][p] - approved[k][p] for p in PATHS}).sort_values(ascending=False)
        named.add(d.index[0] if d.iloc[0] - d.iloc[1] >= margin else 'unclear')
    return named.pop() if len(named) == 1 else 'unclear'
