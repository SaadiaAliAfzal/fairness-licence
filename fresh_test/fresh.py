"""Six fresh settings (Georgia census survey tasks and Georgia home loans), as fixed in Protocol_improved_gates.md."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
D = os.path.join(HERE, 'data', '')
LEVEL = {'Commute, sex': .15, 'Coverage, race': .10, 'Employment, sex': .10, 'Income, race': .05, 'Loans GA, race': .05, 'Loans GA, sex': .05}

def dummies(d, num, cat):
    N = d[num].apply(pd.to_numeric, errors='coerce').fillna(-1)
    return pd.concat([N, pd.get_dummies(d[cat].fillna(-1).astype(int).astype(str), drop_first=True)], axis=1).astype(float)

def settings():
    a = pd.read_csv(D + 'acs_ga_raw.csv', low_memory=False)
    a['Black'] = np.where(a.RAC1P == 2, 1, np.where(a.RAC1P == 1, 0, -1)); a['Female'] = (a.SEX == 2).astype(int)
    def cut(d, X, g, y):
        return X, g, y, d.year <= 2017, d.year == 2018, d.year >= 2019
    d = a[(a.AGEP > 16) & (a.ESR == 1) & a.JWMNP.notna()].reset_index(drop=True)
    yield ('Commute, sex', *cut(d, dummies(d, ['AGEP', 'SCHL', 'POVPIP'], ['MAR', 'RAC1P', 'DIS', 'ESP', 'MIG', 'CIT', 'PUMA']), d.Female, (d.JWMNP <= 20).astype(int)))
    d = a[(a.AGEP < 65) & (a.PINCP <= 30000) & (a.Black >= 0)].reset_index(drop=True)
    yield ('Coverage, race', *cut(d, dummies(d, ['AGEP', 'SCHL', 'PINCP'], ['MAR', 'SEX', 'DIS', 'ESP', 'CIT', 'MIG', 'MIL', 'ANC', 'NATIVITY', 'DEAR', 'DEYE', 'DREM', 'ESR', 'FER']), d.Black, (d.PUBCOV == 1).astype(int)))
    d = a[(a.AGEP > 16) & (a.AGEP < 90)].reset_index(drop=True)
    yield ('Employment, sex', *cut(d, dummies(d, ['AGEP', 'SCHL'], ['MAR', 'RAC1P', 'DIS', 'ESP', 'MIG', 'CIT', 'MIL', 'ANC', 'NATIVITY', 'DEAR', 'DEYE', 'DREM']), d.Female, (d.ESR == 1).astype(int)))
    d = a[(a.AGEP > 16) & (a.PINCP > 100) & (a.WKHP > 0) & (a.Black >= 0)].reset_index(drop=True)
    d['OCC'] = d.OCCP.fillna(0).astype(float) // 1000
    yield ('Income, race', *cut(d, dummies(d, ['AGEP', 'SCHL', 'WKHP'], ['MAR', 'SEX', 'COW', 'OCC']), d.Black, (d.PINCP > 50000).astype(int)))
    h = pd.read_csv(D + 'hmda_ga_2018_2022.csv', low_memory=False)
    num = ['loan_amount', 'income', 'loan_term', 'tract_minority_population_percent', 'tract_to_msa_income_percentage']
    cat = ['loan_type', 'lien_status', 'debt_to_income_ratio', 'occupancy_type', 'applicant_age', 'total_units',
           'conforming_loan_limit', 'derived_loan_product_type', 'business_or_commercial_purpose']
    for label, col, one, zero in [('Loans GA, race', 'derived_race', 'Black or African American', 'White'), ('Loans GA, sex', 'derived_sex', 'Female', 'Male')]:
        d = h[h[col].isin([one, zero])]
        d = d.groupby('activity_year').sample(60000, random_state=0).reset_index(drop=True)   # 60,000 per year, to limit computing
        b = d.activity_year <= 2019
        M = d[num].apply(pd.to_numeric, errors='coerce'); M = M.fillna(M[b].median())
        X = pd.concat([M, pd.get_dummies(d[cat].astype(str), drop_first=True)], axis=1).astype(float)
        yield label, X, (d[col] == one).astype(int), (d.action_taken == 1).astype(int), b, d.activity_year == 2020, d.activity_year >= 2021
