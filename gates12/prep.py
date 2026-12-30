"""Joins the public files of all remaining US states into the four census regions and keeps the columns used. No identifiers.
Usage: python prep.py <download folder>"""
import os, sys, zipfile
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, 'data', ''); C = os.path.join(sys.argv[1], '')
REGION = {'northeast': 'ct me ma nh ri vt', 'midwest': 'in ia ks mn mo ne nd sd wi', 'south': 'al ar de dc ky la ms ok sc tn wv', 'west': 'ak az co hi id mt nv nm or ut wy'}
acs = ['AGEP', 'SCHL', 'POVPIP', 'MAR', 'RAC1P', 'DIS', 'ESP', 'MIG', 'CIT', 'SEX', 'ESR', 'PINCP', 'PUBCOV', 'MIL', 'ANC', 'NATIVITY', 'DEAR', 'DEYE', 'DREM', 'FER', 'WKHP', 'OCCP', 'COW']
hm = ['activity_year', 'action_taken', 'derived_race', 'derived_sex', 'loan_amount', 'income', 'loan_term', 'tract_minority_population_percent', 'tract_to_msa_income_percentage',
      'loan_type', 'lien_status', 'debt_to_income_ratio', 'occupancy_type', 'applicant_age', 'total_units', 'conforming_loan_limit', 'derived_loan_product_type', 'business_or_commercial_purpose']
CAP = 120000
for r, states in REGION.items():
    P = []
    for s in states.split():
        for year in (2016, 2017, 2018, 2019, 2021):
            z = zipfile.ZipFile(C + f'{s}{year}.zip'); name = [n for n in z.namelist() if n.lower().endswith('.csv')][0]
            d = pd.read_csv(z.open(name), usecols=lambda c: c in acs); d = d[d.AGEP > 0].apply(pd.to_numeric, errors='coerce').astype('float32'); d['year'] = year; P.append(d)
    pd.concat(P).to_pickle(D + f'acs_{r}.pkl'); del P
    H = {'race': [], 'sex': []}
    for y in range(2018, 2023):
        d = pd.concat([pd.read_csv(C + f'hmda_{s}_{y}.csv', usecols=hm, low_memory=False) for s in states.split()])
        for k, keep in (('race', ['White', 'Black or African American']), ('sex', ['Male', 'Female'])):
            q = d[d[f'derived_{k}'].isin(keep)]; H[k].append(q.sample(min(len(q), CAP), random_state=0))
    for k, v in H.items(): pd.concat(v).to_csv(D + f'hmda_{r}_{k}.csv.gz', index=False)
    print(r, 'done', flush=True)
