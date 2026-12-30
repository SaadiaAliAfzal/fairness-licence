"""Cuts the downloaded files of the six states to the columns used. No identifiers. At most 80,000 people a year per state are
kept (random draw, fixed seed). Usage: python prep.py <download folder>"""
import os, sys, zipfile
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, 'data', ''); C = os.path.join(sys.argv[1], '')
STATES = ('ca', 'fl', 'pa', 'il', 'oh', 'nc')
acs = ['AGEP', 'SCHL', 'POVPIP', 'MAR', 'RAC1P', 'DIS', 'ESP', 'MIG', 'CIT', 'PUMA', 'SEX', 'ESR', 'JWMNP', 'PINCP', 'PUBCOV', 'MIL',
       'ANC', 'NATIVITY', 'DEAR', 'DEYE', 'DREM', 'FER', 'WKHP', 'OCCP', 'COW']
hm = ['activity_year', 'action_taken', 'derived_race', 'derived_sex', 'loan_amount', 'income', 'loan_term', 'tract_minority_population_percent',
      'tract_to_msa_income_percentage', 'loan_type', 'lien_status', 'debt_to_income_ratio', 'occupancy_type', 'applicant_age', 'total_units',
      'conforming_loan_limit', 'derived_loan_product_type', 'business_or_commercial_purpose']
for s in STATES:
    parts = []
    for year in (2016, 2017, 2018, 2019, 2021):
        z = zipfile.ZipFile(C + f'{s}{year}.zip'); name = [n for n in z.namelist() if n.lower().endswith('.csv')][0]
        d = pd.read_csv(z.open(name), usecols=lambda c: c in acs)
        if len(d) > 80000: d = d.sample(80000, random_state=0)
        d['year'] = year; parts.append(d)
    pd.concat(parts).to_csv(D + f'acs_{s}.csv.gz', index=False)
    h = []
    for y in range(2018, 2023):
        d = pd.read_csv(C + f'hmda_{s}_{y}.csv', usecols=hm, low_memory=False)
        h.append(d[d.derived_race.isin(['White', 'Black or African American']) | d.derived_sex.isin(['Male', 'Female'])])
    pd.concat(h).to_csv(D + f'hmda_{s}.csv.gz', index=False); print(s, 'done', flush=True)
