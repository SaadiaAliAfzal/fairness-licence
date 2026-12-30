"""Restores the three large data files that are stored compressed. Run once after download: python unpack_data.py"""
import gzip, os, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
for f in ('data/hmda_md_2018_2022.csv', 'fresh_test/data/hmda_ga_2018_2022.csv', 'fresh_test/data/acs_ga_raw.csv'):
    p = os.path.join(HERE, *f.split('/'))
    if not os.path.exists(p):
        with gzip.open(p + '.gz', 'rb') as a, open(p, 'wb') as b: shutil.copyfileobj(a, b)
    print('ready:', f)
