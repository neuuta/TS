import numpy as np
import pandas as pd

REGIONS = {'EUROPE REGION Registrations': 'Європа', 'AFRICA MIDDLE EAST INDIA REGION': 'Африка, Бл. Схід, Індія',
           'EURASIA REGION': 'Євразія', 'AMERICAS REGION': 'Америка', 'ASIA PACIFIC REGION': 'Азія-Тихоокеанський'}
STOP = 'WORLDWIDE excl IRAN'
SKIP = ['Sales', 'VNI', 'Other', 'REGION', 'Region', 'States', 'Countries', 'Brokers', 'Subsidiaries', 'Importers',
        'Africa', 'Ocean', 'Territories', 'Caucas', 'CEIS', 'G9', 'Nordic', 'Iberia', 'Benelux', 'Mid CE',
        'Adriatic', 'Central', 'Total', 'CKD', 'CBU', 'KSA', 'GCC', 'RME', 'DT ', 'ISR', 'DOM', 'ASEAN', 'IRAN',
        'MOROCCO', 'Korea', 'Poland+', 'Europe']
COLS = {2: 'TIV_дек', 3: 'TIV_дек_y1', 6: 'обсяг_дек', 7: 'обсяг_дек_y1', 10: 'MS_дек', 11: 'MS_дек_y1',
        14: 'TIV', 15: 'TIV_y1', 18: 'обсяг', 19: 'обсяг_y1', 22: 'MS', 23: 'MS_y1'}


def parse(filename):
    raw = pd.read_excel(filename, header=None).iloc[9:]
    rows, region = [], None
    for _, r in raw.iterrows():
        name = str(r[0]).strip()
        if name == STOP:
            break
        if name in REGIONS:
            region = REGIONS[name]
            rows.append({'назва': region, 'рівень': 'регіон', 'регіон': region,
                         **{v: pd.to_numeric(r[k], errors='coerce') for k, v in COLS.items()}})
            continue
        if region is None or name == 'nan' or any(s in name for s in SKIP) or name in ('South', 'North', 'East'):
            continue
        rows.append({'назва': name, 'рівень': 'країна', 'регіон': region,
                     **{v: pd.to_numeric(r[k], errors='coerce') for k, v in COLS.items()}})
    d = pd.DataFrame(rows).drop_duplicates('назва')
    regions = d[d['рівень'] == 'регіон'].set_index('назва')
    countries = d[(d['рівень'] == 'країна')].dropna(subset=['TIV', 'TIV_y1', 'обсяг', 'обсяг_y1', 'MS'])
    countries = countries[(countries['обсяг'] > 0) & (countries['MS'] < 100)].set_index('назва')
    print(f"Data_Set_1 (Renault World Sales, грудень 2020): регіонів = {len(regions)}, країн = {len(countries)}")
    return regions, countries


def preliminary(regions, countries):
    print("\n--- Попередній аналіз ---")
    print(f"пропуски в показниках країн: {int(countries.isna().sum().sum())}")
    total, part = regions['обсяг'].sum(), countries['обсяг'].sum()
    print(f"продажі групи 2020 = {total:.0f} од., з них по відібраних країнах = {part:.0f} ({part / total * 100:.1f} %)")
    print(f"обсяг ринку (TIV) регіонів 2020 = {regions['TIV'].sum():.0f} тис. од.")
    v = countries['обсяг']
    print(f"продажі на країну: медіана = {v.median():.0f}, середнє = {v.mean():.0f}, макс = {v.max():.0f} "
          f"({v.idxmax()}), коеф. варіації = {v.std() / v.mean():.2f}")
    print(f"частка ринку: медіана = {countries['MS'].median():.2f} %, макс = {countries['MS'].max():.2f} % "
          f"({countries['MS'].idxmax()})")
    print(f"країн зі зростанням продажів: {(countries['обсяг'] > countries['обсяг_y1']).sum()} з {len(countries)}")
    return np.log10(v)
