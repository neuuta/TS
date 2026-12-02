import os
import requests
import pandas as pd

URL = 'https://archive-api.open-meteo.com/v1/archive'
CITY = {'name': 'Київ', 'latitude': 50.45, 'longitude': 30.52}
FILE = os.path.join('data', 'kyiv_temperature.csv')


def scrape(start='2015-01-01', end='2024-12-31'):
    params = {'latitude': CITY['latitude'], 'longitude': CITY['longitude'], 'start_date': start, 'end_date': end,
              'daily': 'temperature_2m_mean', 'timezone': 'Europe/Kyiv'}
    print(f"Запит до {URL} ({CITY['name']}, {start} - {end})")
    r = requests.get(URL, params=params, timeout=60)
    r.raise_for_status()
    js = r.json()
    ts = pd.Series(js['daily']['temperature_2m_mean'], index=pd.to_datetime(js['daily']['time']),
                   name='temperature', dtype=float)
    os.makedirs('data', exist_ok=True)
    ts.to_csv(FILE, index_label='date')
    print(f"отримано {len(ts)} вимірів, збережено у {FILE}")
    return ts


def load():
    try:
        ts = scrape()
    except requests.RequestException as e:
        print(f"сайт недоступний ({e}), використано збережений файл {FILE}")
        ts = pd.read_csv(FILE, index_col=0, parse_dates=True)['temperature']
    missing = ts.isna().sum()
    ts = ts.asfreq('D').interpolate()
    print(f"пропусків: {missing}, період: {ts.index[0].date()} - {ts.index[-1].date()}, вимірів: {len(ts)}")
    return ts
