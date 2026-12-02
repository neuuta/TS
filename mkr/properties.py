import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller

MONTHS = ['січ', 'лют', 'бер', 'кві', 'тра', 'чер', 'лип', 'сер', 'вер', 'жов', 'лис', 'гру']


def statistics(ts):
    print("\n--- Статистичні характеристики ---")
    d = {'середнє, °C': ts.mean(), 'медіана, °C': ts.median(), 'СКВ, °C': ts.std(), 'дисперсія': ts.var(),
         'мінімум, °C': ts.min(), 'максимум, °C': ts.max(), 'квартиль 25 %': ts.quantile(0.25),
         'квартиль 75 %': ts.quantile(0.75), 'асиметрія': stats.skew(ts), 'ексцес': stats.kurtosis(ts)}
    for k, v in d.items():
        print(f"{k:<16} {v:8.3f}")
    print(f"мінімум {ts.idxmin().date()}, максимум {ts.idxmax().date()}")
    p = stats.normaltest(ts).pvalue
    print(f"тест нормальності Д'Агостіно: p = {p:.2e} -> {'нормальний' if p > 0.05 else 'не нормальний'} розподіл")
    return d


def lsq(F, y):
    C = np.linalg.solve(F.T @ F, F.T @ y)
    return C, F @ C


def trend(ts):
    print("\n--- Тренд ---")
    t = (ts.index - ts.index[0]).days.values / 365.25
    w = 2 * np.pi * t
    F = np.column_stack([np.ones_like(t), t, np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
    C, fit = lsq(F, ts.values)
    e = ts.values - fit
    cov = np.linalg.inv(F.T @ F) * (e @ e) / (len(t) - F.shape[1])
    se = np.sqrt(cov[1, 1])
    p = 2 * (1 - stats.t.cdf(abs(C[1] / se), len(t) - F.shape[1]))
    yearly = ts.groupby(ts.index.year).mean()
    print(f"МНК-модель: y = c0 + c1*t + гармоніки 1 та 2 (t у роках)")
    print(f"лінійний тренд c1 = {C[1]:.4f} °C/рік ({C[1] * 10:.2f} °C за 10 років), "
          f"станд. похибка = {se:.4f}, p = {p:.4f}")
    print(f"R2 моделі = {1 - e.var() / ts.var():.4f}")
    print("середньорічна температура: " + ', '.join(f"{y}: {v:.2f}" for y, v in yearly.items()))
    rolling = ts.rolling(365, center=True).mean()
    return C, fit, rolling, yearly


def seasonality(ts, C):
    print("\n--- Сезонність ---")
    stl = STL(ts, period=365, robust=True).fit()
    s, r = stl.seasonal, stl.resid
    fs = max(0, 1 - r.var() / (s + r).var())
    ft = max(0, 1 - r.var() / (stl.trend + r).var())
    amp = np.hypot(C[2], C[3])
    peak = (np.degrees(np.arctan2(C[3], C[2])) % 360) / 360 * 365.25
    print(f"STL (період 365 днів): сила сезонності Fs = {fs:.3f}, сила тренду Ft = {ft:.3f}")
    print(f"частка дисперсії: сезонна = {s.var() / ts.var() * 100:.1f} %, залишок = {r.var() / ts.var() * 100:.1f} %")
    print(f"річна гармоніка: амплітуда = {amp:.2f} °C, розмах = {2 * amp:.2f} °C, "
          f"найтепліший день року ~ {int(peak)} (≈ {(pd.Timestamp('2021-01-01') + pd.Timedelta(days=peak)).strftime('%d.%m')})")
    monthly = ts.groupby(ts.index.month).agg(['mean', 'std', 'min', 'max'])
    monthly.index = MONTHS
    print("середньомісячні значення, °C:")
    print(monthly.round(2).T.to_string())
    for name, x in [('вихідний ряд', ts), ('залишок після STL', r)]:
        p = adfuller(x.values, autolag='AIC')[1]
        print(f"тест ADF ({name}): p = {p:.4f} -> {'стаціонарний' if p < 0.05 else 'нестаціонарний'}")
    return stl, monthly, fs
