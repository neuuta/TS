import numpy as np
from statsmodels.tsa.stattools import adfuller, acf


def detrend(y):
    t = np.arange(len(y))
    return y - np.polyval(np.polyfit(t, y, 2), t)


def detect_period(y, threshold=0.3):
    r = acf(detrend(y), nlags=len(y) // 4)
    for lag in range(2, len(r) - 1):
        if r[lag] > threshold and r[lag] >= r[lag - 1] and r[lag] >= r[lag + 1] and min(r[1:lag]) < 0:
            return lag
    return None


def residual_after_structure(y, period):
    t = np.arange(len(y))
    resid = detrend(y)
    if period:
        means = np.array([resid[t % period == s].mean() for s in range(period)])
        resid = resid - means[t % period]
    return resid


def analyze(y):
    period = detect_period(y)
    resid = residual_after_structure(y, period)
    half = len(resid) // 2
    log = bool(period) and np.std(resid[half:]) / np.std(resid[:half]) > 1.25
    if log:
        resid = residual_after_structure(np.log(y), period)
    props = {
        'період сезонності': period,
        'мультиплікативна сезонність': log,
        'ADF p залишків': adfuller(resid)[1],
        'автокореляція залишків': np.corrcoef(resid[:-1], resid[1:])[0, 1],
        'частка поясненої дисперсії': 1 - np.var(resid) / np.var(np.log(y) if log else y),
    }
    return props


def choose_family(props):
    deterministic = props['ADF p залишків'] < 0.05 and props['автокореляція залишків'] < 0.5
    if deterministic:
        return 'регресія', 'залишки після тренду і сезонності стаціонарні та слабко корельовані'
    return 'експоненційне згладжування', 'залишки нестаціонарні або сильно корельовані (стохастична динаміка)'
