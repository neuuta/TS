import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def candidates(period):
    models = {
        'SES (просте)': dict(trend=None, seasonal=None),
        'Holt (лінійний тренд)': dict(trend='add', seasonal=None),
        'Holt (згасаючий тренд)': dict(trend='add', damped_trend=True, seasonal=None),
    }
    if period:
        models['Holt-Winters (адитивний)'] = dict(trend='add', seasonal='add', seasonal_periods=period)
        models['Holt-Winters (мультиплікативний)'] = dict(trend='add', seasonal='mul', seasonal_periods=period)
    return models


def fit(y, params):
    return ExponentialSmoothing(y, initialization_method='estimated', **params).fit()


def select(train, period):
    results = {}
    for name, params in candidates(period).items():
        try:
            m = fit(train, params)
        except Exception:
            continue
        results[name] = (m.aicc, m)
    best = min(results, key=lambda k: results[k][0])
    return best, results
