import itertools
import numpy as np
from statsmodels.tsa.arima.model import ARIMA


def moving_average(y, window):
    y = np.asarray(y, dtype=float)
    out = np.full(len(y), np.nan)
    c = np.cumsum(np.insert(y, 0, 0))
    out[window - 1:] = (c[window:] - c[:-window]) / window
    return out


def ma_forecast(y, window, horizon, trend=False):
    sm = moving_average(y, window)
    level = sm[-1]
    if not trend:
        return np.full(horizon, level)
    k = min(window, len(y) - window)
    slope = (sm[-1] - sm[-1 - k]) / k
    h = np.arange(1, horizon + 1)
    return level + slope * (h + (window - 1) / 2)


def optimize_ma(y, trend=False):
    n_fit = int(len(y) * 2 / 3)
    windows = range(2, n_fit // 4)
    fit, val = y[:n_fit], y[n_fit:]
    errors = [np.sqrt(np.mean((ma_forecast(fit, w, len(val), trend) - val) ** 2)) for w in windows]
    best = list(windows)[int(np.argmin(errors))]
    return best, min(errors)


def arima_fit(y, order):
    trend = 'c' if order[1] == 0 else ('t' if order[1] == 1 else 'n')
    return ARIMA(y, order=order, trend=trend).fit()


def arima_forecast(y, order, horizon):
    model = arima_fit(y, order)
    return model.forecast(horizon), model.fittedvalues


def optimize_arima(y, p_values=range(0, 4), d_values=range(0, 3), q_values=range(0, 4)):
    best_order, best_aic = None, np.inf
    for order in itertools.product(p_values, d_values, q_values):
        try:
            aic = arima_fit(y, order).aic
        except Exception:
            continue
        if aic < best_aic:
            best_order, best_aic = order, aic
    return best_order, best_aic
