import numpy as np


def lsm_fit(y, degree):
    t = np.arange(len(y))
    return np.polyfit(t, y, degree)


def lsm_forecast(y, degree, horizon):
    c = lsm_fit(y, degree)
    t = np.arange(len(y) + horizon)
    return np.polyval(c, t[len(y):]), np.polyval(c, t[:len(y)])


def optimize_lsm(y, degrees=(1, 2, 3)):
    n_fit = int(len(y) * 2 / 3)
    fit, val = y[:n_fit], y[n_fit:]
    errors = [np.sqrt(np.mean((lsm_forecast(fit, d, len(val))[0] - val) ** 2)) for d in degrees]
    return degrees[int(np.argmin(errors))], min(errors)


def abgf(y):
    x, v, a = 0.0, 0.0, 0.0
    out = np.zeros(len(y))
    for k in range(len(y)):
        x_p = x + v + 0.5 * a
        v_p = v + a
        r = y[k] - x_p
        d = (k + 1) * (k + 2) * (k + 3)
        x = x_p + 3 * (3 * k * k + 3 * k + 2) / d * r
        v = v_p + 18 * (2 * k + 1) / d * r
        a = a + 60 / d * r
        out[k] = x
    return out, (x, v, a)


def abgf_forecast(y, horizon):
    out, (x, v, a) = abgf(y)
    h = np.arange(1, horizon + 1)
    return x + v * h + 0.5 * a * h ** 2, out
