import numpy as np
from sklearn.linear_model import LinearRegression


def trend_features(t, n, degree, period):
    x = t / n
    cols = [x ** d for d in range(1, degree + 1)]
    if period:
        for s in range(1, period):
            cols.append((t % period == s).astype(float))
    return np.column_stack(cols)


class TrendRegression:
    def __init__(self, degree, period=None, log=False):
        self.degree, self.period, self.log = degree, period, log

    def fit(self, y):
        self.n = len(y)
        t = np.arange(self.n)
        target = np.log(y) if self.log else y
        self.model = LinearRegression().fit(trend_features(t, self.n, self.degree, self.period), target)
        return self

    def predict(self, start, stop):
        t = np.arange(start, stop)
        p = self.model.predict(trend_features(t, self.n, self.degree, self.period))
        return np.exp(p) if self.log else p


class LagRegression:
    def __init__(self, lags):
        self.lags = lags

    def fit(self, y):
        self.y = np.asarray(y, dtype=float)
        p = self.lags
        X = np.column_stack([self.y[p - i - 1:len(self.y) - i - 1] for i in range(p)] + [np.arange(p, len(self.y))])
        self.model = LinearRegression().fit(X, self.y[p:])
        self.fitted = np.concatenate([self.y[:p], self.model.predict(X)])
        return self

    def predict(self, start, stop):
        if stop <= len(self.y):
            return self.fitted[start:stop]
        hist = list(self.y)
        for t in range(len(self.y), stop):
            x = [hist[t - i - 1] for i in range(self.lags)] + [t]
            hist.append(self.model.predict([x])[0])
        return np.array(hist[start:stop])


def candidates(period, log):
    models = {}
    for d in (1, 2, 3):
        models[f'Поліном {d} ст.'] = TrendRegression(d)
        if period:
            models[f'Поліном {d} ст. + сезонність'] = TrendRegression(d, period, log)
    for p in (1, 2, 3):
        models[f'Авторегресія, {p} лаг(и)'] = LagRegression(p)
    return models


def select(train, period, log):
    n_fit = int(len(train) * 2 / 3)
    fit_part, val = train[:n_fit], train[n_fit:]
    errors = {}
    for name, model in candidates(period, log).items():
        pred = model.fit(fit_part).predict(n_fit, len(train))
        errors[name] = np.sqrt(np.mean((pred - val) ** 2))
    best = min(errors, key=errors.get)
    model = candidates(period, log)[best].fit(train)
    return best, model, errors
