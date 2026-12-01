import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def load(filename='data/Oschadbank (USD).xls'):
    d = pd.read_excel(filename)
    return pd.Series(d['Купівля'].values.astype(float), index=pd.to_datetime(d['Дата'], format='%d.%m.%Y'))


def analyze(y):
    diff = np.diff(y)
    trend = pd.Series(y).rolling(20, center=True).mean().values
    props = {
        'кількість вимірів': len(y),
        'мін / макс': f'{y.min():.2f} / {y.max():.2f}',
        'середнє / СКВ': f'{y.mean():.3f} / {y.std():.3f}',
        'ADF p-value (рівні)': round(adfuller(y)[1], 4),
        'ADF p-value (перші різниці)': round(adfuller(diff)[1], 4),
        'СКВ перших різниць': round(diff.std(), 4),
        'частка нульових різниць, %': round(np.mean(diff == 0) * 100, 1),
        'макс. стрибок за день': round(np.abs(diff).max(), 3),
        'СКВ залишку після тренду (MA-20)': round(np.nanstd(y - trend), 4),
    }
    return props, trend


class Scaler:
    def fit(self, x):
        self.mu, self.sd = np.median(x), x.std()
        return self

    def transform(self, x):
        return (x - self.mu) / self.sd

    def inverse(self, z):
        return z * self.sd + self.mu


def windows(z, window):
    X = np.array([z[i:i + window] for i in range(len(z) - window)])
    return X[..., None].astype('float32'), z[window:].astype('float32')
