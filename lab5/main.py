import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import r2_score
import sliding_window as sw
import stat_learning as sl

warnings.filterwarnings('ignore')
FRACTIONS = [0.5, 1.0, 1.5, 2.0]


def load_real():
    d = pd.read_excel('data/Oschadbank (USD).xls')
    return d['Купівля'].values.astype(float)


def load_synthetic(n=3000):
    rng = np.random.default_rng(42)
    t = np.arange(n)
    return 10 + 0.01 * t + 5e-5 * t ** 2 + rng.uniform(-15, 15, n)


def properties(y, title):
    print(f"\n--- Властивості ряду: {title} ---")
    print(f"кількість вимірів = {len(y)}, середнє = {np.mean(y):.3f}, СКВ = {np.std(y):.3f}")
    print(f"ADF p-value: ряд = {adfuller(y)[1]:.4f}, перші різниці = {adfuller(np.diff(y))[1]:.4f}")
    r1 = np.corrcoef(np.diff(y)[:-1], np.diff(y)[1:])[0, 1]
    print(f"автокореляція перших різниць (лаг 1) = {r1:.3f}")


def fit_r2(y, fitted, skip=5):
    m = ~np.isnan(fitted)
    m[:skip] = False
    return r2_score(y[m], fitted[m])


def horizon_metrics(test, forecast, n_obs):
    rmse, mape = [], []
    for f in FRACTIONS:
        h = int(f * n_obs)
        e = forecast[:h] - test[:h]
        rmse.append(np.sqrt(np.mean(e ** 2)))
        mape.append(np.mean(np.abs(e / test[:h])) * 100)
    return rmse, mape


def run(title, y, n_obs):
    print(f"\n==================== {title} ====================")
    train, test = y[:n_obs], y[n_obs:]
    horizon = len(test)
    print(f"інтервал спостереження = {n_obs}, прогноз на {horizon} вимірів (до 2.0 інтервалу)")
    properties(train, title)

    w_flat, _ = sw.optimize_ma(train)
    w_trend, _ = sw.optimize_ma(train, trend=True)
    order, aic = sw.optimize_arima(train)
    degree, _ = sl.optimize_lsm(train)
    print("\n--- Оптимізація параметрів ---")
    print(f"MA: оптимальне вікно = {w_flat}")
    print(f"MA з трендом: оптимальне вікно = {w_trend}")
    print(f"ARIMA: оптимальний порядок (p,d,q) = {order}, AIC = {aic:.2f}")
    print(f"МНК: оптимальний степінь полінома = {degree}")

    results = {}
    results['MA, w=10 (базова)'] = (sw.ma_forecast(train, 10, horizon), sw.moving_average(train, 10))
    results[f'MA, w={w_flat}'] = (sw.ma_forecast(train, w_flat, horizon), sw.moving_average(train, w_flat))
    results[f'MA з трендом, w={w_trend}'] = (sw.ma_forecast(train, w_trend, horizon, trend=True),
                                             sw.moving_average(train, w_trend))
    results['ARIMA(1,1,1) (базова)'] = sw.arima_forecast(train, (1, 1, 1), horizon)
    results[f'ARIMA{order}'] = sw.arima_forecast(train, order, horizon)
    results[f'МНК, степінь {degree}'] = sl.lsm_forecast(train, degree, horizon)
    results['alfa-beta-gamma'] = sl.abgf_forecast(train, horizon)

    print("\n--- Якість моделей: R^2 на інтервалі спостереження та RMSE / MAPE прогнозу ---")
    print(f"{'метод':<26}{'R^2':>8}" + ''.join(f"{'RMSE ' + str(f):>11}" for f in FRACTIONS)
          + ''.join(f"{'MAPE ' + str(f):>11}" for f in FRACTIONS))
    table = {}
    for name, (fc, fitted) in results.items():
        rmse, mape = horizon_metrics(test, np.asarray(fc), n_obs)
        table[name] = rmse
        print(f"{name:<26}{fit_r2(train, np.asarray(fitted)):8.4f}" + ''.join(f"{v:11.3f}" for v in rmse)
              + ''.join(f"{v:10.2f}%" for v in mape))
    best = min(table, key=lambda k: table[k][1])
    print(f"=> найкращий прогноз на 1.0 інтервалу: {best}")

    t = np.arange(len(y))
    plt.figure(figsize=(14, 9))
    plt.subplot(2, 1, 1)
    plt.plot(t, y, color='lightgray', label='Дані')
    plt.axvline(n_obs, color='black', linestyle='--')
    for f in FRACTIONS:
        plt.axvline(n_obs + f * n_obs, color='gray', linestyle=':', linewidth=1)
    for name, (fc, _) in results.items():
        if 'базова' not in name:
            plt.plot(t[n_obs:], fc, linewidth=2, label=name)
    plt.title(f'{title}: екстраполяція на 0.5, 1.0, 1.5, 2.0 інтервалу спостереження')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 1, 2)
    width = 0.8 / len(table)
    for i, (name, rmse) in enumerate(table.items()):
        plt.bar(np.arange(4) + i * width, rmse, width, label=name)
    plt.xticks(np.arange(4) + 0.4 - width / 2, [f'{f} інтервалу' for f in FRACTIONS])
    plt.yscale('log')
    plt.title('RMSE прогнозу за горизонтами')
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()


real = load_real()
plt.figure(figsize=(12, 4))
plot_acf(np.diff(real[:116]), lags=20, ax=plt.subplot(1, 2, 1), title='ACF перших різниць курсу')
plot_pacf(np.diff(real[:116]), lags=20, ax=plt.subplot(1, 2, 2), title='PACF перших різниць курсу')
plt.tight_layout()

run('Курс купівлі USD (Ощадбанк)', real, 116)
run('Синтетичні дані Лр1-3 (квадратичний тренд + рівномірний шум)', load_synthetic(), 1000)
plt.show()
