import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error
import exp_smoothing as es
import regression_models as rm
import model_selection as ms

warnings.filterwarnings('ignore')


def load_synthetic(n=1500):
    rng = np.random.default_rng(42)
    t = np.arange(n)
    return 10 + 0.01 * t + 5e-5 * t ** 2 + rng.uniform(-15, 15, n)


def load_usd():
    return pd.read_excel('data/Oschadbank (USD).xls')['Купівля'].values.astype(float)


def load_air():
    return pd.read_csv('data/AirPassengers.csv')['#Passengers'].values.astype(float)


def kpi(train, fitted, test, forecast):
    return {
        'R2 (навчання)': r2_score(train, fitted),
        'RMSE': np.sqrt(np.mean((forecast - test) ** 2)),
        'MAE': mean_absolute_error(test, forecast),
        'MAPE, %': np.mean(np.abs((forecast - test) / test)) * 100,
    }


def print_kpi(name, k):
    print(f"{name:<56}" + ''.join(f"{key} = {v:9.4f}   " for key, v in k.items()))


def run(title, y):
    print(f"\n==================== {title} ====================")
    n_obs = int(len(y) * 2 / 3)
    train, test = y[:n_obs], y[n_obs:]
    print(f"вимірів = {len(y)}, навчання = {n_obs}, екстраполяція = {len(test)} (0.5 інтервалу спостереження)")

    props = ms.analyze(train)
    print("\n--- Властивості даних ---")
    for k, v in props.items():
        print(f"{k:<30} {v}")
    family, reason = ms.choose_family(props)
    print(f"Алгоритм вибору рекомендує: {family} ({reason})")

    period, log = props['період сезонності'], props['мультиплікативна сезонність']

    es_best, es_all = es.select(train, period)
    print("\n--- Експоненційне згладжування: вибір моделі за AICc ---")
    for name, (aicc, m) in es_all.items():
        print(f"{name:<36} AICc = {aicc:10.2f}")
    es_model = es_all[es_best][1]
    es_fc = es_model.forecast(len(test))
    es_kpi = kpi(train, es_model.fittedvalues, test, es_fc)

    rg_best, rg_model, rg_err = rm.select(train, period, log)
    print("\n--- Регресійні моделі: вибір за RMSE на валідації ---")
    for name, e in rg_err.items():
        print(f"{name:<36} RMSE валідації = {e:10.3f}")
    rg_fit = rg_model.predict(0, n_obs)
    rg_fc = rg_model.predict(n_obs, len(y))
    rg_kpi = kpi(train, rg_fit, test, rg_fc)

    print("\n--- KPI обраних моделей (екстраполяція на 0.5 інтервалу) ---")
    print_kpi(f"Експ. згладжування: {es_best}", es_kpi)
    print_kpi(f"Регресія: {rg_best}", rg_kpi)
    actual = 'регресія' if rg_kpi['RMSE'] < es_kpi['RMSE'] else 'експоненційне згладжування'
    print(f"Фактично кращий метод: {actual} -> рекомендацію {'ПІДТВЕРДЖЕНО' if actual == family else 'не підтверджено'}")

    t = np.arange(len(y))
    plt.figure(figsize=(12, 5))
    plt.plot(t, y, color='lightgray', label='Дані')
    plt.plot(t[:n_obs], es_model.fittedvalues, color='green', linewidth=1)
    plt.plot(t[n_obs:], es_fc, color='green', linewidth=2, label=f'Експ. згладжування: {es_best}')
    plt.plot(t[:n_obs], rg_fit, color='blue', linewidth=1)
    plt.plot(t[n_obs:], rg_fc, color='blue', linewidth=2, label=f'Регресія: {rg_best}')
    plt.axvline(n_obs, color='black', linestyle='--')
    plt.title(f'{title}: рекомендовано – {family}')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    return family, actual


summary = {}
for title, data in [('Синтетичні дані Лр1-2 (квадратичний тренд + рівномірний шум)', load_synthetic()),
                    ('Курс купівлі USD (Ощадбанк)', load_usd()),
                    ('AirPassengers (тренд + сезонність)', load_air())]:
    summary[title] = run(title, data)

print("\n==================== Перевірка алгоритму вибору ====================")
for title, (rec, act) in summary.items():
    print(f"{title:<62} рекомендовано: {rec:<28} фактично краще: {act}")
plt.show()
