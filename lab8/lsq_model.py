import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def lsq(F, y):
    C = np.linalg.solve(F.T @ F, F.T @ y)
    e = y - F @ C
    r2 = 1 - e @ e / np.sum((y - y.mean()) ** 2)
    return C, r2


def fit(countries):
    d = countries[(countries['обсяг_y1'] > 0) & (countries['TIV_y1'] > 0)]
    y = np.log(d['обсяг'].values)
    ones = np.ones(len(d))
    lv, lt, lt1 = np.log(d['обсяг_y1'].values), np.log(d['TIV'].values), np.log(d['TIV_y1'].values)
    models = {
        'M1: ln V = a + b ln TIV': np.column_stack([ones, lt]),
        'M2: ln V = a + b ln V(y-1)': np.column_stack([ones, lv]),
        'M3: ln V = a + b ln V(y-1) + c ln(TIV / TIV(y-1))': np.column_stack([ones, lv, lt - lt1]),
    }
    print("\n--- МНК-моделі продажів країн (log-log) ---")
    res = {}
    for name, F in models.items():
        C, r2 = lsq(F, y)
        res[name] = (C, r2)
        print(f"{name:<52} R2 = {r2:.4f}, коефіцієнти = {np.round(C, 4)}")
    C = res['M3: ln V = a + b ln V(y-1) + c ln(TIV / TIV(y-1))'][0]
    print(f"еластичність продажів за ринком (M1) = {res['M1: ln V = a + b ln TIV'][0][1]:.3f}; "
          f"інерційність (M3) = {C[1]:.3f}, вплив зміни ринку (M3) = {C[2]:.3f}")
    return d, res, C


def forecast(countries, C, scenarios=(-5, 0, 5)):
    d = countries[countries['обсяг'] > 0]
    lv = np.log(d['обсяг'].values)
    rows = {}
    for s in scenarios:
        rows[f'ринок {s:+d} %'] = np.exp(C[0] + C[1] * lv + C[2] * np.log(1 + s / 100))
    rows['за часткою грудня, ринок 0 %'] = (d['TIV'] * 1000 * d['MS_дек'].fillna(d['MS']) / 100).values
    f = pd.DataFrame(rows, index=d.index)
    f.insert(0, 'обсяг 2020', d['обсяг'].values)
    total = f.sum()
    print("\n--- Прогноз продажів на 2021 р. (модель M3, сценарії зміни ринку) ---")
    print((f.sort_values('обсяг 2020', ascending=False).head(10)).round(0).to_string())
    print("усього по країнах: " + ', '.join(f"{k}: {v:.0f}" for k, v in total.items()))
    return f


def plot(d, res):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    C1, r1 = res['M1: ln V = a + b ln TIV']
    x = np.log(d['TIV'])
    ax[0].scatter(x, np.log(d['обсяг']), s=12, alpha=0.6)
    xs = np.linspace(x.min(), x.max(), 50)
    ax[0].plot(xs, C1[0] + C1[1] * xs, color='tab:red', label=f'МНК, R² = {r1:.2f}')
    ax[0].set_xlabel('ln TIV (обсяг ринку, тис. од.)')
    ax[0].set_ylabel('ln продажів Renault')
    ax[0].set_title('M1: продажі та обсяг ринку')
    ax[0].legend()
    ax[0].grid(True)
    C2, r2 = res['M2: ln V = a + b ln V(y-1)']
    x = np.log(d['обсяг_y1'])
    ax[1].scatter(x, np.log(d['обсяг']), s=12, alpha=0.6)
    xs = np.linspace(x.min(), x.max(), 50)
    ax[1].plot(xs, C2[0] + C2[1] * xs, color='tab:red', label=f'МНК, R² = {r2:.2f}')
    ax[1].plot(xs, xs, color='gray', linestyle='--', label='без змін')
    ax[1].set_xlabel('ln продажів 2019')
    ax[1].set_ylabel('ln продажів 2020')
    ax[1].set_title('M2: продажі 2020 та 2019')
    ax[1].legend()
    ax[1].grid(True)
    plt.tight_layout()
