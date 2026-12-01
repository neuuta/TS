import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import data_prep as dp
import nn_models as nn

warnings.filterwarnings('ignore')
WINDOW = 10
HORIZON = 30
CONFIGS = {'MLP': [[16], [32, 16], [64, 32]], 'LSTM': [[8], [16, 8], [32, 16]]}


def indicators(real, pred):
    e = pred - real
    return {'RMSE': np.sqrt(np.mean(e ** 2)), 'MAE': np.mean(np.abs(e)),
            'MAPE, %': np.mean(np.abs(e / real)) * 100}


ts = dp.load()
y = ts.values
props, trend = dp.analyze(y)
print("==================== Властивості даних: курс купівлі USD (Ощадбанк) ====================")
for k, v in props.items():
    print(f"{k:<36} {v}")

n_train = int(len(y) * 0.8)
diff = np.diff(y)
sc = dp.Scaler().fit(diff[:n_train - 1])
z = sc.transform(diff)
X, t = dp.windows(z, WINDOW)
split = n_train - 1 - WINDOW
X_tr, t_tr, X_te = X[:split], t[:split], X[split:]
test = y[n_train:]
last = y[n_train - 1:-1]
print(f"\nнавчання = {n_train} вимірів, перевірка = {len(test)}, вікно = {WINDOW}, навчальних вікон = {split}")

results = {'Наївний прогноз': {**indicators(test, last),
                               'RMSE (рекурс.)': np.sqrt(np.mean((test - y[n_train - 1]) ** 2)),
                               'параметрів': 0, 'епох': 0}}
histories, one_step, multi = {}, {}, {}
for kind, configs in CONFIGS.items():
    for units in configs:
        m = nn.build(kind, WINDOW, units)
        h = nn.train(m, X_tr, t_tr)
        p = last + sc.inverse(nn.predict(m, X_te))
        r = y[n_train - 1] + np.cumsum(sc.inverse(nn.recursive(m, z[:n_train - 1], WINDOW, len(test))))
        results[m.name] = {**indicators(test, p), 'RMSE (рекурс.)': np.sqrt(np.mean((test - r) ** 2)),
                           'параметрів': m.count_params(), 'епох': len(h['loss'])}
        histories[m.name], one_step[m.name], multi[m.name] = h, p, r
        nn.draw(m, os.path.join('architecture', f'{m.name}.png'))

table = pd.DataFrame(results).T
print("\n--- Індикатори якості на інтервалі перевірки (грн) ---")
print(table.round(4).to_string())
best = {k: table.loc[[n for n in table.index if n.startswith(k)], 'RMSE'].idxmin() for k in CONFIGS}
print(f"\nкраща структура MLP: {best['MLP']}, краща структура LSTM: {best['LSTM']}")

future_idx = pd.bdate_range(ts.index[-1] + pd.Timedelta(days=1), periods=HORIZON)
sc_full = dp.Scaler().fit(diff)
z_full = sc_full.transform(diff)
X_full, t_full = dp.windows(z_full, WINDOW)
future = {}
for kind, name in best.items():
    units = [int(u) for u in name.split('_')[1:]]
    m = nn.build(kind, WINDOW, units)
    nn.train(m, X_full, t_full)
    future[name] = y[-1] + np.cumsum(sc_full.inverse(nn.recursive(m, z_full, WINDOW, HORIZON)))
print(f"\n--- Прогноз за межами інтервалу спостереження на {HORIZON} робочих днів ---")
fc = pd.DataFrame(future, index=future_idx.date).round(3)
print(fc.iloc[[0, 4, 9, 19, 29]].to_string())

fig, ax = plt.subplots(2, 1, figsize=(12, 7))
ax[0].plot(ts.index, y, color='gray', label='Курс купівлі USD')
ax[0].plot(ts.index, trend, color='black', label='Тренд (ковзне середнє, 20)')
ax[0].set_title('Вхідні дані та тренд')
ax[0].legend()
ax[0].grid(True)
ax[1].hist(diff, bins=40, color='gray', edgecolor='black')
ax[1].set_title('Гістограма перших різниць курсу')
ax[1].grid(True)
plt.tight_layout()

plt.figure(figsize=(12, 4))
for n, h in histories.items():
    plt.plot(h['val_loss'], label=n)
plt.xlabel('епоха')
plt.ylabel('val loss (Huber)')
plt.title('Криві навчання на валідаційній вибірці')
plt.legend(fontsize=8)
plt.grid(True)
plt.tight_layout()

fig, ax = plt.subplots(2, 1, figsize=(12, 8))
idx = ts.index[n_train:]
for a, data, title in [(ax[0], one_step, 'Прогноз на 1 крок на інтервалі перевірки'),
                       (ax[1], multi, 'Рекурсивний прогноз на весь інтервал перевірки')]:
    a.plot(ts.index[n_train - 40:], y[n_train - 40:], color='lightgray', linewidth=3, label='Реальні дані')
    for k in best.values():
        a.plot(idx, data[k], label=k)
    a.axvline(ts.index[n_train - 1], color='black', linestyle='--')
    a.set_title(title)
    a.legend()
    a.grid(True)
plt.tight_layout()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
table['RMSE'].plot.barh(ax=ax[0], color='gray')
ax[0].set_title('RMSE прогнозу на 1 крок, грн')
table['RMSE (рекурс.)'].plot.barh(ax=ax[1], color='gray')
ax[1].set_title('RMSE рекурсивного прогнозу, грн')
for a in ax:
    a.grid(True, axis='x')
plt.tight_layout()

plt.figure(figsize=(12, 5))
plt.plot(ts.index, y, color='gray', label='Реальні дані')
for k, v in future.items():
    plt.plot(future_idx, v, linewidth=2, label=f'Прогноз {k}')
plt.axvline(ts.index[-1], color='black', linestyle='--')
plt.title(f'Прогноз курсу за межами інтервалу спостереження ({HORIZON} робочих днів)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
