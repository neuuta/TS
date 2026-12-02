import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scraper
import properties as pr
import similarity as sm

warnings.filterwarnings('ignore')
pd.set_option('display.width', 200)

ts = scraper.load()
st = pr.statistics(ts)
C, fit, rolling, yearly = pr.trend(ts)
stl, monthly, fs = pr.seasonality(ts, C)
r = sm.autocorrelation(ts)
profiles, corr, rmse = sm.years(ts)
h, sizes, rs = sm.self_similarity(stl.resid)

fig, ax = plt.subplots(2, 1, figsize=(13, 7))
ax[0].plot(ts.index, ts.values, color='lightgray', label='Середньодобова температура')
ax[0].plot(ts.index, fit, color='tab:blue', lw=1, label='МНК: тренд + гармоніки')
ax[0].plot(rolling.index, rolling.values, color='tab:red', lw=2, label='Ковзне середнє (365 днів)')
ax[0].set_title('Температура повітря, Київ')
ax[0].set_ylabel('°C')
ax[0].legend(loc='lower left', fontsize=8)
ax[0].grid(True)
ax[1].hist(ts.values, bins=50, color='steelblue', edgecolor='black')
ax[1].axvline(st['середнє, °C'], color='tab:red', label='середнє')
ax[1].axvline(st['медіана, °C'], color='black', linestyle='--', label='медіана')
ax[1].set_title('Гістограма розподілу')
ax[1].legend()
ax[1].grid(True)
plt.tight_layout()

fig, ax = plt.subplots(4, 1, figsize=(13, 8), sharex=True)
for a, (s, name) in zip(ax, [(ts, 'Вихідний ряд'), (stl.trend, 'Тренд'), (stl.seasonal, 'Сезонна складова'),
                             (stl.resid, 'Залишок')]):
    a.plot(s.index, s.values, lw=0.8)
    a.set_title(name, fontsize=10)
    a.grid(True)
plt.suptitle(f'STL-декомпозиція (період 365 днів), Fs = {fs:.2f}')
plt.tight_layout()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].boxplot([ts[ts.index.month == m].values for m in range(1, 13)], tick_labels=pr.MONTHS)
ax[0].set_title('Розподіл температури за місяцями')
ax[0].set_ylabel('°C')
ax[0].grid(True)
ax[1].bar(yearly.index, yearly.values, color='tab:orange')
ax[1].plot(yearly.index, C[0] + C[1] * (yearly.index - ts.index[0].year + 0.5), color='black',
           label=f'лінійний тренд {C[1] * 10:+.2f} °C / 10 років')
ax[1].set_ylim(yearly.min() - 1, yearly.max() + 0.5)
ax[1].set_title('Середньорічна температура')
ax[1].legend()
ax[1].grid(True, axis='y')
plt.tight_layout()

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ax[0].plot(r, lw=1)
ax[0].axhline(0, color='black')
ax[0].set_title('Автокореляційна функція')
ax[0].set_xlabel('лаг, днів')
ax[0].grid(True)
for y in profiles:
    ax[1].plot(profiles.index + 1, profiles[y], lw=1, label=str(y))
ax[1].set_title('Річні профілі (згладжування 15 днів)')
ax[1].set_xlabel('день року')
ax[1].legend(fontsize=6, ncol=2)
ax[1].grid(True)
im = ax[2].imshow(rmse.values, cmap='viridis')
ax[2].set_xticks(range(len(rmse)), rmse.columns, rotation=90, fontsize=8)
ax[2].set_yticks(range(len(rmse)), rmse.columns, fontsize=8)
ax[2].set_title('СКВ різниці річних профілів, °C')
plt.colorbar(im, ax=ax[2])
plt.tight_layout()

plt.figure(figsize=(6, 4.5))
plt.loglog(sizes, rs, 'o', label='R/S')
plt.loglog(sizes, rs[0] * (sizes / sizes[0]) ** h, label=f'H = {h:.3f}')
plt.loglog(sizes, rs[0] * (sizes / sizes[0]) ** 0.5, '--', color='gray', label='H = 0.5')
plt.xlabel('довжина відрізка n')
plt.ylabel('R/S')
plt.title('R/S-аналіз залишку')
plt.legend()
plt.grid(True, which='both')
plt.tight_layout()

with pd.ExcelWriter('results.xlsx') as w:
    pd.DataFrame({'температура': ts, 'МНК-модель': fit, 'тренд STL': stl.trend, 'сезонна': stl.seasonal,
                  'залишок': stl.resid}).to_excel(w, sheet_name='ряд')
    monthly.to_excel(w, sheet_name='місяці')
    rmse.round(3).to_excel(w, sheet_name='подібність років')
print("\nрезультати збережено у файл results.xlsx")
plt.show()
