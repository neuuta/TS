import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def regional(regions):
    t = pd.DataFrame({
        'обсяг 2019': regions['обсяг_y1'], 'обсяг 2020': regions['обсяг'],
        'зміна, %': (regions['обсяг'] / regions['обсяг_y1'] - 1) * 100,
        'ринок, зміна %': (regions['TIV'] / regions['TIV_y1'] - 1) * 100,
        'MS 2020, %': regions['MS'], 'MS зміна, п.п.': regions['MS'] - regions['MS_y1'],
        'MS грудень, %': regions['MS_дек'],
    })
    t['внесок у зміну, од.'] = t['обсяг 2020'] - t['обсяг 2019']
    t['частка продажів, %'] = t['обсяг 2020'] / t['обсяг 2020'].sum() * 100
    print("\n--- Показники ефективності за регіонами ---")
    print(t.round(2).to_string())
    total = t['обсяг 2020'].sum() / t['обсяг 2019'].sum() * 100 - 100
    print(f"продажі групи: {t['обсяг 2019'].sum():.0f} -> {t['обсяг 2020'].sum():.0f} ({total:+.2f} %)")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(t))
    ax[0].bar(x - 0.2, t['обсяг 2019'], 0.4, label='2019')
    ax[0].bar(x + 0.2, t['обсяг 2020'], 0.4, label='2020')
    ax[0].set_xticks(x, t.index, rotation=15, fontsize=8)
    ax[0].set_title('Продажі за регіонами')
    ax[0].legend()
    ax[0].grid(True, axis='y')
    ax[1].bar(x - 0.2, t['ринок, зміна %'], 0.4, label='Ринок (TIV)')
    ax[1].bar(x + 0.2, t['зміна, %'], 0.4, label='Продажі Renault')
    ax[1].axhline(0, color='black')
    ax[1].set_xticks(x, t.index, rotation=15, fontsize=8)
    ax[1].set_title('Зміна 2020 / 2019, %')
    ax[1].legend()
    ax[1].grid(True, axis='y')
    plt.tight_layout()
    return t


def pareto(countries):
    v = countries['обсяг'].sort_values(ascending=False)
    cum = v.cumsum() / v.sum() * 100
    group = np.where(cum <= 80, 'A', np.where(cum <= 95, 'B', 'C'))
    print("\n--- ABC-аналіз (Парето) країн за продажами 2020 ---")
    for g in 'ABC':
        m = group == g
        print(f"група {g}: країн = {m.sum():3d} ({m.mean() * 100:5.1f} %), продажі = {v[m].sum() / v.sum() * 100:5.1f} %")
    print("група A: " + ', '.join(v.index[group == 'A']))

    fig, ax = plt.subplots(figsize=(12, 4.5))
    top = v.head(25)
    ax.bar(range(len(top)), top.values, color='steelblue')
    ax.set_xticks(range(len(top)), top.index, rotation=60, fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(range(len(top)), cum.head(25).values, color='tab:red', marker='o', markersize=3)
    ax2.axhline(80, color='tab:red', linestyle='--')
    ax2.set_ylim(0, 105)
    ax.set_title('Діаграма Парето: топ-25 країн за продажами Renault у 2020 р.')
    ax.grid(True, axis='y')
    plt.tight_layout()
    return pd.Series(group, index=v.index)


def portfolio(countries):
    d = countries[countries['обсяг'] >= 1000].copy()
    d['ріст ринку, %'] = (d['TIV'] / d['TIV_y1'] - 1) * 100
    d['MS зміна, п.п.'] = d['MS'] - d['MS_y1']
    g, s = d['ріст ринку, %'].median(), 0
    quad = np.select([(d['ріст ринку, %'] >= g) & (d['MS зміна, п.п.'] >= s),
                      (d['ріст ринку, %'] < g) & (d['MS зміна, п.п.'] >= s),
                      (d['ріст ринку, %'] >= g) & (d['MS зміна, п.п.'] < s)],
                     ['зростання', 'утримання', 'втрата позицій'], 'проблемні')
    d['квадрант'] = quad
    print(f"\n--- Матриця портфеля (країни з продажами >= 1000 од., межа росту ринку = медіана {g:.1f} %) ---")
    for q in ['зростання', 'утримання', 'втрата позицій', 'проблемні']:
        m = d['квадрант'] == q
        print(f"{q:<15} країн = {m.sum():2d}, продажі = {d.loc[m, 'обсяг'].sum():8.0f}: "
              + ', '.join(d[m].sort_values('обсяг', ascending=False).index[:6]))

    plt.figure(figsize=(10, 6))
    plt.scatter(d['ріст ринку, %'], d['MS зміна, п.п.'], s=d['обсяг'] / d['обсяг'].max() * 1500 + 15,
                alpha=0.5, color='steelblue', edgecolor='black')
    for name, r in d.sort_values('обсяг', ascending=False).head(12).iterrows():
        plt.annotate(name, (r['ріст ринку, %'], r['MS зміна, п.п.']), fontsize=8)
    plt.axvline(g, color='black', linestyle='--')
    plt.axhline(0, color='black', linestyle='--')
    x_lo, x_hi = d['ріст ринку, %'].quantile([0.02, 0.98])
    y_lo, y_hi = d['MS зміна, п.п.'].quantile([0.02, 0.98])
    plt.xlim(x_lo - 5, x_hi + 5)
    plt.ylim(y_lo - 1, y_hi + 1)
    plt.xlabel('зміна ринку 2020 / 2019, %')
    plt.ylabel('зміна частки ринку Renault, п.п.')
    plt.title('Матриця портфеля країн (розмір точки - продажі 2020)')
    plt.grid(True)
    plt.tight_layout()
    return d
