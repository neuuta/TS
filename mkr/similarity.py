import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf


def autocorrelation(ts):
    print("\n--- Подібність: автокореляція ---")
    r = acf(ts.values, nlags=730, fft=True)
    for lag in [1, 7, 30, 91, 182, 365, 730]:
        print(f"лаг {lag:4d} днів: r = {r[lag]:7.3f}")
    return r


def years(ts):
    print("\n--- Подібність річних профілів ---")
    x = ts[~((ts.index.month == 2) & (ts.index.day == 29))]
    prof = pd.DataFrame({y: g.values for y, g in x.groupby(x.index.year)})
    smooth = prof.rolling(15, center=True, min_periods=1).mean()
    corr = smooth.corr()
    rmse = pd.DataFrame({a: [np.sqrt(np.mean((smooth[a] - smooth[b]) ** 2)) for b in smooth] for a in smooth},
                        index=smooth.columns)
    c = corr.where(~np.eye(len(corr), dtype=bool))
    pair_max, pair_min = c.stack().idxmax(), c.stack().idxmin()
    r2 = rmse.where(~np.eye(len(rmse), dtype=bool))
    print(f"кореляція згладжених річних профілів: середня = {c.stack().mean():.4f}, "
          f"мін = {c.stack().min():.4f} {pair_min}, макс = {c.stack().max():.4f} {pair_max}")
    print(f"СКВ різниці профілів: середнє = {r2.stack().mean():.2f} °C, найближчі роки {r2.stack().idxmin()} "
          f"({r2.stack().min():.2f} °C), найвіддаленіші {r2.stack().idxmax()} ({r2.stack().max():.2f} °C)")
    typical = r2.mean().idxmin()
    print(f"найтиповіший рік (мін. середня відстань до інших) = {typical}, найнетиповіший = {r2.mean().idxmax()}")
    return smooth, corr, rmse


def hurst(x):
    x = np.asarray(x)
    sizes = np.unique(np.logspace(np.log10(16), np.log10(len(x) // 4), 15).astype(int))
    rs = []
    for n in sizes:
        vals = []
        for k in range(len(x) // n):
            s = x[k * n:(k + 1) * n]
            z = np.cumsum(s - s.mean())
            if s.std() > 0:
                vals.append((z.max() - z.min()) / s.std())
        rs.append(np.mean(vals))
    F = np.column_stack([np.ones(len(sizes)), np.log(sizes)])
    C = np.linalg.solve(F.T @ F, F.T @ np.log(rs))
    return C[1], sizes, np.array(rs)


def self_similarity(resid):
    print("\n--- Подібність: самоподібність аномалій (показник Херста, R/S-аналіз) ---")
    h, sizes, rs = hurst(resid.values)
    kind = 'персистентний (довга пам\'ять)' if h > 0.55 else ('антиперсистентний' if h < 0.45 else 'випадкове блукання')
    print(f"H = {h:.3f} -> {kind}")
    return h, sizes, rs
