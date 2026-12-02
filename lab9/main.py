import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from fjsp_env import FJSPEnv, greedy_action, random_action
from recurrent_maskable_ppo import RecurrentMaskablePPO
import train

warnings.filterwarnings('ignore')
pd.set_option('display.width', 200)
N_TEST = 100
TEST_SEED = 10_000


def load_curve(name, tag):
    path = os.path.join(train.LOG_DIR, f'{name}_1')
    acc = EventAccumulator(path)
    acc.Reload()
    ev = acc.Scalars(tag)
    return pd.Series([e.value for e in ev], index=[e.step for e in ev])


def curve_stats(r):
    start, final = r.iloc[:3].mean(), r.iloc[-int(len(r) * 0.1):].mean()
    target = start + 0.9 * (final - start)
    reach = r[r >= target].index[0]
    tail = r.iloc[-int(len(r) * 0.3):]
    return {'reward старт': start, 'reward кінець': final, 'reward макс': r.max(),
            'кроків до 90 %': reach, 'СКВ (30 %)': tail.std(), 'просідання (30 %)': (tail.cummax() - tail).max()}


def run_episode(env, policy, model=None, rng=None, seed=0):
    obs, _ = env.reset(seed=seed)
    state, start, done = None, np.array([True]), False
    while not done:
        if policy == 'model':
            a, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
            start = np.array([False])
        elif policy == 'greedy':
            a = greedy_action(env)
        else:
            a = random_action(env, rng)
        obs, r, done, _, info = env.step(int(a))
    return info['makespan'], list(env.schedule)


def gantt(ax, schedule, title, n_machines):
    colors = plt.cm.tab10.colors
    for j, o, m, s, e in schedule:
        ax.barh(m, e - s, left=s, color=colors[j], edgecolor='black')
        ax.text((s + e) / 2, m, f'{j + 1}.{o + 1}', ha='center', va='center', fontsize=8)
    ax.set_yticks(range(n_machines), [f'M{m + 1}' for m in range(n_machines)])
    ax.set_xlabel('час')
    ax.set_title(title)
    ax.grid(True, axis='x')


for name in train.RUNS:
    if not os.path.exists(os.path.join(train.MODEL_DIR, name + '.zip')):
        train.train(name)

print("--- Параметри запусків RecurrentMaskablePPO ---")
print(f"total_timesteps = {train.TOTAL_TIMESTEPS}, batch_size = 128, n_steps = 256 x 4 середовища")
print(train.COMMON)
for n, c in train.RUNS.items():
    print(f"{n}: activation_fn = {c['activation_fn'].__name__}, learning_rate = {c['learning_rate']}")

curves = {n: load_curve(n, 'rollout/ep_rew_mean') for n in train.RUNS}
stats = pd.DataFrame({n: curve_stats(r) for n, r in curves.items()}).T
print("\n--- Збіжність та стабільність навчання (rollout/ep_rew_mean) ---")
print(stats.round(4).to_string())

env = FJSPEnv()
models = {n: RecurrentMaskablePPO.load(os.path.join(train.MODEL_DIR, n), env=None) for n in train.RUNS}
rng = np.random.default_rng(0)
seeds = range(TEST_SEED, TEST_SEED + N_TEST)
test = {'Випадкова допустима дія': [run_episode(env, 'random', rng=rng, seed=s)[0] for s in seeds],
        'Жадібна евристика (мін. час завершення)': [run_episode(env, 'greedy', seed=s)[0] for s in seeds]}
for n, m in models.items():
    test[n] = [run_episode(env, 'model', model=m, seed=s)[0] for s in seeds]
test = pd.DataFrame(test)
summary = pd.DataFrame({'makespan сер.': test.mean(), 'СКВ': test.std(), 'мін': test.min(), 'макс': test.max(),
                        'краще за жадібну, %': [(test[c] < test.iloc[:, 1]).mean() * 100 for c in test]})
print(f"\n--- Тестування на {N_TEST} нових задачах FJSP (6 робіт x 3 операції, 4 машини) ---")
print(summary.round(2).to_string())

best = summary.iloc[2:]['makespan сер.'].idxmin()
print(f"\nкраща модель: {best}")
ms_m, sch_m = run_episode(env, 'model', model=models[best], seed=TEST_SEED)
ms_g, sch_g = run_episode(env, 'greedy', seed=TEST_SEED)
print(f"задача {TEST_SEED}: makespan агента = {ms_m:.0f}, жадібної евристики = {ms_g:.0f}")
print("розклад агента (робота, операція, машина, початок, кінець):")
for j, o, m, s, e in sch_m:
    print(f"  J{j + 1}.{o + 1} -> M{m + 1}: {s:4.0f} - {e:4.0f}")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for (n, r), c in zip(curves.items(), ['tab:blue', 'tab:red']):
    ax[0].plot(r.index, r.values, color=c, alpha=0.25)
    ax[0].plot(r.index, r.rolling(15, min_periods=1).mean(), color=c, label=n)
for k, v in [('Жадібна евристика (мін. час завершення)', 'жадібна'), ('Випадкова допустима дія', 'випадкова')]:
    ax[0].axhline(-test[k].mean() / 10, linestyle='--', color='gray')
    ax[0].text(0, -test[k].mean() / 10 + 0.03, v, fontsize=8)
ax[0].set_xlabel('кроки навчання')
ax[0].set_title('rollout/ep_rew_mean')
ax[0].legend()
ax[0].grid(True)
for n, c in zip(train.RUNS, ['tab:blue', 'tab:red']):
    ax[1].plot(load_curve(n, 'train/entropy_loss'), color=c, label=n)
ax[1].set_xlabel('кроки навчання')
ax[1].set_title('train/entropy_loss')
ax[1].legend()
ax[1].grid(True)
plt.tight_layout()

plt.figure(figsize=(10, 4.5))
plt.boxplot([test[c] for c in test], tick_labels=['випадкова', 'жадібна'] + list(models))
plt.ylabel('makespan')
plt.title(f'Makespan на {N_TEST} тестових задачах')
plt.grid(True, axis='y')
plt.tight_layout()

fig, ax = plt.subplots(2, 1, figsize=(12, 6))
gantt(ax[0], sch_m, f'Розклад агента {best}, makespan = {ms_m:.0f}', env.M)
gantt(ax[1], sch_g, f'Розклад жадібної евристики, makespan = {ms_g:.0f}', env.M)
plt.tight_layout()

with pd.ExcelWriter('results.xlsx') as w:
    stats.to_excel(w, sheet_name='навчання')
    summary.to_excel(w, sheet_name='тест')
    test.to_excel(w, sheet_name='makespan')
print("\nрезультати збережено у файл results.xlsx, логи TensorBoard - у папці tensorboard_logs")
plt.show()
