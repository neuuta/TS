import numpy as np

N_JOBS = 6
N_OPS = 3
N_MACHINES = 4
T_MIN, T_MAX = 2, 10


class InputGenerator:
    def __init__(self, n_jobs=N_JOBS, n_ops=N_OPS, n_machines=N_MACHINES, seed=None):
        self.n_jobs, self.n_ops, self.n_machines = n_jobs, n_ops, n_machines
        self.rng = np.random.default_rng(seed)

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def generate(self):
        times = np.zeros((self.n_jobs, self.n_ops, self.n_machines))
        for j in range(self.n_jobs):
            for o in range(self.n_ops):
                k = self.rng.integers(1, self.n_machines + 1)
                machines = self.rng.choice(self.n_machines, size=k, replace=False)
                base = self.rng.integers(T_MIN, T_MAX + 1)
                for m in machines:
                    times[j, o, m] = max(T_MIN, base + self.rng.integers(-2, 3))
        return times
