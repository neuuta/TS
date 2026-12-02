import numpy as np
import gymnasium as gym
from gymnasium import spaces
from input_generator import InputGenerator, T_MAX

SCALE = 10.0


class FJSPEnv(gym.Env):
    def __init__(self, generator=None, fixed=None):
        super().__init__()
        self.gen = generator or InputGenerator()
        self.fixed = fixed
        self.J, self.O, self.M = self.gen.n_jobs, self.gen.n_ops, self.gen.n_machines
        self.n_actions = self.J * self.M
        n_obs = self.J * (2 + self.M) + self.M + self.n_actions
        self.observation_space = spaces.Box(0.0, 1.0, shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.n_actions)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.gen.seed(seed)
        self.times = self.fixed.copy() if self.fixed is not None else self.gen.generate()
        self.next_op = np.zeros(self.J, dtype=int)
        self.job_ready = np.zeros(self.J)
        self.mach_free = np.zeros(self.M)
        self.makespan = 0.0
        self.schedule = []
        return self._obs(), {}

    def action_masks(self):
        mask = np.zeros((self.J, self.M), dtype=bool)
        for j in range(self.J):
            if self.next_op[j] < self.O:
                mask[j] = self.times[j, self.next_op[j]] > 0
        return mask.flatten()

    def _obs(self):
        horizon = self.J * self.O * T_MAX / self.M
        jobs = []
        for j in range(self.J):
            done = self.next_op[j] / self.O
            ready = min(self.job_ready[j] / horizon, 1.0)
            t = self.times[j, self.next_op[j]] / T_MAX if self.next_op[j] < self.O else np.zeros(self.M)
            jobs.append(np.concatenate([[done, ready], t]))
        mach = np.minimum(self.mach_free / horizon, 1.0)
        return np.concatenate([np.concatenate(jobs), mach, self.action_masks()]).astype(np.float32)

    def step(self, action):
        if not self.action_masks()[action]:
            raise ValueError(f'недопустима дія {action}')
        j, m = divmod(int(action), self.M)
        o = self.next_op[j]
        p = self.times[j, o, m]
        start = max(self.job_ready[j], self.mach_free[m])
        end = start + p
        self.schedule.append((j, o, m, start, end))
        self.job_ready[j] = end
        self.mach_free[m] = end
        self.next_op[j] += 1
        new_makespan = max(self.makespan, end)
        reward = -(new_makespan - self.makespan) / SCALE
        self.makespan = new_makespan
        terminated = bool(np.all(self.next_op >= self.O))
        return self._obs(), reward, terminated, False, {'makespan': self.makespan}


def greedy_action(env):
    best, best_end = None, np.inf
    for a in np.flatnonzero(env.action_masks()):
        j, m = divmod(a, env.M)
        end = max(env.job_ready[j], env.mach_free[m]) + env.times[j, env.next_op[j], m]
        if end < best_end:
            best, best_end = a, end
    return best


def random_action(env, rng):
    return rng.choice(np.flatnonzero(env.action_masks()))
