import os
import sys
import time
import torch
from stable_baselines3.common.env_util import make_vec_env
from fjsp_env import FJSPEnv
from recurrent_maskable_ppo import RecurrentMaskablePPO

TOTAL_TIMESTEPS = 300_000
COMMON = dict(net_arch=[256, 1024], lstm_hidden_size=64, n_lstm_layers=1,
              shared_lstm=False, enable_critic_lstm=True)
RUNS = {
    'run1_CELU_lr1e-3': dict(activation_fn=torch.nn.CELU, learning_rate=1e-3),
    'run2_ReLU_lr1e-4': dict(activation_fn=torch.nn.ReLU, learning_rate=1e-4),
}
LOG_DIR = 'tensorboard_logs'
MODEL_DIR = 'models'


def train(name, seed=1):
    cfg = RUNS[name]
    env = make_vec_env(FJSPEnv, n_envs=4, seed=seed)
    n_mask = env.get_attr('n_actions')[0]
    model = RecurrentMaskablePPO(
        env=env, n_mask=n_mask, learning_rate=cfg['learning_rate'], n_steps=256, batch_size=128,
        n_epochs=10, gamma=0.99, ent_coef=0.01, seed=seed, verbose=0, tensorboard_log=LOG_DIR,
        policy_kwargs=dict(COMMON, activation_fn=cfg['activation_fn']))
    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, tb_log_name=name)
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(os.path.join(MODEL_DIR, name))
    print(f"{name}: навчання завершено за {(time.time() - t0) / 60:.1f} хв")
    return model


if __name__ == '__main__':
    for n in (sys.argv[1:] or RUNS):
        train(n)
