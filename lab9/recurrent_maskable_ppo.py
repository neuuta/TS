import torch as th
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy


class MaskableLstmPolicy(RecurrentActorCriticPolicy):
    def __init__(self, *args, n_mask=None, **kwargs):
        self.n_mask = n_mask
        self._mask = None
        super().__init__(*args, **kwargs)

    def _store_mask(self, obs):
        self._mask = obs[..., -self.n_mask:] > 0.5

    def _get_action_dist_from_latent(self, latent_pi):
        dist = super()._get_action_dist_from_latent(latent_pi)
        if self._mask is not None:
            logits = dist.distribution.logits.masked_fill(~self._mask, -1e8)
            dist.distribution = th.distributions.Categorical(logits=logits)
        return dist

    def forward(self, obs, lstm_states, episode_starts, deterministic=False):
        self._store_mask(obs)
        return super().forward(obs, lstm_states, episode_starts, deterministic)

    def get_distribution(self, obs, lstm_states, episode_starts):
        self._store_mask(obs)
        return super().get_distribution(obs, lstm_states, episode_starts)

    def evaluate_actions(self, obs, actions, lstm_states, episode_starts):
        self._store_mask(obs)
        return super().evaluate_actions(obs, actions, lstm_states, episode_starts)


class RecurrentMaskablePPO(RecurrentPPO):
    def __init__(self, policy=MaskableLstmPolicy, env=None, n_mask=None, policy_kwargs=None, **kwargs):
        policy_kwargs = dict(policy_kwargs or {})
        if n_mask is not None:
            policy_kwargs['n_mask'] = n_mask
        super().__init__(policy, env, policy_kwargs=policy_kwargs, **kwargs)
