"""Parte do PPO que NÃO usa PyTorch: coleta de passos (rollout) e cálculo do GAE.

Ideia: o PPO joga N passos com a política atual, calcula o quanto cada ação foi
melhor ou pior do que o crítico esperava (a "vantagem"), usa esses dados para
atualizar a rede e depois os descarta.

O agente precisa oferecer apenas dois métodos:
    agent.act(obs)   -> (ação, log-probabilidade da ação, valor V(obs))
    agent.value(obs) -> V(obs)
"""
import numpy as np


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    """Vantagens (GAE) e retornos de um rollout.

    rewards[t]: recompensa do passo t (já escalada)
    values[t]:  V(obs[t]) estimado pelo crítico
    dones[t]:   1.0 se o episódio terminou DEPOIS do passo t (terminated OU truncated)
    last_value: V(obs depois do último passo), para continuar o rollout seguinte

    delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
    A_t     = delta_t + gamma * lam * (1 - done_t) * A_{t+1}
    retorno_t = A_t + V(s_t)   (alvo do crítico)
    """
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last_adv = 0.0
    for t in reversed(range(T)):
        nonterminal = 1.0 - dones[t]
        next_value = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        last_adv = delta + gamma * lam * nonterminal * last_adv
        adv[t] = last_adv
    returns = adv + values
    return adv, returns


class RolloutCollector:
    """Joga o ambiente com o agente e devolve rollouts prontos para o update."""

    def __init__(self, env, agent, gamma, lam, reward_scale, make_options=None, seed=0):
        self.env = env
        self.agent = agent
        self.gamma = gamma
        self.lam = lam
        self.reward_scale = reward_scale
        self.make_options = make_options  # função sem argumentos -> dict de reset ou None
        self.obs, _ = env.reset(seed=seed, options=self._options())
        self.ep_return = 0.0
        self.episode_returns = []         # retornos (sem escala) dos episódios concluídos
        self.total_steps = 0

    def _options(self):
        return self.make_options() if self.make_options else None

    def collect(self, n_steps):
        obs_dim = self.obs.shape[0]
        obs_buf = np.zeros((n_steps, obs_dim), dtype=np.float32)
        act_buf = np.zeros(n_steps, dtype=np.int64)
        logp_buf = np.zeros(n_steps, dtype=np.float32)
        rew_buf = np.zeros(n_steps, dtype=np.float32)
        val_buf = np.zeros(n_steps, dtype=np.float32)
        done_buf = np.zeros(n_steps, dtype=np.float32)
        n_truncated = 0

        for t in range(n_steps):
            action, logp, value = self.agent.act(self.obs)
            next_obs, reward, terminated, truncated, _ = self.env.step(action)

            r = reward * self.reward_scale
            if truncated and not terminated:
                # Corte por tempo: o futuro ainda existiria, então em vez de zerar o
                # valor futuro usamos a estimativa do crítico para o último estado.
                r += self.gamma * self.agent.value(next_obs)
                n_truncated += 1

            obs_buf[t], act_buf[t], logp_buf[t] = self.obs, action, logp
            rew_buf[t], val_buf[t] = r, value
            done = terminated or truncated      # fronteira de episódio para o GAE
            done_buf[t] = float(done)

            self.ep_return += reward
            self.total_steps += 1
            if done:
                self.episode_returns.append(self.ep_return)
                self.ep_return = 0.0
                self.obs, _ = self.env.reset(options=self._options())
            else:
                self.obs = next_obs

        last_value = self.agent.value(self.obs)
        adv, ret = compute_gae(rew_buf, val_buf, done_buf, last_value, self.gamma, self.lam)
        return {"obs": obs_buf, "act": act_buf, "logp": logp_buf,
                "adv": adv, "ret": ret, "rew": rew_buf, "done": done_buf,
                "n_truncated": n_truncated}