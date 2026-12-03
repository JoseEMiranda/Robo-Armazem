"""PPO em PyTorch: ator (política), crítico (valor) e a atualização com corte (clip)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def _mlp(in_dim, out_dim, out_gain, hidden=64):
    """Rede 2x64 com tanh e inicialização ortogonal (padrão em PPO)."""
    layers = [nn.Linear(in_dim, hidden), nn.Tanh(),
              nn.Linear(hidden, hidden), nn.Tanh(),
              nn.Linear(hidden, out_dim)]
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(layers[-1].weight, gain=out_gain)
    return nn.Sequential(*layers)


def make_actor(obs_dim, n_actions):
    # ganho pequeno na saída: a política começa quase uniforme (explora bastante)
    return _mlp(obs_dim, n_actions, out_gain=0.01)


def make_critic(obs_dim):
    return _mlp(obs_dim, 1, out_gain=1.0)


class PPOAgent:
    def __init__(self, obs_dim, n_actions, lr=3e-4, clip=0.2, ent_coef=0.01,
                 vf_coef=0.5, epochs=10, minibatch=64, max_grad_norm=0.5,
                 target_kl=None):
        self.actor = make_actor(obs_dim, n_actions)    # logits de cada ação
        self.critic = make_critic(obs_dim)              # V(s)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=lr, eps=1e-5)
        self.clip = clip
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.epochs = epochs
        self.minibatch = minibatch
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl

    def set_lr(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    # ------------------------------------------------------------------
    # Uso durante a coleta e a avaliação (sem gradiente)
    @torch.no_grad()
    def act(self, obs):
        """Sorteia a ação da política. Devolve (ação, log-prob, V(obs))."""
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        dist = Categorical(logits=self.actor(o))
        action = dist.sample()
        return int(action.item()), float(dist.log_prob(action).item()), float(self.critic(o).item())

    @torch.no_grad()
    def value(self, obs):
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return float(self.critic(o).item())

    @torch.no_grad()
    def act_greedy(self, obs):
        """Ação de maior probabilidade (usada na avaliação, como no DQN)."""
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return int(self.actor(o).argmax(dim=1).item())

    # ------------------------------------------------------------------
    def update(self, batch):
        """Várias épocas de minilotes sobre o rollout, com a perda cortada do PPO."""
        obs = torch.as_tensor(batch["obs"])
        act = torch.as_tensor(batch["act"])
        old_logp = torch.as_tensor(batch["logp"])
        ret = torch.as_tensor(batch["ret"])
        adv = torch.as_tensor(batch["adv"])
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)   # vantagem normalizada

        n = obs.shape[0]
        stats = {"policy_loss": [], "value_loss": [], "entropy": [],
                 "approx_kl": [], "clipfrac": []}
        stop = False
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.minibatch):
                idx = perm[start:start + self.minibatch]

                dist = Categorical(logits=self.actor(obs[idx]))
                new_logp = dist.log_prob(act[idx])
                entropy = dist.entropy().mean()

                # razão entre a probabilidade nova e a antiga da ação tomada
                log_ratio = new_logp - old_logp[idx]
                ratio = log_ratio.exp()
                surr1 = ratio * adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv[idx]
                policy_loss = -torch.min(surr1, surr2).mean()

                value = self.critic(obs[idx]).squeeze(-1)
                value_loss = F.mse_loss(value, ret[idx])

                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clipfrac = ((ratio - 1.0).abs() > self.clip).float().mean()
                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                stats["approx_kl"].append(approx_kl.item())
                stats["clipfrac"].append(clipfrac.item())

                if self.target_kl is not None and approx_kl.item() > 1.5 * self.target_kl:
                    stop = True
                    break
            if stop:
                break
        return {k: float(np.mean(v)) for k, v in stats.items()}