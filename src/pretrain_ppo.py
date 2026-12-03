"""Pré-treino do PPO por imitação do DQN (behavior cloning).

Ideia: o PPO não conseguiu DESCOBRIR sozinho a política de recarga na V1, mas o DQN
descobriu. Aqui copiamos a política do DQN para as redes do PPO de forma supervisionada:
    - ator:    aprende a ação gulosa do DQN em cada estado (entropia cruzada)
    - crítico: aprende V(s) = max_a Q(s, a) do DQN (erro quadrático)
Os dois usam reward_scale 0,1 e gamma 0,99, então os valores do DQN servem direto para
o crítico do PPO.

Depois, o PPO continua treinando a partir daí no MESMO problema do DQN:
    python pretrain_ppo.py --dqn modelos/dqn_v1_best.pt
    python train_ppo.py --delivery-reward 50 --init ppo_imitacao.pt --ent-coef 0.01

A pergunta que o experimento responde: o PPO consegue MANTER (ou melhorar) uma boa
política que ele não conseguiu encontrar? Se sim, o problema dele era de exploração,
não de capacidade da rede.
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from warehouse_env import WarehouseEnv
from dqn_agent import QNetwork
from ppo_agent import make_actor, make_critic


def all_states(env):
    """Todos os vetores de observação possíveis: célula livre x carregando x bateria."""
    obs = []
    batteries = range(env.battery_max + 1) if env.use_battery else [env.battery_max]
    for r in range(env.h):
        for c in range(env.w):
            if (r, c) in env.walls:
                continue
            for carrying in (False, True):
                for b in batteries:
                    env.reset(options={"pos": (r, c), "carrying": carrying, "battery": b})
                    obs.append(env._obs())
    return torch.as_tensor(np.array(obs), dtype=torch.float32)


def greedy_eval(env, actor):
    obs, info = env.reset()
    total, done = 0.0, False
    while not done:
        with torch.no_grad():
            a = int(actor(torch.as_tensor(obs).unsqueeze(0)).argmax(1).item())
        obs, r, terminated, truncated, info = env.step(a)
        total += r
        done = terminated or truncated
    return total, info["deliveries"], terminated and info["deliveries"] < env.max_deliveries


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dqn", default="modelos/dqn_v1_best.pt", help="modelo DQN a imitar")
    p.add_argument("--out", default="ppo_imitacao.pt")
    p.add_argument("--delivery-reward", type=float, default=50.0)
    p.add_argument("--no-battery", action="store_true")
    p.add_argument("--epochs", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    env = WarehouseEnv(use_battery=not args.no_battery, delivery_reward=args.delivery_reward)
    obs_dim, n_actions = env.observation_space.shape[0], env.action_space.n

    dqn = QNetwork(obs_dim, n_actions)
    dqn.load_state_dict(torch.load(args.dqn, map_location="cpu"))
    dqn.eval()

    X = all_states(env)
    with torch.no_grad():
        q = dqn(X)
    target_action = q.argmax(1)          # o que o DQN faria em cada estado
    target_value = q.max(1).values       # V(s) segundo o DQN (já na escala 0,1)
    print(f"{len(X)} estados; ações do DQN: {torch.bincount(target_action, minlength=n_actions).tolist()}")

    actor, critic = make_actor(obs_dim, n_actions), make_critic(obs_dim)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)
    for epoch in range(1, args.epochs + 1):
        logits = actor(X)
        loss_pi = F.cross_entropy(logits, target_action)
        loss_v = F.mse_loss(critic(X).squeeze(-1), target_value)
        opt.zero_grad()
        (loss_pi + loss_v).backward()
        opt.step()
        if epoch % 500 == 0 or epoch == args.epochs:
            acc = (logits.argmax(1) == target_action).float().mean().item()
            print(f"época {epoch:5d} | perda ator={loss_pi.item():.4f} acerto={acc:.1%} | "
                  f"perda crítico={loss_v.item():.4f}")

    ret, deliv, died = greedy_eval(env, actor)
    ret_d, deliv_d, _ = greedy_eval(env, dqn)
    print(f"DQN original:        retorno={ret_d:.1f} entregas={deliv_d}")
    print(f"PPO após imitação:   retorno={ret:.1f} entregas={deliv} morreu={died}")
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, args.out)
    print(f"Salvo em {args.out} (use com: train_ppo.py --init {args.out})")


if __name__ == "__main__":
    main()