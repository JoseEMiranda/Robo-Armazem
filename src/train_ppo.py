"""Treina o PPO no ambiente do robô de armazém.

Exemplos:
    python train_ppo.py --no-battery --total-steps 200000            # V0: valida o PPO
    python train_ppo.py --delivery-reward 50 --total-steps 1000000   # V1 (com bateria)

Reaproveita random_start e evaluate do train.py (mesma avaliação do DQN: política
gulosa, partindo da estação). Gera: ppo_robo.pt (último), ppo_robo_best.pt (melhor),
curva_ppo.png e dados_ppo.npy (colunas: passos, retorno, entregas).
Ctrl+C interrompe o treino e ainda salva o que existe.
"""
import argparse
import random
from collections import deque

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from warehouse_env import WarehouseEnv, MOVES
from ppo_agent import PPOAgent
from ppo_buffer import RolloutCollector
from Train import evaluate


def dist_map(env, src):
    """Distância (em passos) de `src` até cada célula livre (busca em largura)."""
    dist = {src: 0}
    queue = deque([src])
    while queue:
        r, c = queue.popleft()
        for dr, dc in MOVES.values():
            n = (r + dr, c + dc)
            if env._is_free(*n) and n not in dist:
                dist[n] = dist[(r, c)] + 1
                queue.append(n)
    return dist


def solvable_start(env, rng, d_pick, d_deliv):
    """Início aleatório em que entregar é POSSÍVEL com a bateria sorteada.

    Se a bateria não bastasse nem para chegar à entrega, o episódio só ensinaria
    que morrer é normal (e morrer rende mais que ficar parado, que dá -200).
    """
    pos = rng.choice(list(d_deliv))
    carrying = rng.random() < 0.5
    battery = env.battery_max
    if env.use_battery:
        if carrying:
            need = env.carry_cost * d_deliv[pos] + 2
        else:
            need = d_pick[pos] + env.carry_cost * d_deliv[env.pickup] + 2
        battery = rng.randint(min(need, env.battery_max), env.battery_max)
    return {"pos": pos, "carrying": carrying, "battery": battery}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--no-battery", action="store_true", help="V0: sem bateria")
    p.add_argument("--delivery-reward", type=float, default=20.0,
                   help="recompensa por entrega (a V1 final usou 50)")
    p.add_argument("--death-reward", type=float, default=-50.0,
                   help="penalidade quando a bateria zera (padrão do projeto: -50)")
    p.add_argument("--charge-bonus", type=float, default=0.0,
                   help="bônus ao recarregar com bateria <= 20 (padrão: 0)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--explore-prob", type=float, default=0.7,
                   help="fração dos episódios de treino com início aleatório")
    p.add_argument("--n-steps", type=int, default=2048, help="passos por rollout")
    p.add_argument("--epochs", type=int, default=10, help="épocas por rollout")
    p.add_argument("--minibatch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95, help="λ do GAE")
    p.add_argument("--clip", type=float, default=0.2, help="corte da razão")
    p.add_argument("--ent-coef", type=float, default=0.05, help="bônus de entropia")
    p.add_argument("--key-start-prob", type=float, default=0.4,
                   help="fração dos episódios de treino que começam na coleta (sem item) "
                        "ou na entrega (com item), onde INTERACT rende algo")
    p.add_argument("--recharge-start-prob", type=float, default=0.1,
                   help="fração dos episódios de treino que começam na estação, sem item, "
                        "com bateria baixa (só com bateria)")
    p.add_argument("--post-delivery-prob", type=float, default=0.0,
                   help="fração dos episódios de treino que começam na entrega, sem item, com "
                        "bateria 12-25: dá para chegar à estação, mas não para outra entrega sem recarregar")
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--target-kl", type=float, default=None,
                   help="se definido, interrompe as épocas quando o KL passa de 1,5x isso")
    p.add_argument("--anneal-lr", action="store_true", help="reduz a taxa de aprendizado até 0")
    p.add_argument("--init", default=None,
                   help="arquivo .pt de um PPO já treinado (ex.: o da V0) para começar dele")
    p.add_argument("--eval-every", type=int, default=2, help="avaliar a cada N rollouts")
    args = p.parse_args()
    if args.key_start_prob + args.recharge_start_prob + args.post_delivery_prob > 1.0:
        p.error("--key-start-prob + --recharge-start-prob + --post-delivery-prob deve ser <= 1")

    rng = random.Random(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env_kw = dict(use_battery=not args.no_battery, delivery_reward=args.delivery_reward,
                  death_reward=args.death_reward, charge_bonus=args.charge_bonus)
    env = WarehouseEnv(**env_kw)
    eval_env = WarehouseEnv(**env_kw)
    obs_dim = env.observation_space.shape[0]
    agent = PPOAgent(obs_dim, env.action_space.n, lr=args.lr, clip=args.clip,
                     ent_coef=args.ent_coef, epochs=args.epochs,
                     minibatch=args.minibatch, target_kl=args.target_kl)
    if args.init:
        ckpt = torch.load(args.init, map_location="cpu")
        agent.actor.load_state_dict(ckpt["actor"])
        agent.critic.load_state_dict(ckpt["critic"])
        print(f"Pesos iniciais carregados de {args.init}")

    d_deliv = dist_map(env, env.delivery)
    d_pick = dist_map(env, env.pickup)

    def make_options():
        r = rng.random()
        # Inícios-chave: ensinam cedo que INTERACT é bom onde ele é válido
        if r < args.key_start_prob:
            if rng.random() < 0.5:
                return {"pos": env.pickup, "carrying": False}
            return {"pos": env.delivery, "carrying": True}
        # Início de recarga: CHARGE vira útil logo (só faz sentido com bateria)
        if env.use_battery and r < args.key_start_prob + args.recharge_start_prob:
            return {"pos": env.station, "carrying": False, "battery": rng.randint(3, 20)}
        # Início pós-entrega: a decisão certa é ir recarregar antes de buscar outro item
        if env.use_battery and r < (args.key_start_prob + args.recharge_start_prob
                                    + args.post_delivery_prob):
            return {"pos": env.delivery, "carrying": False, "battery": rng.randint(12, 25)}
        if rng.random() < args.explore_prob:
            return solvable_start(env, rng, d_pick, d_deliv)
        return None

    collector = RolloutCollector(env, agent, args.gamma, args.lam, args.reward_scale,
                                 make_options=make_options, seed=args.seed)

    # Baseline: agente aleatório (partindo da estação)
    rand = evaluate(eval_env, lambda o: eval_env.action_space.sample(), episodes=50)
    print(f"[aleatório] retorno={rand[0]:.1f} entregas={rand[1]:.2f} mortes={rand[2]:.0%}")

    n_updates = args.total_steps // args.n_steps
    eval_points, train_points = [], []   # (passos, retorno, entregas) / (passos, média treino)
    best = (-1.0, -1e9)
    try:
        for upd in range(1, n_updates + 1):
            if args.anneal_lr:
                agent.set_lr(args.lr * (1.0 - (upd - 1) / n_updates))
            batch = collector.collect(args.n_steps)
            stats = agent.update(batch)

            if upd % args.eval_every == 0:
                ret, deliv, dead = evaluate(eval_env, lambda o: agent.act_greedy(o), episodes=3)
                steps = collector.total_steps
                recent = float(np.mean(collector.episode_returns[-20:])) \
                    if collector.episode_returns else float("nan")
                eval_points.append((steps, ret, deliv))
                train_points.append((steps, recent))
                marker = ""
                if deliv > 0 and (deliv, ret) > best:
                    best = (deliv, ret)
                    torch.save({"actor": agent.actor.state_dict(),
                                "critic": agent.critic.state_dict()}, "ppo_robo_best.pt")
                    marker = "  <- melhor até agora (salvo)"
                print(f"passos {steps:8d} | treino(média 20 ep)={recent:7.1f} | "
                      f"entropia={stats['entropy']:.2f} kl={stats['approx_kl']:.4f} "
                      f"clip={stats['clipfrac']:.2f} | avaliação: retorno={ret:7.1f} "
                      f"entregas={deliv:.2f} mortes={dead:.0%}{marker}")
    except KeyboardInterrupt:
        print("\nTreino interrompido (Ctrl+C); salvando o que existe...")

    # Salva modelo final, dados e gráfico
    torch.save({"actor": agent.actor.state_dict(),
                "critic": agent.critic.state_dict()}, "ppo_robo.pt")
    if eval_points:
        np.save("dados_ppo.npy", np.array(eval_points))
        steps_, rets_, delivs_ = zip(*eval_points)
        tsteps_, trets_ = zip(*train_points)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(tsteps_, trets_, alpha=0.5, label="treino (média dos últimos 20 episódios)")
        ax1.plot(steps_, rets_, marker="o", markersize=3, label="avaliação (início na estação)")
        ax1.axhline(rand[0], color="gray", linestyle="--", label="agente aleatório")
        ax1.set_xlabel("passos de ambiente"); ax1.set_ylabel("retorno"); ax1.legend()
        ax2.plot(steps_, delivs_, marker="o", markersize=3, color="tab:green")
        ax2.set_xlabel("passos de ambiente"); ax2.set_ylabel("entregas por episódio (avaliação)")
        plt.tight_layout()
        plt.savefig("curva_ppo.png", dpi=150)
    if best[0] < 0:
        print("Atenção: nenhuma avaliação teve entregas, então ppo_robo_best.pt não foi salvo.")
    print("Salvos: ppo_robo.pt (último), curva_ppo.png" +
          (", ppo_robo_best.pt (melhor)" if best[0] >= 0 else ""))


if __name__ == "__main__":
    main()