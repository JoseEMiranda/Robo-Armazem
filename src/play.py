"""Carrega um modelo treinado e mostra o robô jogando no grid.

Exemplos:
    python play.py                                   # DQN (dqn_robo.pt), com bateria
    python play.py --no-battery                      # DQN treinado sem bateria (V0)
    python play.py --model modelos/dqn_v1_best.pt    # outro arquivo de modelo
    python play.py --algo ppo                        # PPO (ppo_robo_best.pt)

No mapa: R = robô, r = robô carregando o item (maiúsculo/minúsculo).
O robô usa só a política aprendida (sem ações aleatórias).
"""
import argparse
import os
import time

import torch

from warehouse_env import WarehouseEnv
from dqn_agent import QNetwork
from ppo_agent import make_actor

ACTION_NAMES = ["cima", "baixo", "esquerda", "direita", "interagir", "recarregar"]
DEFAULT_MODEL = {"dqn": "dqn_robo.pt", "ppo": "ppo_robo_best.pt"}


def load_policy(algo, path, obs_dim, n_actions):
    """Devolve uma função obs(tensor) -> logits/valores Q; a ação é o argmax."""
    if algo == "ppo":
        net = make_actor(obs_dim, n_actions)
        net.load_state_dict(torch.load(path, map_location="cpu")["actor"])
    else:
        net = QNetwork(obs_dim, n_actions)
        net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    return net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    p.add_argument("--model", default=None, help="arquivo .pt (padrão depende do --algo)")
    p.add_argument("--no-battery", action="store_true",
                   help="use o mesmo valor do treino (V0 = sem bateria)")
    p.add_argument("--delay", type=float, default=0.15, help="segundos entre quadros")
    args = p.parse_args()
    model_path = args.model or DEFAULT_MODEL[args.algo]

    env = WarehouseEnv(use_battery=not args.no_battery, render_mode="ansi")
    net = load_policy(args.algo, model_path, env.observation_space.shape[0], env.action_space.n)

    obs, info = env.reset()
    total, step, done, last = 0.0, 0, False, "-"
    while not done:
        os.system("cls" if os.name == "nt" else "clear")
        print(env.render())
        print(f"\npasso {step:3d} | última ação: {last} | retorno: {total:7.1f} | "
              f"entregas: {info['deliveries']} | bateria: {info['battery']}")
        time.sleep(args.delay)

        with torch.no_grad():
            out = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        action = int(out.argmax(dim=1).item())
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        last = ACTION_NAMES[action]
        step += 1
        done = terminated or truncated

    os.system("cls" if os.name == "nt" else "clear")
    print(env.render())
    motivo = "bateria zerada" if terminated and info["deliveries"] < env.max_deliveries \
        else "meta de entregas" if terminated else "limite de passos"
    print(f"\nFim ({motivo}) em {step} passos | retorno: {total:.1f} | "
          f"entregas: {info['deliveries']}")


if __name__ == "__main__":
    main()