import os
import numpy as np
import torch
import gym
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import lop.envs
from lop.nets.policies import MLPPolicy

torch.set_num_threads(1)
ROOT = os.path.expanduser('~/loss-of-plasticity')
OUT = os.path.join(ROOT, 'results')
os.makedirs(OUT, exist_ok=True)
ARMS = {'std': 'Standard PPO', 'l2': 'PPO + L2', 'cbp': 'PPO + CBP (+L2)'}
COLORS = {'std': 'tab:red', 'l2': 'tab:blue', 'cbp': 'tab:green'}
SEEDS = [3, 4, 5]
FRICTIONS = np.geomspace(0.25, 1.5, 8)


def load_policy(arm, seed):
    path = os.path.join(ROOT, f'lop/rl/data/car_long/{arm}_s{seed}/{seed}.pth')
    pol = MLPPolicy(6, 2, act_type='ReLU', h_dim=[256, 256], device='cpu', init='lecun')
    ckpt = torch.load(path, map_location='cpu')
    pol.load_state_dict(ckpt['actor'])
    pol.eval()
    return pol


def rollout(env, pol, seed, record=False):
    """One episode with sampled actions (same as during training)."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    obs = env.reset()
    total, traj = 0.0, []
    for t in range(500):
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            a = pol.dist(x).sample()[0].numpy()
        obs, r, done, _ = env.step(a)
        total += r
        if record:
            e = env.unwrapped
            traj.append((e.x, e.y, e.psi))
        if done:
            break
    return total, traj


def evaluate(pol, mu, n_episodes=10):
    env = gym.make('CarFriction-v0', friction=mu)
    rets = [rollout(env, pol, 1000 + k)[0] for k in range(n_episodes)]
    return float(np.mean(rets))


def main():
    res = {}
    for arm in ARMS:
        for s in SEEDS:
            pol = load_policy(arm, s)
            res[(arm, s)] = np.array([evaluate(pol, mu) for mu in FRICTIONS])
            print('done', arm, s, flush=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for arm in ARMS:
        runs = np.array([res[(arm, s)] for s in SEEDS])
        for r in runs:
            ax.plot(FRICTIONS, r, color=COLORS[arm], alpha=0.3, lw=0.8)
        ax.plot(FRICTIONS, runs.mean(axis=0), color=COLORS[arm], lw=2, label=ARMS[arm])
    ax.set_xscale('log')
    ax.set_xlabel('road friction (fixed during the test)')
    ax.set_ylabel('mean return over 10 episodes (500 steps each)')
    ax.set_title('Final car policies (20M-step runs) tested at fixed friction')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'car_robustness.png'), dpi=150)
    print('\nfriction:', np.round(FRICTIONS, 2))
    for arm in ARMS:
        runs = np.array([res[(arm, s)] for s in SEEDS])
        print(f'{ARMS[arm]:18s} mean over seeds:', np.round(runs.mean(axis=0), 0))


if __name__ == '__main__':
    main()
