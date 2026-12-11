import os
import numpy as np
import gym
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import lop.envs
from car_eval import load_policy, rollout, ARMS, SEEDS, OUT

MUS = [1.0, 0.3]
R, HALF_W = 30.0, 3.0


def episodes(pol, mu, seeds, record=False):
    env = gym.make('CarFriction-v0', friction=mu)
    return [rollout(env, pol, s, record=record) for s in seeds]


def pick_policy():
    best, best_score = None, -1e9
    for arm in ARMS:
        for s in SEEDS:
            pol = load_policy(arm, s)
            means = [np.mean([r for r, _ in episodes(pol, mu, range(2000, 2005))]) for mu in MUS]
            print(f'{arm} seed {s}: mean return at mu={MUS}: {np.round(means, 0)}', flush=True)
            if min(means) > best_score:
                best, best_score = (arm, s, pol), min(means)
    return best


def median_episode(pol, mu):
    eps = episodes(pol, mu, range(3000, 3005), record=True)
    eps.sort(key=lambda e: e[0])
    return eps[len(eps) // 2]


def main():
    arm, seed, pol = pick_policy()
    print('chosen:', arm, seed)
    data = [median_episode(pol, mu) for mu in MUS]
    rets = [d[0] for d in data]
    lens = [len(d[1]) for d in data]
    for mu, r, n in zip(MUS, rets, lens):
        print(f'mu={mu}: {n} steps, return {r:.0f}')
    T = max(lens)
    trajs = [d[1] + [d[1][-1]] * (T - len(d[1])) for d in data]
    step = 2
    n_frames = T // step + 25  # hold the last frame

    fig, axs = plt.subplots(1, 2, figsize=(9, 4.8), dpi=70)
    fig.suptitle(f'{ARMS[arm]} policy (seed {seed}): best of 9 final policies, illustrative only', fontsize=9)
    th = np.linspace(0, 2 * np.pi, 400)
    objs = []
    for ax in axs:
        ax.plot(R * np.cos(th), R * np.sin(th), 'k--', lw=0.5)
        for rad in (R - HALF_W, R + HALF_W):
            ax.plot(rad * np.cos(th), rad * np.sin(th), 'k-', lw=1.5)
        ax.set_xlim(-37, 37)
        ax.set_ylim(-37, 37)
        ax.set_aspect('equal')
        ax.axis('off')
        trail, = ax.plot([], [], '-', color='tab:orange', lw=1)
        head, = ax.plot([], [], '-', color='tab:red', lw=2)
        pt, = ax.plot([], [], 'o', color='tab:red', ms=7)
        objs.append((trail, head, pt))

    def update(i):
        idx = min(i * step, T - 1)
        for k, ax in enumerate(axs):
            j = min(idx, lens[k] - 1)
            x, y, psi = trajs[k][j]
            trail, head, pt = objs[k]
            trail.set_data([p[0] for p in trajs[k][:j + 1]], [p[1] for p in trajs[k][:j + 1]])
            head.set_data([x, x + 3 * np.cos(psi)], [y, y + 3 * np.sin(psi)])
            pt.set_data([x], [y])
            msg = ''
            if j >= lens[k] - 1:
                msg = '  (left the road)' if lens[k] < 500 else '  (finished 500 steps)'
            ax.set_title(f'friction = {MUS[k]}{msg}', fontsize=10)
        return []

    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    path = os.path.join(OUT, 'car_demo2.gif')
    anim.save(path, writer=PillowWriter(fps=25))
    print('saved', path)


if __name__ == '__main__':
    main()
