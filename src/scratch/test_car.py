import gym, numpy as np
import lop.envs


def drive(mu, v_target=10.0):
    env = gym.make('CarFriction-v0', friction=mu)
    obs = env.reset()
    total = 0.0
    for t in range(500):
        off, he, v = obs[0] * 3.0, obs[1] * np.pi, obs[2] * 20.0
        steer = 0.166 + 0.1 * off - 0.5 * he     # 0.166 is the steering that matches the circle
        thr = np.clip(0.5 * (v_target - v), -1, 1)
        obs, r, done, _ = env.step(np.array([steer, thr]))
        total += r
        if done:
            break
    print(f"mu={mu}: lasted {t + 1} steps, return {total:.1f}")


for mu in [1.0, 0.5, 0.3, 0.2]:
    drive(mu)
