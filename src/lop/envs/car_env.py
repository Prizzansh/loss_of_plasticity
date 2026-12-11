import math
import numpy as np
import gym
from gym import spaces


class CarFrictionEnv(gym.Env):
    """Simple car on a circular road. Friction mu limits braking and turning."""

    def __init__(self, friction=1.0, xml_file=None):
        super().__init__()
        self.mu = float(friction)
        self.R, self.half_w = 30.0, 3.0           # road radius, half-width (m)
        self.L, self.dt, self.g = 2.5, 0.1, 9.8   # wheelbase, time step, gravity
        self.max_steer = 0.5                      # rad
        self.max_acc, self.max_brake = 4.0, 8.0   # m/s^2, before the grip limit
        self.max_v = 20.0
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)

    def set_friction(self, mu):
        self.mu = float(mu)

    def _geometry(self):
        r = math.hypot(self.x, self.y)
        theta = math.atan2(self.y, self.x)
        offset = r - self.R                       # > 0 means outside the centre line
        tangent = theta + math.pi / 2             # direction of travel (counter-clockwise)
        heading_err = (self.psi - tangent + math.pi) % (2 * math.pi) - math.pi
        return theta, offset, heading_err

    def _obs(self):
        _, off, he = self._geometry()
        return np.array([off / self.half_w, he / math.pi, self.v / self.max_v,
                         self.yaw_rate, self.last[0], self.last[1]], dtype=np.float32)

    def reset(self, **kwargs):
        self.x = self.R + np.random.uniform(-0.5, 0.5)
        self.y = 0.0
        self.psi = math.pi / 2 + np.random.uniform(-0.05, 0.05)
        self.v = 5.0
        self.yaw_rate = 0.0
        self.last = np.zeros(2, dtype=np.float32)
        self.prev_theta = math.atan2(self.y, self.x)
        return self._obs()

    def step(self, action):
        steer = float(np.clip(action[0], -1.0, 1.0))
        thr = float(np.clip(action[1], -1.0, 1.0))
        grip = self.mu * self.g                   # max acceleration the tyres can give
        acc = thr * (self.max_acc if thr > 0 else self.max_brake)
        acc = float(np.clip(acc, -grip, grip))
        yaw_cmd = self.v * math.tan(steer * self.max_steer) / self.L
        yaw_lim = grip / max(self.v, 1.0)         # sideways accel = v * yaw_rate <= grip
        self.yaw_rate = float(np.clip(yaw_cmd, -yaw_lim, yaw_lim))
        self.v = float(np.clip(self.v + acc * self.dt, 0.0, self.max_v))
        self.psi += self.yaw_rate * self.dt
        self.x += self.v * math.cos(self.psi) * self.dt
        self.y += self.v * math.sin(self.psi) * self.dt

        theta, off, _ = self._geometry()
        dtheta = (theta - self.prev_theta + math.pi) % (2 * math.pi) - math.pi
        self.prev_theta = theta
        reward = self.R * dtheta - 0.05 * abs(off) / self.half_w
        done = abs(off) > self.half_w
        if done:
            reward -= 10.0
        self.last = np.array([steer, thr], dtype=np.float32)
        return self._obs(), reward, done, {}
