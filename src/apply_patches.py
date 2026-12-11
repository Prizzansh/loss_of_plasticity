"""Run from the root of the authors' clone (~/loss-of-plasticity), after copying our files into it."""

# 1. register our car environment next to the authors' environments
init = 'lop/envs/__init__.py'
text = open(init).read()
if 'CarFriction-v0' not in text:
    text += '\n\nregister(\n    id="CarFriction-v0",\n    entry_point="lop.envs.car_env:CarFrictionEnv",\n    max_episode_steps=500,\n)\n'
    open(init, 'w').write(text)

# 2. copy the authors' training script and let it treat the car like the Ant
src = open('lop/rl/run_ppo.py').read()
old = "['SlipperyAnt-v2', 'SlipperyAnt-v3']"
new = "['SlipperyAnt-v2', 'SlipperyAnt-v3', 'CarFriction-v0']"
assert old in src, 'unexpected run_ppo.py'
open('lop/rl/run_ppo_car.py', 'w').write(src.replace(old, new))
print('patched')
