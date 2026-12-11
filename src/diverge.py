import os
import pickle
import numpy as np
import torch

ROOT = os.path.expanduser('~/loss-of-plasticity/lop/rl/data/sant_runs')


def load_log(arm, s):
    with open(f'{ROOT}/{arm}_s{s}/{s}.log', 'rb') as f:
        return pickle.load(f)


d = load_log('std', 4)
steps = np.array(d['termination_steps'])
rets = np.array(d['rets'], dtype=float)
bad = np.where(rets < -20000)[0]
print('standard PPO seed 4: episodes with return below -20000:', len(bad), 'of', len(rets))
if len(bad):
    print('first such episode ends at step', int(steps[bad[0]]), '| worst episode return', rets.min())
print('\nmean and minimum episode return per 1M steps (standard PPO seed 4):')
for a in range(0, 20_000_000, 1_000_000):
    m = (steps >= a) & (steps < a + 1_000_000)
    if m.any():
        print(f'  {a / 1e6:4.0f}M to {(a + 1e6) / 1e6:3.0f}M: mean {rets[m].mean():12.1f}   min {rets[m].min():12.1f}')

print('\nfinal actor network: size of weights and the log of the action noise')
for arm, s in [('std', 4), ('std', 0), ('l2', 4)]:
    path = f'{ROOT}/{arm}_s{s}/{s}.pth'
    if not os.path.exists(path):
        print('missing', path)
        continue
    actor = torch.load(path, map_location='cpu')['actor']
    print(f'--- {arm} seed {s}')
    for k, v in actor.items():
        if k == 'log_std':
            print(f'  log_std per action dimension: {np.round(v.numpy(), 2)}')
        elif k.endswith('weight'):
            print(f'  {k:22s} max|w| {v.abs().max().item():9.3f}   mean|w| {v.abs().mean().item():8.4f}')
