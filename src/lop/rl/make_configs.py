"""Generate every config used in the project (run from lop/rl inside the authors' clone).
Base configs are the authors' cfg/sant/{std,l2,cbp}.yml. Seeds index the authors' friction file,
so for the same seed all algorithms see the same friction sequence."""
import os
import pickle
import numpy as np


def make_cfg(base, out, over):
    lines, seen = [], set()
    for line in open(base).read().splitlines():
        key = line.split(':')[0].strip()
        if key in over:
            lines.append(f"{key}: {over[key]}")
            seen.add(key)
        else:
            lines.append(line)
    for k, v in over.items():
        if k not in seen:
            lines.append(f"{k}: {v}")
    open(out, 'w').write('\n'.join(lines) + '\n')


DIAG = "['pol_features_activity', 'pol_weights', 'val_weights', 'stable_rank']"

# ---- car friction tables: 100 seeds x 50 phases, log-uniform in [0.25, 1.5] (and an all-ones table)
np.random.seed(0)
pickle.dump(np.ones((100, 50)), open('cfg/car_frictions_fixed', 'wb'))
pickle.dump(np.exp(np.random.uniform(np.log(0.25), np.log(1.5), size=(100, 50))),
            open('cfg/car_frictions', 'wb'))

os.makedirs('cfg/run', exist_ok=True)
CAR = {'env_name': "'CarFriction-v0'", 'frictions_file': "'cfg/car_frictions'", 'to_log': DIAG}

# ---- Ant: std / l2 / cbp, seeds 0-8 (authors' configs, only the output folder changed)
for arm in ['std', 'l2', 'cbp']:
    for s in range(9):
        d = f'data/sant_runs/{arm}_s{s}/'
        os.makedirs(d, exist_ok=True)
        make_cfg(f'cfg/sant/{arm}.yml', f'cfg/run/{arm}_s{s}.yml', {'dir': f"'{d}'"})

# ---- Ant control "l2lo": CBP's settings with the replacement rate set to 0 (CBP off), seeds 0-8
for s in range(9):
    d = f'data/sant_runs/l2lo_s{s}/'
    os.makedirs(d, exist_ok=True)
    make_cfg('cfg/sant/cbp.yml', f'cfg/run/l2lo_s{s}.yml',
             {'rr': 0, 'dir': f"'{d}'", 'label': "'PPO+L2 (wd 1e-4)'"})

# ---- Ant replacement-rate test: CBP with rr 1e-3 (cbphi) and 1e-5 (cbplo), seeds 0-2
os.makedirs('cfg/ant_rr', exist_ok=True)
for name, rr in [('cbphi', '1e-3'), ('cbplo', '1e-5')]:
    for s in range(3):
        d = f'data/sant_runs/{name}_s{s}/'
        os.makedirs(d, exist_ok=True)
        make_cfg('cfg/sant/cbp.yml', f'cfg/ant_rr/{name}_s{s}.yml',
                 {'rr': rr, 'dir': f"'{d}'", 'label': f"'CBP rr={rr}'"})

# ---- Ant runs with plasticity diagnostics logged (seeds 0-1)
for arm in ['std', 'l2', 'cbp']:
    for s in range(2):
        d = f'data/sant_diag/{arm}_s{s}/'
        os.makedirs(d, exist_ok=True)
        make_cfg(f'cfg/sant/{arm}.yml', f'cfg/run/diag_{arm}_s{s}.yml', {'dir': f"'{d}'", 'to_log': DIAG})

# ---- Car learnability gate: standard PPO, fixed friction 1.0, 1M steps
os.makedirs('cfg/car', exist_ok=True)
os.makedirs('data/car/gate', exist_ok=True)
make_cfg('cfg/sant/std.yml', 'cfg/car/gate_std.yml',
         dict(CAR, n_steps='1e6', change_time='100000000000', frictions_file="'cfg/car_frictions_fixed'",
              dir="'data/car/gate/'", to_log='[]', label="'Gate PPO'"))

# ---- Car experiments: (folder, seeds, n_steps, change_time)
for folder, seeds, n_steps, change in [('car', [0, 1, 2], '5e6', '500000'),
                                       ('car_long', [3, 4, 5], '2e7', '500000'),
                                       ('car_fast', [6, 7, 8], '5e6', '100000')]:
    os.makedirs(f'cfg/{folder}', exist_ok=True)
    for arm in ['std', 'l2', 'cbp']:
        for s in seeds:
            d = f'data/{folder}/{arm}_s{s}/'
            os.makedirs(d, exist_ok=True)
            make_cfg(f'cfg/sant/{arm}.yml', f'cfg/{folder}/{arm}_s{s}.yml',
                     dict(CAR, n_steps=n_steps, change_time=change, dir=f"'{d}'"))
print('configs written')
