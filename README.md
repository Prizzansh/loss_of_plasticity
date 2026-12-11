# Loss of plasticity under changing friction: PPO vs PPO + continual backpropagation

RL course project (Priyansh Pal, Roll No. 2023403). We reproduced, at reduced scale, the changing-friction Ant experiment of Dohare et al., *Loss of plasticity in deep continual learning* (Nature 632, 768-774, 2024), added a control arm and a CBP replacement-rate test, and built our own car simulator as an extension.

**What is and is not ours.** PPO, continual backpropagation, the Ant friction environment and the base configs are the authors' code (https://github.com/shibhansh/loss-of-plasticity) and are *not* included here. This repository holds only our additions: the car environment, a small patch, a config generator, and the analysis scripts.

## Use
1. Set up the environment and clone the authors' repo as in `project_code.ipynb` (Ubuntu 22.04 / WSL2, Python 3.8, PyTorch 2.1.0 CPU, gym 0.23.1, MuJoCo 2.1, scipy 1.10.1).
2. Copy our files into the clone, keeping the folder layout: `cp -r src/* ~/loss-of-plasticity/`
3. From the root of the clone: `python apply_patches.py`, then `cd lop/rl && python make_configs.py`.
4. Launch runs and analyse as shown in the notebook (each 20M-step run takes hours; the notebook documents what we ran).

## Files
- `project_code.ipynb`: all code in order, with explanations
- `src/lop/envs/car_env.py`: car simulator (friction limits cornering speed)
- `src/apply_patches.py`: registers the car and creates `run_ppo_car.py` from the authors' script
- `src/lop/rl/make_configs.py`: generates every config (Ant, control arm, replacement rate, diagnostics, car)
- `src/lop/rl/car_eval.py`, `src/lop/rl/car_demo2.py`: car robustness test and demo animation
- `src/analyze2.py`, `src/analyze3.py`, `src/ant_seeds.py`, `src/diverge.py`: analysis
- `src/scratch/test_car.py`: sanity check of the car with a hand-written controller

Large outputs (`data/`, `logs/`, checkpoints) are not committed (see `.gitignore`).
