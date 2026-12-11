import os, pickle, warnings
import numpy as np
import torch  # needed so pickled tensors can be loaded
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
ROOT = os.path.expanduser('~/loss-of-plasticity')
OUT = os.path.join(ROOT, 'results')
os.makedirs(OUT, exist_ok=True)

EXPS = {
    'ant': dict(pat='lop/rl/data/sant_runs/{arm}_s{seed}/{seed}.log', seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8],
                change=2_000_000, total=20_000_000, bin=100_000),
    'car5m': dict(pat='lop/rl/data/car/{arm}_s{seed}/{seed}.log', seeds=[0, 1, 2],
                  change=500_000, total=5_000_000, bin=25_000),
    'car20m': dict(pat='lop/rl/data/car_long/{arm}_s{seed}/{seed}.log', seeds=[3, 4, 5],
                   change=500_000, total=20_000_000, bin=50_000),
}
ARMS = {'std': 'Standard PPO', 'l2': 'PPO + L2', 'cbp': 'PPO + CBP (+L2)'}
COLORS = {'std': 'tab:red', 'l2': 'tab:blue', 'cbp': 'tab:green'}


def load(name, arm, seed):
    p = os.path.join(ROOT, EXPS[name]['pat'].format(arm=arm, seed=seed))
    if not os.path.exists(p):
        return None
    try:
        with open(p, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print('could not read', p, e)
        return None


def finished(d, total):
    return d is not None and len(d['termination_steps']) > 0 and d['termination_steps'][-1] >= total - 1000


def curve(steps, rets, total, b):
    edges = np.arange(0, total + b, b)
    idx = np.digitize(steps, edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(out)):
        m = idx == i
        if m.any():
            out[i] = rets[m].mean()
    return edges[:-1] + b / 2, out


def phase_stats(steps, rets, c, total):
    starts, ends = [], []
    for k in range(total // c):
        a, b = k * c, (k + 1) * c
        if steps.max() < b - 1000:
            break
        ms = (steps >= a) & (steps < a + 0.1 * c)
        me = (steps >= b - 0.2 * c) & (steps < b)
        starts.append(rets[ms].mean() if ms.any() else np.nan)
        ends.append(rets[me].mean() if me.any() else np.nan)
    return np.array(starts), np.array(ends)


def mean_curve(lst):
    n = min(len(a) for a in lst)
    return np.mean([a[:n] for a in lst], axis=0)


def diagnostics(name):
    cfg = EXPS[name]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for arm in ARMS:
        dead, wmag, srank = [], [], []
        for s in cfg['seeds']:
            d = load(name, arm, s)
            if not finished(d, cfg['total']):
                continue
            pfa, pw, sr = d.get('pol_features_activity'), d.get('pol_weights'), d.get('stable_rank')
            if pfa is None or pw is None or sr is None:
                continue
            last = int(d['termination_steps'][-1])
            T = last // 1000
            dead.append((np.asarray(pfa)[1:T, 0, :] == 0).mean(axis=1))
            wmag.append(np.asarray(pw)[1:T, 0])
            srank.append(np.asarray(sr)[1:max(2, last // 10000)])
        for ax, data, scale in zip(axs, [dead, wmag, srank], [1000, 1000, 10000]):
            if data:
                y = mean_curve(data)
                ax.plot((np.arange(len(y)) + 1) * scale, y, color=COLORS[arm], label=ARMS[arm])
    for ax, t in zip(axs, ['fraction of dead units (layer 1)', 'mean |weight| (layer 1)',
                           'stable rank of features']):
        ax.set_title(f'{name}: {t}')
        ax.set_xlabel('environment steps')
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f'{name}_diagnostics.png'), dpi=150)
    plt.close(fig)


def run_exp(name):
    cfg = EXPS[name]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    res = {}
    for arm in ARMS:
        curves = []
        for s in cfg['seeds']:
            d = load(name, arm, s)
            if d is None:
                continue
            if not finished(d, cfg['total']):
                print(f'[{name}] skipping unfinished run {arm} seed {s}')
                continue
            steps = np.array(d['termination_steps'])
            rets = np.array(d['rets'], dtype=float)
            x, y = curve(steps, rets, cfg['total'], cfg['bin'])
            ax.plot(x, y, color=COLORS[arm], alpha=0.25, lw=0.8)
            curves.append(y)
            st, en = phase_stats(steps, rets, cfg['change'], cfg['total'])
            n = len(en)
            k = max(1, n // 3)
            gain = en[1:] - st[1:]
            res.setdefault(arm, {})[s] = dict(
                early=np.nanmean(en[:k]), late=np.nanmean(en[-k:]),
                gain_early=np.nanmean(gain[:k]), gain_late=np.nanmean(gain[-k:]), n=n)
        if curves:
            ax.plot(x, np.nanmedian(np.array(curves), axis=0), color=COLORS[arm], lw=2,
                    label=f'{ARMS[arm]} (n={len(curves)} seeds)')
    for k in range(1, cfg['total'] // cfg['change']):
        ax.axvline(k * cfg['change'], color='gray', lw=0.3, ls=':')
    ax.set_xlabel('environment steps')
    ax.set_ylabel('mean episode return')
    ax.set_title(f'{name}: return over training (thick = median of seeds, dotted = friction changes)')
    ax.legend()
    if name == 'ant':
        ax.set_ylim(-2000, 7500)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f'{name}_curves.png'), dpi=150)
    plt.close(fig)

    print(f'\n===== {name}: finished runs only; early/late = first/last third of phases =====')
    for arm, r in res.items():
        seeds = sorted(r)
        n = r[seeds[0]]['n']
        k = max(1, n // 3)
        print(f'{ARMS[arm]}  (seeds {seeds}, {n} phases, third = {k} phases)')
        for key, label in [('early', 'end-of-phase return, early'), ('late', 'end-of-phase return, late'),
                           ('gain_early', 'recovery gain, early'), ('gain_late', 'recovery gain, late')]:
            v = np.array([r[s][key] for s in seeds])
            print(f'   {label:28s} mean {v.mean():8.1f}   std {v.std():7.1f}')
    for key, label in [('late', 'late return'), ('gain_late', 'late recovery gain')]:
        print(f'  -- paired by seed ({label}) --')
        for a, b in [('cbp', 'l2'), ('cbp', 'std'), ('l2', 'std')]:
            common = sorted(set(res.get(a, {})) & set(res.get(b, {})))
            if not common:
                continue
            diffs = np.array([res[a][s][key] - res[b][s][key] for s in common])
            print(f'   {ARMS[a]} minus {ARMS[b]}: mean {diffs.mean():8.1f}, '
                  f'higher in {(diffs > 0).sum()} of {len(diffs)} seeds  {np.round(diffs, 0)}')


if __name__ == '__main__':
    for nm in ['ant', 'car5m', 'car20m']:
        run_exp(nm)
    diagnostics('car5m')
    diagnostics('car20m')
    print('\nfigures saved in', OUT)
