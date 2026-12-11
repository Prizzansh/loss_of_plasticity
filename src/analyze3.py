import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import analyze2 as A

OUT = A.OUT
ANT = A.EXPS['ant']
A.EXPS['ant_rr'] = dict(ANT, seeds=[0, 1, 2])
A.EXPS['ant_diag'] = dict(pat='lop/rl/data/sant_diag/{arm}_s{seed}/{seed}.log', seeds=[0, 1],
                          change=2_000_000, total=20_000_000, bin=100_000)
A.EXPS['car_fast'] = dict(pat='lop/rl/data/car_fast/{arm}_s{seed}/{seed}.log', seeds=[6, 7, 8],
                          change=100_000, total=5_000_000, bin=25_000)
LABEL = {'std': 'Standard PPO', 'l2': 'PPO + L2 (wd 1e-3)', 'cbp': 'PPO + CBP (+L2 wd 1e-4)',
         'l2lo': 'PPO + L2 (wd 1e-4), no CBP', 'cbphi': 'CBP rr=1e-3', 'cbplo': 'CBP rr=1e-5'}
COLOR = {'std': 'tab:red', 'l2': 'tab:blue', 'cbp': 'tab:green', 'l2lo': 'tab:purple',
         'cbphi': 'tab:orange', 'cbplo': 'tab:brown'}
PAIRS = [('cbp', 'l2lo'), ('cbp', 'l2'), ('l2', 'std'), ('cbp', 'std'), ('l2lo', 'l2'),
         ('cbp', 'cbphi'), ('cbp', 'cbplo')]


def phases(steps, c, total):
    """Rebuild the real friction-change steps with the training code's rule."""
    prev, pts = 0, []
    for t in steps:
        if t - prev > c:
            prev = int(t)
            pts.append(prev)
    edges = [0] + pts + [total]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a >= 0.9 * c]


def phase_metrics(steps, rets, a, b, nbins=20):
    L = b - a
    me = (steps >= b - 0.2 * L) & (steps < b)
    end = rets[me].mean() if me.any() else np.nan
    rec = np.nan
    if end > 0:
        w = L / nbins
        for i in range(nbins):
            m = (steps >= a + i * w) & (steps < a + (i + 1) * w)
            if m.any() and rets[m].mean() >= 0.9 * end:
                rec = i * w
                break
    return end, rec


def analyse(exp, arms):
    cfg = A.EXPS[exp]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    res = {}
    for arm in arms:
        curves = []
        for s in cfg['seeds']:
            d = A.load(exp, arm, s)
            if d is None:
                continue
            if not A.finished(d, cfg['total']):
                print(f'[{exp}] skipping unfinished {arm} seed {s}')
                continue
            steps = np.array(d['termination_steps'])
            rets = np.array(d['rets'], dtype=float)
            x, y = A.curve(steps, rets, cfg['total'], cfg['bin'])
            ax.plot(x, y, color=COLOR[arm], alpha=0.25, lw=0.8)
            curves.append(y)
            ph = phases(steps, cfg['change'], cfg['total'])
            M = np.array([phase_metrics(steps, rets, a, b) for a, b in ph])
            n = len(ph)
            k = max(1, n // 3)
            rec = M[1:, 1]
            res.setdefault(arm, {})[s] = dict(
                early=np.nanmean(M[:k, 0]), late=np.nanmean(M[-k:, 0]), n=n,
                rec=np.nanmedian(rec) if np.isfinite(rec).any() else np.nan)
        if curves:
            ax.plot(x, np.nanmedian(np.array(curves), axis=0), color=COLOR[arm], lw=2,
                    label=f'{LABEL[arm]} (n={len(curves)})')
    if not res:
        print(f'[{exp}] no finished runs yet')
        plt.close(fig)
        return
    for k in range(1, cfg['total'] // cfg['change']):
        ax.axvline(k * cfg['change'], color='gray', lw=0.3, ls=':')
    if exp.startswith('ant'):
        ax.set_ylim(-2000, 7500)
    ax.set_xlabel('environment steps')
    ax.set_ylabel('mean episode return')
    ax.set_title(f'{exp}: thick = median of seeds, dotted = nominal friction changes')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f'{exp}_curves_v3.png'), dpi=150)
    plt.close(fig)

    print(f'\n===== {exp}: exact phase boundaries; early/late = first/last third of phases =====')
    for arm, r in res.items():
        ss = sorted(r)
        e = np.array([r[s]['early'] for s in ss])
        l = np.array([r[s]['late'] for s in ss])
        rc = np.array([r[s]['rec'] for s in ss])
        print(f'{LABEL[arm]}  seeds {ss}, {r[ss[0]]["n"]} phases per run')
        print(f'   median early {np.median(e):8.1f} | median late {np.median(l):8.1f} | per-seed late {np.round(l, 0)}')
        print(f'   recovery time (steps to 90% of end-of-phase return): median {np.nanmedian(rc):9.0f} | per-seed {np.round(rc, 0)}')
    for a_, b_ in PAIRS:
        both = sorted(set(res.get(a_, {})) & set(res.get(b_, {})))
        if not both:
            continue
        dl = np.array([res[a_][s]['late'] - res[b_][s]['late'] for s in both])
        dr = np.array([res[a_][s]['rec'] - res[b_][s]['rec'] for s in both])
        ok = np.isfinite(dr)
        print(f'  {a_} vs {b_}: late return higher for {a_} in {(dl > 0).sum()}/{len(dl)} seeds '
              f'(mean diff {np.mean(dl):.1f}); recovery faster for {a_} in {(dr[ok] < 0).sum()}/{ok.sum()} seeds')


if __name__ == '__main__':
    analyse('ant', ['std', 'l2', 'cbp', 'l2lo'])
    analyse('ant_rr', ['cbp', 'cbphi', 'cbplo'])
    analyse('car20m', ['std', 'l2', 'cbp'])
    analyse('car_fast', ['std', 'l2', 'cbp'])
    A.diagnostics('ant_diag')
    A.diagnostics('car_fast')
    print('\nfigures saved in', OUT)
