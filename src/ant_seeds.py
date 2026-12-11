import numpy as np
from analyze2 import load, finished, phase_stats, EXPS

cfg = EXPS['ant']
print('per-seed end-of-phase return: early third | late third | worst single episode')
for arm in ['std', 'l2', 'cbp']:
    early, late = [], []
    for s in cfg['seeds']:
        d = load('ant', arm, s)
        if not finished(d, cfg['total']):
            continue
        steps = np.array(d['termination_steps'])
        rets = np.array(d['rets'], dtype=float)
        st, en = phase_stats(steps, rets, cfg['change'], cfg['total'])
        k = max(1, len(en) // 3)
        e, l = float(np.nanmean(en[:k])), float(np.nanmean(en[-k:]))
        early.append(e)
        late.append(l)
        print(f'{arm} seed {s}: early {e:9.1f}  late {l:11.1f}  worst episode {rets.min():12.1f}')
    print(f'{arm}: MEDIAN early {np.median(early):.1f}, MEDIAN late {np.median(late):.1f}\n')
