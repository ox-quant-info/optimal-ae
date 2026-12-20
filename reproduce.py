"""Recompute the paper's tables, numerical checks and six figures."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import defaultdict
from contextlib import nullcontext

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'output/data'
BASE = ('hae','gae','uniform','gaussian','powerlaw','classical')
METHODS = ('hae','gae','powerlaw','gaussian', 'mlae','geometric','chebae','miqae')
RUNS = json.loads((DATA/'runs.json').read_text())
POINTS = json.loads((DATA/'points.json').read_text())


def save(name, rows):
    with (OUT / (name+'.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def quantile(e, p=.95):
    return float(np.quantile(e, p, method='higher'))


def summary(e):
    s = np.sort(e)
    result = {}
    for key, p in [('median', .5), ('p95', .95)]:
        lo, hi = binom.ppf([.025, .975], len(s), p).astype(int)
        result[key] = quantile(s, p)
        result[key+'_low'] = s[lo-1] if lo else 0.
        result[key+'_high'] = s[hi] if hi < len(s) else np.pi/2
    return result


def trials(group, replay):
    data = {}
    with (nullcontext() if replay else np.load(DATA/(group+'.npz'))) as archive:
        for key, r in RUNS.items():
            if r['group'] != group:
                continue
            if replay:
                with np.load(ROOT/'replay'/f'{key}.npz') as f:
                    e, q = f['errors'], f['queries']
            else:
                e, q = archive[key+'_errors'], archive[key+'_queries']
            n = 5000 if group == 'calibration' else 10000
            if e.shape != (n,) or q.shape != (n,) or not np.isfinite(e).all() or min(q) < 1:
                raise ValueError(f'Invalid trial data for {key}')
            data[key] = (e,q)
    return data


def depth(replay):
    raw = {**trials('depth', replay), **trials('pooled', replay)}
    lookup = {(RUNS[r['run']]['group'], RUNS[r['run']]['method'], r['M']):r['run']
              for r in POINTS if 'M' in r}
    main, checks, variants, fixed = [], [], [], []
    for j in range(21):
        M = 2**j
        def value(name):
            return quantile(raw[lookup['depth', name, M]][0])
        for a in BASE:
            key = lookup['depth', a, M]
            e, q = raw[key]
            Q = RUNS[key]['Q']
            keep = q <= Q
            pooled = summary(raw[lookup['pooled', a, M]][0])
            p, cond = quantile(e), quantile(e[keep])
            stats = summary(e)
            main.append(dict(algorithm=a, hardware_cap=M, budget=Q, error_quantile=p,
                             ci_low=stats['p95_low'], ci_high=stats['p95_high']))
            checks.append(dict(algorithm=a, M=M, D=RUNS[lookup['pooled',a,M]]['D'], trials=len(e),
                fixed_p95=p, within_budget=int(sum(keep)), conditional_p95=cond,
                increase_pct=100*(cond/p-1), mean_queries_retained=q[keep].mean(),
                pooled_median=pooled['median'], pooled_p95=pooled['p95'],
                pooled_lo=pooled['p95_low'], pooled_hi=pooled['p95_high']))
        variants.append(dict(M=M, **{a:value(a) for a in
            ['hae','powerlaw','hae_mle','tilt_ls','tilt_mle','gae_mod','gae']},fixed8_ls=value('t8')))
        fixed.append(dict(M=M, **{a:value(a) for a in ['t2','t4','t8']}))
    save('depth', main)
    save('depth_checks', checks)
    save('depth_variants_p95', variants)
    save('entropic_fixed_ls', fixed)
    from ae.intervals import intervals
    save('ratio_intervals', intervals(raw,lookup))
    for name in BASE[:4]:
        print(f"{name}: maximum hard-budget increase {max(r['increase_pct'] for r in checks if r['algorithm']==name):.2f}%")
    ratios = [r['hae']/r['powerlaw'] for r in variants]
    print(f'HAE vs power-law: maximum excess {100*(max(ratios)-1):.2f}%, plateau reduction {100*(1-ratios[-1]):.2f}%')


def rankings(group, raw):
    scores = defaultdict(dict)
    for p in POINTS:
        key = p['run']
        if key in raw and 'candidate' in p:
            spec = RUNS[key]
            scores[spec['method'],p['candidate']][spec['Q']] = key
    rows, winners = [], {}
    for (a,code), keys in scores.items():
        scaled = [Q*quantile(raw[k][0]) for Q,k in sorted(keys.items())]
        if len(keys) != (5 if group=='calibration' else 11):
            raise ValueError(f'Incomplete sweep for {code}')
        score = max(scaled) if group=='calibration' else np.mean(scaled)
        rows.append(dict(algorithm=a, candidate_id=code, score=score))
        if a not in winners or score < winners[a][0]:
            winners[a] = (score,code)
    for r in rows:
        r['selected'] = winners[r['algorithm']][1] == r['candidate_id']
    save(group+'_scores',rows)
    return {k for a in METHODS for k in scores[a,winners[a][1]].values()}


def budget(replay):
    raw = trials('budget',replay)
    chosen = rankings('budget',raw)
    rows, checks = [], []
    for key, (e,q) in raw.items():
        a, Q = RUNS[key]['method'], RUNS[key]['Q']
        if key not in chosen and a not in ('hae_mle','gae_combined'):
            continue
        rows.append(dict(algorithm=a,budget=Q,trials=len(e),**summary(e)))
        if a == 'hae':
            mask = q<=Q
            r = dict(budget=Q,trials=len(e),retained=int(mask.sum()),retained_fraction=mask.mean(),
                     retained_mean_queries=q[mask].mean(),retained_mean_fraction=q[mask].mean()/Q)
            for name,p in [('median',.5),('p95',.95)]:
                x,y = Q*quantile(e,p),Q*quantile(e[mask],p)
                r.update({'original_Q_'+name:x,'filtered_Q_'+name:y,name+'_increase_percent':100*(y/x-1)})
            checks.append(r)
    save('budget_variants',rows)
    save('budget_check_hae',checks)
    for field in ('retained_fraction','retained_mean_fraction','filtered_Q_p95'):
        print(f"HAE mean {field}: {np.mean([r[field] for r in checks]):.4f}")
    for field in ('median_increase_percent','p95_increase_percent'):
        print(f"HAE maximum {field}: {max(r[field] for r in checks):.2f}")


def check():
    for path in sorted((ROOT/'reference').glob('*.csv')):
        def table(p):
            with p.open() as f:
                rows = list(csv.DictReader(f))
            return {tuple(r[k] for k in ('algorithm','M','budget','method','candidate_id') if k in r):r for r in rows}
        expected = table(path)
        scores = path.stem == 'budget_settings'
        actual = table(OUT/'budget_scores.csv' if scores else OUT/path.name)
        if expected.keys() != actual.keys():
            raise ValueError(f'Unexpected rows in {path.name}')
        for k,r in expected.items():
            for field in (['selected','mean_Q_epsilon95'] if scores else r):
                v = actual[k]['score' if field=='mean_Q_epsilon95' else field]
                if v != r[field]:
                    np.testing.assert_allclose(float(v),float(r[field]),rtol=1e-10,atol=1e-12,
                                               err_msg=f'{path.name} {k} {field}')
        print(f'Checked {len(expected)} rows against {path.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-plots',action='store_true',help='Only compute tables and check results')
    parser.add_argument('--replay',action='store_true',help='Use a complete local simulation instead of the archived samples')
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    rankings('calibration',trials('calibration',args.replay))
    depth(args.replay)
    budget(args.replay)
    if not args.replay:
        check()
    if not args.no_plots:
        (ROOT/'output/figures').mkdir(exist_ok=True)
        for script in ('figures12','figure3','figures45','figure6'):
            subprocess.run([sys.executable, f'plots/{script}.py'],check=True,cwd=ROOT,
                           env=dict(os.environ,MPLBACKEND='Agg'))
        print('Saved Figures 1–6 to output/figures/')
