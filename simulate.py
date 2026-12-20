"""Replay saved random streams without modifying the published data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path

for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from ae.algorithms import simulate_batch
from ae.variants import simulate

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
RUNS = json.loads((DATA/'runs.json').read_text())
SETTINGS = json.loads((DATA/'settings.json').read_text())


@lru_cache(None)
def angles(group):
    with np.load(DATA/'angles.npz') as data:
        return data[group]


def generate(key, test=False):
    r = RUNS[key]
    group, method = r['group'], r['method']
    size, Q, D = r['batch_size'], r['Q'], r['D']
    config = SETTINGS[r['config']]
    with np.load(DATA/'seeds.npz') as data:
        seeds = data[key]
    parts = []
    for i, seed in enumerate(seeds[:1] if test else seeds):
        if config:
            angle = angles(group)[i*size:(i+1)*size] if group in ('calibration','pooled') else .5
            name = 'hae' if method in ('t2','t4','t8') else method
            raw = simulate_batch(name,Q,D,angle,size,int(seed),config['options'],config['windows'])
            parts.append((raw['errors'],raw['queries']))
        else:
            parts.append(simulate(method,Q,D,group,int(seed),size))
    return tuple(np.concatenate(values) for values in zip(*parts))


def replay(key):
    path = ROOT/'replay'/f'{key}.npz'
    if path.exists():
        return f'{key} already complete'
    e,q = generate(key)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, errors=e, queries=q)
    tmp.replace(path)
    return f'{key} {len(e)} trials'


def verify(strict=False):
    # One original batch at a modest depth per group and method.
    examples = {}
    for key,r in RUNS.items():
        pair = r['group'],r['method']
        if pair not in examples or abs(r['D']-32)<abs(RUNS[examples[pair]]['D']-32):
            examples[pair] = key
    matches = 0
    for (group,method), key in examples.items():
        e,q = generate(key,test=True)
        r = RUNS[key]
        if (len(q)!=r['batch_size'] or np.any(q<1) or np.any(q>2*r['Q'])
                or not np.isfinite(e).all() or np.any(e<0) or np.any(e>np.pi/2)):
            raise ValueError(f'Invalid batch {key}')
        again = generate(key,test=True)
        np.testing.assert_array_equal(q,again[1])
        np.testing.assert_array_equal(e,again[0])
        with np.load(DATA/(group+'.npz')) as f:
            same = (np.array_equal(q,f[key+'_queries'][:len(q)]) and
                    np.allclose(e,f[key+'_errors'][:len(e)],rtol=1e-10,atol=1e-12))
        matches += int(same)
        print(group,method,key,'archive match' if same else 'different random stream or estimates')
    print(f'{len(examples)} deterministic local batches, {matches} matched the archive.')
    if strict and matches != len(examples):
        raise SystemExit('Archive differences detected. See the environment notes in README.md.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--strict',action='store_true',help='Also require agreement with archived batches')
    mode.add_argument('--verify',action='store_true')
    mode.add_argument('--run',metavar='ID',help='Single design from data/runs.json')
    mode.add_argument('--group',choices=['depth','pooled','budget','calibration','all'])
    parser.add_argument('--workers',type=int,default=1)
    args = parser.parse_args()
    if args.verify or args.strict:
        verify(args.strict)
    else:
        keys = [k for k,r in RUNS.items() if args.run==k or args.group in ('all',r['group'])]
        if not keys:
            parser.error('Unknown run ID')
        (ROOT/'replay').mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for status in pool.map(replay,keys):
                print(status,flush=True)
