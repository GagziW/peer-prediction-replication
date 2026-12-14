"""Run with python -m swarm_pp.joint.run inside SIMIS. Only uses archived numeric data."""
import os
import json
import argparse
import sys
import platform
from pathlib import Path
import numpy as np
from .game import HASHES, read, unpack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=[42], default=42)
    parser.add_argument('--steps', nargs='+', default=['check','profiles','learning','intervention','coded','anchor','weighted','thresholds','comparisons'])
    default = Path(os.getenv('SIMIS_DATA_DIR', 'data'))/'swarm-iclr-20260925'
    parser.add_argument('--data', type=Path, default=default)
    parser.add_argument('--out', type=Path, default=os.getenv('SIMIS_RUN_DIR'))
    args = parser.parse_args()
    assert sys.version_info[:2] == (3,11)
    if not args.out:
        parser.error('Output directory required')
    root, out = args.data, args.out
    out.mkdir(exist_ok=True, parents=True)
    data = read(root, 'bank')
    cal, test = [unpack(data,s) for s in ('calibration','confirmation')]
    manifest = dict(dataset='TIGER-Lab/MMLU-Pro (archived September 2026)',
                    dataset_revision=data['revision'], source=os.getenv('SIMIS_REVISION'),
                    seed=args.seed, steps=args.steps, python=platform.python_version(),
                    numpy=np.__version__, input_json_sha256=HASHES,
                    samples=[252,182], models=data['models'], settings=data['settings'],
                    api_calls=0)
    (out/'reanalysis.json').write_text(json.dumps(manifest,indent=2)+'\n')
    # y is confined to the evaluation functions. Game and policy fitting never take it.
    y = np.array(read(root, 'evaluation'))
    assert y.shape == (182,) and y.min()>=0 and y.max()<10
    for step in args.steps:
        print('Running', step, flush=True)
        if step == 'check':
            from .checks import check
            check(cal,test,y,out)
        elif step == 'profiles':
            from .profiles import run
            run(cal,test,y,out,data)
        elif step == 'learning':
            from .learning import run
            run(cal,test,y,out)
        elif step == 'comparisons':
            from .comparisons import run
            run(test,y,out,data)
        elif step == 'thresholds':
            from .thresholds import run
            run(cal,test,out,data)
        elif step == 'weighted':
            from .weighted_learning import run
            run(cal,test,y,out)
        elif step == 'anchor':
            from .anchor import run
            run(cal,test,y,out,data)
        elif step == 'coded':
            from .coded_learning import run
            run(cal,test,y,out)
        elif step == 'intervention':
            from .intervention import run
            run(cal,test,y,out)
        else:
            raise ValueError(step)
    print('Completed', args.steps)


if __name__ == '__main__':
    main()
