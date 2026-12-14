"""Post hoc decomposition of prospective outcomes; no model or policy selection."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path
import numpy as np
from .analysis import verify
from .controller import ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=42,choices=[42])
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=os.getenv("SIMIS_RUN_DIR"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    def read(name):
        return json.loads((args.data/name).read_text())
    rows = read('trial.json')
    verify(rows)
    ledger = read('meter.json')
    y = read('evaluation_labels.json')
    points = {}
    for arm in ARMS:
        obs = {}
        for r in rows:
            if r['arm']!=arm:
                continue
            for b,h in enumerate(r['hashes']):
                def votes(pair):
                    chosen = [p[b] for p in pair if p[b]>=0]
                    return sum(x==y[h] for x in chosen)/max(1,len(chosen))
                both = r['served'] and min(x[b] for x in r['answers'])>=0
                paid = votes(r['record']['reports']) if r['served'] else 0
                forced = votes(r['answers']) if r['served'] else 0
                obs[h] = (r['served'],both,paid,forced)
        assert len(obs)==256
        points[arm]=obs
    result = dict(seed=42,post_hoc=True,units="counts, including half-credit for ties")
    result['attempt_status'] = dict(Counter(x['result']['status'] for x in ledger))
    result['observed_invalid'] = sum(x['result']['answer']<0 for x in ledger)
    counts = {}
    for arm in ARMS:
        sub = [r for r in rows if r['arm']==arm]
        obs = list(points[arm].values())
        counts[arm] = dict(served=sum(x[0] for x in obs),two_valid=sum(x[1] for x in obs),
                           credit=sum(x[2] for x in obs),forced=sum(x[3] for x in obs),
                           stops=sum(not r['served'] and 'decision' in r for r in sub),
                           checked=sum(r['record']['checked'] for r in sub if r['served']),
                           no_checks=[w for w in range(8) if not any(r['record']['checked'] for r in sub
                                      if r['served'] and r['workload']==w)])
    result['arms'] = counts
    paired = {}
    for h,left in points["private"].items():
        right = points["ordinary"][h]
        name = ("both_served_both_valid" if left[1] and right[1] else
                "both_served_incomplete" if left[0] and right[0] else
                "private_only" if left[0] else "ordinary_only" if right[0] else "neither")
        d = paired.setdefault(name,dict(questions=0,private=0.,ordinary=0.,
                                        private_forced=0.,ordinary_forced=0.))
        d['questions']+=1
        for arm,entry in zip(('private','ordinary'),(left,right)):
            d[arm]+=entry[2]
            d[arm+'_forced']+=entry[3]
    assert sum(x['questions'] for x in paired.values())==256
    result['paired'] = paired
    (args.out/'live_breakdown.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
