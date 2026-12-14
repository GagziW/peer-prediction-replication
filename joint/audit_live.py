"""Verify live trial schedules, decisions, votes and provider charges without labels."""
from pathlib import Path
import argparse
import collections
import csv
import hashlib
import json
import os
import platform
import sys
import numpy as np
from .live_trial import (N,T,B,CAP,PRICE,MAXOUT,MODELS,TASK_SHA,SEED,batch_rng,
                         load,sha,write,validate,submit)
from .controller import ARMS,check
from .analysis import verify


def prepare(folder, source, out):
    """Export a compact record. No prompts, model prose, credentials or provider IDs."""
    lock = load(source/'frozen.json')
    for key in ('trial','receipts'):
        assert lock[key]==sha(source/(key+'.json'))
    assert sha(folder/'tasks.json')==TASK_SHA
    tasks = load(folder/'tasks.json')
    meta = load(folder/'selection_manifest.json')
    assert meta['tasks_file_sha256']==TASK_SHA
    fields = ('ix','hash','category','item_id','workload','round','slot','original_option_indices','ph','n')
    public = []
    for q in tasks:
        raw = q['prompt'].encode('utf-8')
        row = dict(q,ix=q['index'],ph=hashlib.sha256(raw).hexdigest(),n=len(raw)+1024)
        public.append({k:row[k] for k in fields})
    responses = load(source/'receipts.json')
    for row in responses:
        r = row['result']
        if r['job']:
            r['job'] = hashlib.sha256(r['job'].encode('utf-8')).hexdigest()
    write(out/'assignments.json',public)
    write(out/'meter.json',responses)
    (out/'trial.json').write_bytes((source/'trial.json').read_bytes())
    (out/'protocol.json').write_bytes((source/'protocol.json').read_bytes())
    (out/'selection_manifest.json').write_bytes((folder/'selection_manifest.json').read_bytes())
    write(out/'collection_lock.json',lock)
    assert lock['trial']==sha(out/'trial.json')


def verify_billing(data, dest):
    meta = load(data/'protocol.json')
    for key,value in dict(models=list(MODELS),prices=[list(p) for p in PRICE],
                          workloads=N,rounds=T,batch=B,cap=CAP,output_tokens=MAXOUT,
                          tasks_sha256=TASK_SHA,seed=SEED,reference_probability=.2).items():
        assert meta[key]==value,key
    tasks = load(data/'assignments.json')
    assert len(set(q['hash'] for q in tasks))==len(set(q['item_id'] for q in tasks))==len(tasks)==N*T*B
    assert all(sorted(q['original_option_indices'])==list(range(10)) for q in tasks)
    lock = load(data/'collection_lock.json')
    assert lock['trial']==sha(data/'trial.json')
    rows = load(data/'trial.json')
    verify(rows)
    ledger = load(data/'meter.json')
    meters = {r['order']['tag']:r for r in ledger}
    assert len(meters)==len(ledger)==lock['calls']
    ids = [r['result']['job'] for r in ledger if r['result']['job']]
    assert len(ids)==len(set(ids))
    spending = collections.defaultdict(float)
    expected_order = []
    by_group = collections.defaultdict(list)
    stopped = set()
    for t in range(T):
        slot_rows = rows[t*N*4:(t+1)*N*4]
        audits = []
        for w in range(N):
            order = batch_rng(w,0,1).permutation(list(ARMS)).tolist()
            qs = tasks[(w*T+t)*B:(w*T+t+1)*B]
            assert set(q['category'] for q in qs)=={'business','math','economics','psychology'}
            assert [q['slot'] for q in qs]==list(range(B))
            block = {}
            for s,arm in enumerate(order):
                row = slot_rows[w*4+s]
                assert (row['workload'],row['slot'],row['arm'],row['round_index'])==(w,s,arm,t)
                assert [q['hash'] for q in qs]==row['hashes']
                k = w,arm
                if k in stopped:
                    assert not row['served'] and row['charge']==0 and 'decision' not in row
                    continue
                agents = [1,2]+([] if arm=='minimum' else [0])
                res = sum((PRICE[i][0]*q['n']+PRICE[i][1]*MAXOUT)/1e6 for i in agents for q in qs)
                assert abs(res-row['reserve'])<1e-10
                if spending[k]+res>CAP+1e-12:
                    assert not row['served'] and row['charge']==0
                    stopped.add(k)
                    continue
                assert row['served']
                d = row['decision']
                assert submit(w,arm,t,d,row['answers'])==row['record']['reports']
                actual = 0.
                checked = arm!='minimum' and check(w,t)
                assert (row['ref'] is not None)==checked
                block[s] = {}
                for i in [1,2]+([0] if checked else []):
                    act = d['actions'][i-1] if i else 0
                    for b,q in enumerate(qs):
                        tag = f"w{w}t{t}s{s}i{i}q{b}"
                        entry = meters[tag]
                        job,r = entry['order'],entry['result']
                        assert job['ph']==q['ph'] and job['n']==q['n']
                        assert (job['mi'],job['a'],job['ix'])==(i,act,q['ix'])
                        assert abs(job['limit']-(q['n']*PRICE[i][0]+MAXOUT*PRICE[i][1])/1e6)<1e-10
                        usd,ktok = validate(job,r)
                        actual += usd
                        by_group[i,act].append(r)
                        if i==0:
                            assert r['answer']==row['ref'][b]
                            audits.append(tag)
                        else:
                            assert r['answer']==row['answers'][i-1][b]
                            assert abs(ktok-row['costs'][i-1][b])<1e-10
                            block[s][i,b]=tag
                assert abs(actual-row['charge'])<1e-10
                spending[k] += actual
                assert spending[k]<=CAP+1e-9
            for i,b in batch_rng(w,t,2).permutation([(i,b) for i in range(2) for b in range(B)]):
                expected_order.extend(block[s][i+1,b] for s in sorted(block))
        expected_order.extend(audits)
    assert expected_order==list(meters)
    assert abs(sum(spending.values())-lock['charge'])<1e-8
    summary = []
    for (i,a),group in sorted(by_group.items()):
        ok = [r for r in group if r['usd'] is not None]
        summary.append(dict(model=MODELS[i],setting=a,calls=len(group),metered=len(ok),
                            valid=sum(r['answer']>=0 for r in group),
                            length=sum(r['finish']=='length' for r in group),
                            mean_input=np.mean([r['input'] for r in ok]) if ok else None,
                            mean_output=np.mean([r['output'] for r in ok]) if ok else None,
                            usd=sum(r['usd'] for r in ok)))
    assert abs(sum(g['usd'] for g in summary)-lock['metered'])<1e-8
    with (dest/'live_meter.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print('Verified', len(ledger), 'provider records,',len(rows),'scheduled batches,',
          len(stopped),'budget stops, billed',lock['metered'],'booked',lock['charge'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=[42],default=42)
    parser.add_argument('--data',type=Path,required=True,help='Frozen assignments directory or exported study')
    parser.add_argument('--source',type=Path,help='Raw collection directory. Omit for offline replay.')
    parser.add_argument('--out',type=Path,default=os.getenv('SIMIS_RUN_DIR'))
    args = parser.parse_args()
    if not __debug__ or sys.version_info[:2]!=(3,11):
        raise RuntimeError('Use Python 3.11 without -O')
    args.out.mkdir(exist_ok=True,parents=True)
    data = args.data
    if args.source:
        prepare(args.data,args.source,args.out)
        data = args.out
    verify_billing(data,args.out)
    if args.source:
        # Keep keys separate until all provider, schedule, decision and payment checks pass.
        assert sha(args.data/'evaluation_labels.json')==load(data/'selection_manifest.json')['evaluation_file_sha256']
        (data/'evaluation_labels.json').write_bytes((args.data/'evaluation_labels.json').read_bytes())
    print('No API access required;',platform.python_version(),np.__version__)


if __name__=='__main__':
    main()
