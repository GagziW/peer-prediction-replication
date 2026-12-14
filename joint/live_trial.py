"""Prospective trial supervisor. The MCP client submits only the requests issued here."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import time
import numpy as np
from .controller import ARMS, SEED, decide, check, settle, selfcheck

TASK_SHA = "aa69cb13c8269dbb26210cbcf0e0d491e30675d106d1fade16408c7cb71a737f"
N, T, B, CAP, MAXOUT = 8, 8, 4, .15, 512
MODELS = ("zai-org/GLM-5.3","kimi-k2.6","kimi-k3")
PRICE = ((.77,2.42),(.95,4.),(3.,15.))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,sort_keys=True,separators=(',',':'))+"\n")
    tmp.rename(path)


def load(path):
    return json.loads(path.read_text())


def batch_rng(w,t,tag):
    return np.random.default_rng([SEED,885,tag,w,t])


def order(task, model, action, slot):
    tag = f"w{task['workload']}t{task['round']}s{slot}i{model}q{task['slot']}"
    n = len(task['prompt'].encode('utf-8')) + 1024
    pi,po = PRICE[model]
    return dict(tag=tag,ix=task['index'],mi=model,a=action,n=n,limit=(pi*n+po*MAXOUT)/1e6,
                ph=hashlib.sha256(task['prompt'].encode('utf-8')).hexdigest())


def validate(job, result):
    assert job['tag']==result['tag'] and job['ph']==result['ph']
    assert (job['mi'],job['a'])==(result['mi'],result['a'])
    assert -1<=result['answer']<=9
    if result['model'] and result['model']!=MODELS[job['mi']]:
        raise ValueError("Unexpected provider model")
    if result['answer']>=0:
        assert result['status']=='COMPLETED' and result['finish']=='stop'
    fee = result['usd']
    if fee is None:
        return job['limit'], (job['n']+MAXOUT)/1000
    assert 0<=fee<=job['limit']+1e-10
    assert 0<=result['input']<=job['n'] and 0<=result['output']<=MAXOUT
    return fee, (result['input']+result['output'])/1000


class Bridge:
    def __init__(self,out,replay=None):
        self.out = out
        self.replay = replay
        self.requests = []
        self.spent = 0.
        self.ids = set()

    def batch(self,key,orders):
        send = self.out/(key+'.orders.json')
        write(send,orders)
        missing = 0
        if not orders:
            return {}
        src = (self.replay or self.out)/(key+'.answers.json')
        if self.replay and not src.exists():
            raise FileNotFoundError(src)
        since = time.monotonic()
        while not src.exists():
            if time.monotonic()-since>6*3600:
                raise TimeoutError("No matching receipts. Resume from persisted orders.")
            time.sleep(.25)
        rows = load(src)
        by_tag = {r['tag']:r for r in rows}
        assert len(rows)==len(by_tag)==len(orders)
        returned = {}
        for j in orders:
            r = by_tag[j['tag']]
            c,k = validate(j,r)
            missing += int(r['usd'] is None)
            if r.get('job'):
                assert r['job'] not in self.ids
                self.ids.add(r['job'])
            self.spent += c
            returned[j['tag']] = (r['answer'],k,c)
            self.requests.append(dict(order=j,result=r))
        assert self.spent<=N*len(ARMS)*CAP+1e-9
        if missing>=max(8,len(rows)//2):
            raise RuntimeError("Too many unmetered calls. Preserve the partial trial.")
        print(key, len(rows), 'receipts;', missing, 'unmetered; cumulative charge',round(self.spent,6),flush=True)
        return returned


def simulate(tasks,bridge):
    rows = []
    histories = {(w,arm):[] for w in range(N) for arm in ARMS}
    spent = {k:0. for k in histories}
    stopped = set()
    slots = [batch_rng(w,0,1).permutation(list(ARMS)).tolist() for w in range(N)]
    write(bridge.out/'slots.json',slots)
    for t in range(T):
        key = f"{t:02d}"
        orders = []
        state = {}
        plans = []
        for w in range(N):
            questions = tasks[(w*T+t)*B:(w*T+t+1)*B]
            assert [(q["workload"],q["round"],q["slot"]) for q in questions]==[(w,t,i) for i in range(B)]
            block = {}
            for slot,arm in enumerate(slots[w]):
                k = w,arm
                row = dict(workload=w,round_index=t,slot=slot,arm=arm,
                           hashes=[q['hash'] for q in questions],charge=0.,served=False)
                rows.append(row)
                if k in stopped:
                    continue
                d = decide(w,arm,histories[k])
                requests = [[order(q,i+1,d['actions'][i],slot) for q in questions] for i in range(2)]
                possible = [] if arm=="minimum" else [order(q,0,0,slot) for q in questions]
                reserve = sum(x['limit'] for x in requests[0]+requests[1]+possible)
                row.update(decision=d,reserve=reserve)
                plans.append(dict(workload=w,slot=slot,arm=arm,decision=d,reserve=reserve,prior=spent[k]))
                if spent[k]+reserve>CAP+1e-12:
                    stopped.add(k)
                    continue
                state[k] = (row,requests,possible)
                block[slot] = requests
            for i,b in batch_rng(w,t,2).permutation([(i,b) for i in range(2) for b in range(B)]):
                for slot in range(4):
                    if slot in block:
                        orders.append(block[slot][i][b])
        write(bridge.out/(key+'.committed.json'),plans)
        votes = bridge.batch(key+'v',orders)
        # Freeze the decoded local reports before revealing the check.
        references,locked = [],[]
        for (w,arm),(row,requests,possible) in state.items():
            raw = [[votes[j['tag']] for j in req] for req in requests]
            row.update(answers=[[x[0] for x in r] for r in raw],
                       costs=[[x[1] for x in r] for r in raw],charge=sum(x[2] for r in raw for x in r))
            report = submit(w,arm,t,row['decision'],row['answers'])
            locked.append(dict(workload=w,arm=arm,reports=report))
        write(bridge.out/(key+'.submitted.json'),locked)
        for (w,arm),(row,requests,possible) in state.items():
            if possible and check(w,t):
                references.extend(possible)
        refs = bridge.batch(key+'r',references)
        for ((w,arm),(row,requests,possible)),lock in zip(state.items(),locked):
            ref = None
            if possible and check(w,t):
                ref = [refs[j['tag']][0] for j in possible]
                row['charge'] += sum(refs[j['tag']][2] for j in possible)
            record = settle(w,arm,t,row['decision'],row['answers'],row['costs'],ref)
            assert record['reports']==lock['reports']
            row.update(record=record,ref=ref,served=True)
            histories[w,arm].append(record)
            spent[w,arm] += row['charge']
            assert spent[w,arm]<=CAP+1e-9
        write(bridge.out/(key+'.settled.json'),rows[-N*4:])
    assert abs(sum(spent.values())-bridge.spent)<1e-8
    return rows


def submit(w,arm,t,decision,answers):
    """The deterministic reporting operation has no access to the check or reference."""
    z = np.asarray(answers)
    keys = np.broadcast_to(np.arange(10),(2,B,10))
    if arm=='private':
        keys = np.random.default_rng([SEED,3,w,t]).permuted(keys,axis=-1)
    inv = keys.argsort(-1)
    result = np.full((2,B),-1)
    for i in range(2):
        for b in range(B):
            if z[i,b]>=0:
                local = keys[i,b,z[i,b]]
                send = decision['maps'][i][local]
                if send>=0:
                    result[i,b] = inv[i,b,send]
    return result.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks',type=Path,required=True)
    parser.add_argument('--seed',type=int,choices=[42],default=42)
    parser.add_argument('--out',type=Path,default=os.getenv('SIMIS_RUN_DIR'))
    parser.add_argument('--replay',type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    assert __debug__ and sha(args.tasks)==TASK_SHA
    selfcheck()
    tasks = load(args.tasks)
    assert len(set(q['hash'] for q in tasks))==len(tasks)==T*N*B
    assert all(i==q['index'] and 'gold' not in q and 'answer' not in q for i,q in enumerate(tasks))
    out = args.out
    write(out/'protocol.json',dict(seed=42,python=platform.python_version(),numpy=np.__version__,
          source=os.getenv('SIMIS_REVISION'),tasks_sha256=TASK_SHA,models=MODELS,prices=PRICE,
          workloads=N,rounds=T,batch=B,cap=CAP,output_tokens=MAXOUT,reference_probability=.2))
    bridge = Bridge(out,args.replay)
    rows = simulate(tasks,bridge)
    write(out/'trial.json',rows)
    write(out/'receipts.json',bridge.requests)
    write(out/'frozen.json',dict(trial=sha(out/'trial.json'),receipts=sha(out/'receipts.json'),
        calls=len(bridge.requests),charge=bridge.spent,metered=sum(x['result']['usd'] or 0 for x in bridge.requests)))
    print('Trial locked before evaluation',load(out/'frozen.json'))


if __name__=='__main__':
    main()
