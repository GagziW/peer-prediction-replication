"""Archived GPQA sensitivity only. No network, no prompts, no labels in fitting."""
import argparse
import hashlib
import io
import json
import os
import platform
from itertools import product, combinations
from pathlib import Path
from zipfile import ZipFile
import numpy as np

SHA = "16bcdda3a3cf9b4f724cd5b282eeaaf016fc19ebdd6ace46feb30dd7d280cb87"
PREFIX = "AAAI27_code_data_supplement/data/cache/tau_gpqa/"
SEED = 42
I = np.arange(4)
E = np.vstack((np.eye(4), np.zeros(4)))
MAPS = np.array(list(product([0,1,2,3,-1], repeat=4)))
RULES = {"identity": I, "pairs": 2*(I//2)}


def read_archive(path):
    import pandas as pd
    import pyarrow
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected GPQA archive checksum")
    with ZipFile(path) as z:
        names = sorted(f for f in z.namelist() if f.startswith(PREFIX) and f.endswith('.parquet'))
        assert len(names) == 10
        columns = ['item_id','tau_idx','letter','total_tokens','L']
        data = [pd.read_parquet(io.BytesIO(z.read(f)), columns=columns) for f in names]
    common = set.intersection(*(set(df.item_id) for df in data))
    assert len(common) == 150
    # Match the historical split before checking availability of alternative settings.
    order = sorted(common, key=lambda x: hashlib.sha256(f'{SEED}:{x}'.encode()).digest())
    assert order[:3] == ['gpqa-35','gpqa-46','gpqa-12']
    available = common.copy()
    rows, sizes = [], []
    for df in data:
        assert (df.L == 4).all()
        groups = list(df.groupby('tau_idx', sort=True))
        assert len(groups) >= 2
        sizes.append(len(groups))
        for _, group in groups:
            a = group.set_index('item_id')
            assert a.index.is_unique
            available &= set(a.index[np.isfinite(a.total_tokens) & (a.total_tokens > 0)])
            rows.append(a)
    ids = [x for x in order if x in available]
    cut = sum(x in available for x in order[:75])
    assert min(cut, len(ids)-cut) >= 30, "Insufficient matched GPQA assignments"
    z = np.stack([a.loc[ids].letter.fillna(-1).to_numpy(int) for a in rows])
    c = np.stack([a.loc[ids].total_tokens.to_numpy(float)/1000 for a in rows])
    # Delay even reading the separate evaluator column until after all policy fitting.
    def evaluator():
        targets = ids[cut:]
        with ZipFile(path) as archive:
            y = None
            for name in names:
                d = pd.read_parquet(io.BytesIO(archive.read(name)), columns=['item_id','answer'])
                lab = d.loc[d.item_id.isin(targets)].drop_duplicates().set_index('item_id')
                assert lab.index.is_unique
                labels = lab.loc[targets].answer.to_numpy(int)
                if y is None:
                    y = labels
                np.testing.assert_array_equal(y, labels)
        return y
    provenance = dict(models=[Path(n).stem for n in names], pandas=pd.__version__, pyarrow=pyarrow.__version__)
    return z, c, np.asarray(sizes), cut, evaluator, provenance


def read_numeric(folder):
    with np.load(folder/'gpqa_actions.npz', allow_pickle=False) as b:
        z, c, sizes, cut = b['z'], b['c'], b['sizes'], int(b['cut'])
    def evaluator():
        return np.load(folder/'gpqa_evaluation.npy', allow_pickle=False)
    return z,c,sizes,cut,evaluator,dict(numeric_input=True)


def fit(z,c,sizes):
    """Select profiles holding the map fixed. Enumerate maps for every unilateral BR."""
    starts = np.cumsum([0]+sizes.tolist())
    n, m = len(sizes), z.shape[1]
    actions = np.array(list(product(*(range(k) for k in sizes)))) + starts[:-1]
    costs = c.mean(axis=1)
    expense = costs[actions].sum(axis=1)
    rows = []
    for name,g in RULES.items():
        reports = E[np.append(g,-1)[z]]
        centered = reports - reports.mean(axis=1, keepdims=True)
        pair = np.einsum('atb,ctb->ac',centered,centered)/(m-1)
        social = sum(pair[actions[:,i],actions[:,j]] for i,j in combinations(range(n),2))/(n-1)
        for r in (8,32,128):
            a = actions[(r*social-expense).argmax()].copy()
            D, _, best, score = gaps(z,c,sizes,a,g,r)
            assert abs(score.mean()/2*n - social[(r*social-expense).argmax()]) < 1e-10
            rows.append((name,r,a,D,best))
    return rows, len(actions)


def gaps(z,c,sizes,a,g,r,frozen=None):
    """Return max oracle gain and greatest out-of-sample gain of frozen deviations."""
    n,m = len(a),z.shape[1]
    starts = np.cumsum([0]+sizes.tolist())
    peers = E[np.append(g,-1)[z[a]]]
    costs = c.mean(axis=1)
    opt, fixed, best, scores = [], [], [], []
    for i in range(n):
        idx = np.arange(starts[i],starts[i+1])
        other = (peers.sum(0)-peers[i])/(n-1)
        M = np.einsum('atz,tb->azb', E[z[idx]],other-other.mean(0))/(m-1)
        gains = np.einsum('azb,fzb->af',M,E[MAPS],optimize=True)*r-costs[idx,None]
        # Verify the rowwise optimizer against the explicit 625-map enumeration.
        analytic = r*np.maximum(0,M.max(axis=2)).sum(axis=1)-costs[idx]
        np.testing.assert_allclose(analytic,gains.max(axis=1),rtol=0,atol=1e-10)
        incumbent_score = (M[a[i]-starts[i]]*E[g]).sum()
        scores.append(incumbent_score)
        base = r*incumbent_score-costs[a[i]]
        val = gains.max()
        # Prefer the incumbent on utility ties, then the earliest setting and map.
        old = (int(a[i]-starts[i]), int(np.flatnonzero(np.all(MAPS==g, axis=1))[0]))
        best.append(old if val-base <= 1e-10 else np.unravel_index(gains.argmax(),gains.shape))
        opt.append(val-base)
        if frozen is not None:
            fixed.append(gains[frozen[i]]-base)
    return float(max(0,max(opt))), float(max(fixed)) if fixed else None, best, np.array(scores)


def assess(z,c,sizes,rows):
    result = []
    for name,r,a,cal,best in rows:
        g = RULES[name]
        oracle, fitted, _, q = gaps(z,c,sizes,a,g,r,best)
        assert fitted <= oracle+1e-9
        result.append(dict(rule=name,r=r,settings=(a-np.cumsum([0]+sizes.tolist())[:-1]).tolist(),
                           cal_gain=cal, test_gain=oracle, max_fitted_gain=fitted,
                           score=float(q.mean()),ktok=float(c[a].mean(axis=1).sum()),
                           validity=float((z[a]>=0).mean())))
    return result


def accuracy(z,y,rows,result):
    assert y.shape == (z.shape[1],) and np.all((0 <= y) & (y < 4))
    boot = np.random.default_rng(SEED).integers(0,len(y),(2000,len(y)))
    for (name,_,a,_,_), row in zip(rows,result):
        def correct(g):
            votes = E[np.append(g,-1)[z[a]]].sum(0)
            return ((votes.sum(1) > 0) & (votes.argmax(1) == y)).astype(float)
        base, current = correct(I), correct(RULES[name])
        diff = base-current
        lo,hi = np.quantile(diff[boot].mean(axis=1),[.025,.975])
        row.update(accuracy=float(current.mean()), unchanged=float(base.mean()),
                   loss=float(diff.mean()),loss_lo=float(lo),loss_hi=float(hi))


def reference_thresholds(z,sizes):
    """Same centered comparison as the six-agent test. No label keys or costs."""
    from .thresholds import criterion, components
    raw=E[z].transpose(0,2,1).reshape(len(z)*4,-1)
    cov=np.cov(raw).reshape(len(z),4,len(z),4)
    starts=np.cumsum([0]+sizes.tolist())
    result=[]
    alpha=1/(len(sizes)-1)
    for j in range(len(sizes)):
        plain,code=components(cov, starts, j)
        pc,_=criterion(plain)
        cc,_=criterion(code)
        assert pc is None or (cc is not None and cc<=pc+1e-10)
        result.append(dict(anchor=j,original=pc,private=cc,
                        original_bad_rows=int((plain[:,3]<=1e-12).sum()),
                        private_nonpositive=int((code[:,3]<=1e-12).sum()),
                        private_uniform_margin=float((alpha*code[:,3]-(1-alpha)*code[:,4]).min())))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive',type=Path)
    source.add_argument('--data',type=Path)
    parser.add_argument('--export',type=Path,help='Optional local private numeric cache directory')
    parser.add_argument('--out',type=Path,default=os.getenv('SIMIS_RUN_DIR'))
    args = parser.parse_args()
    if args.out is None:
        parser.error('Supply --out or SIMIS_RUN_DIR')
    z,c,sizes,cut,evaluator,meta = (read_archive(args.archive) if args.archive else read_numeric(args.data))
    assert len(sizes)==10 and np.all(sizes>=2) and sizes.sum()==z.shape[0]
    assert c.shape==z.shape and np.all(np.isfinite(c)) and np.all(c>0)
    assert np.all((z>=-1)&(z<4)) and min(cut,z.shape[1]-cut)>=30
    rows,count = fit(z[:,:cut],c[:,:cut],sizes)
    result = assess(z[:,cut:],c[:,cut:],sizes,rows)
    meta["weights_calibration"]=reference_thresholds(z[:,:cut],sizes)
    meta["weights_evaluation"]=reference_thresholds(z[:,cut:],sizes)
    y = evaluator()
    accuracy(z[:,cut:],y,rows,result)
    meta.update(seed=SEED,version='GPQA main, July 2026 archive',archive_sha256=SHA,
                revision=os.getenv('SIMIS_REVISION'),api_calls=0,python=platform.python_version(),
                numpy=np.__version__,sizes=sizes.tolist(),n_profiles=count,split=[cut,len(y)],
                n_invalid=int((z<0).sum()),n_attempts=int(z.size),results=result)
    args.out.mkdir(exist_ok=True,parents=True)
    content = json.dumps(meta,indent=2,allow_nan=False)
    (args.out/'gpqa.json').write_text(content+'\n')
    print(content)
    if args.export:
        args.export.mkdir(mode=0o700,parents=True,exist_ok=True)
        np.savez_compressed(args.export/'gpqa_actions.npz',z=z,c=c,sizes=sizes,cut=cut)
        np.save(args.export/'gpqa_evaluation.npy',y,allow_pickle=False)


if __name__ == '__main__':
    main()
