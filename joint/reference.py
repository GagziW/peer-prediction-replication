"""Independent fixed-reference test. No ground truth or live requests."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import numpy as np
from .game import EYE, Game, read, unpack, HASHES
from .profiles import weights, write_csv
from .thresholds import components, criterion


def band(g, raw, w):
    """Simultaneous centered-score band over all 183 pairs of distinct models."""
    m, d = w.shape[1], len(raw)
    assert raw.shape == (21, 2, 182) and m == 182
    H = np.zeros((len(w), d, d))
    for block in raw.transpose(1, 2, 0):
        v = EYE[block]
        v -= v.mean(-1, keepdims=True)
        s = (w @ v.reshape(m, -1)).reshape(len(w), d, 10)
        pair = v @ v.transpose(0, 2, 1)
        H += ((w @ pair.reshape(m, -1)).reshape(H.shape)
              - s @ s.transpose(0, 2, 1)/m)/(2*(m-1))
    owners = np.repeat(np.arange(g.n), np.diff(g.starts))
    mask = np.triu(owners[:,None] != owners[None,:],1)
    assert mask.sum() == 183
    np.testing.assert_allclose(H[0], np.einsum('azbz->ab',g.cov)
                               - g.cov.sum(axis=(1,3))/10, atol=1e-12)
    radius = np.quantile(np.abs((H[1:]-H[0])[:,mask]).max(axis=1),.95)
    lo, hi = H[0]-radius, H[0]+radius
    B = lo[:-1,-1]
    C = np.zeros_like(B)
    for k in range(6):
        sl = slice(g.starts[k],g.starts[k+1])
        C += (owners[:-1]!=k)*np.maximum(-lo[:-1,sl],hi[:-1,sl]/9).max(axis=1)/5
    upper = float((C/(B+C)).max()) if min(B)>0 else None
    return dict(pairs=int(mask.sum()),radius=float(radius),upper=upper,
                lower_20=float((.2*B-.8*C).min()),draws=len(w)-1)


def completion_bound(bank, z, private):
    """Post hoc worst-case completion of missing reference labels, never using keys."""
    # The reference observation is shared by both generations. For any one
    # focal action its centered score is linear in that observation.
    X = EYE[np.concatenate(bank[0][:-1])].mean(axis=1)
    X -= X.mean(axis=2,keepdims=True)
    coef = (X-X.mean(axis=1,keepdims=True))/(len(z)-1)
    B = np.einsum('atd,td->a',coef,EYE[z])
    np.testing.assert_allclose(B,private[:,3],atol=1e-12)
    miss = z<0
    worst = B+coef[:,miss].min(axis=-1).sum(axis=1)
    # Construct and rescore each attaining completion independently.
    for a,low in enumerate(worst):
        alt = z.copy()
        alt[miss] = coef[a,miss].argmin(axis=1)
        checked = [list(seq) for seq in bank]
        checked[0][-1] = np.broadcast_to(alt,(1,2,len(z))).copy()
        g = Game(checked)
        block = g.cov[a,:,-1,:]
        np.testing.assert_allclose(np.trace(block)-block.sum()/10,low,atol=1e-12)
    p = private.copy()
    p[:,3] = worst
    critical,k = criterion(p)
    return dict(worst_coded_threshold=critical,
                min_slope_20=float((.2*worst-.8*p[:,4]).min()),
                min_slope_equal=float((worst/6-5*p[:,4]/6).min()),
                limiting_agent=int(p[k,0]),setting=int(p[k,1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=[42],default=42)
    parser.add_argument('--data',type=Path,default=Path(os.getenv('SIMIS_DATA_DIR','data'))/'swarm-iclr-20260925')
    parser.add_argument('--out',type=Path,default=os.getenv('SIMIS_RUN_DIR'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    data = read(args.data,'bank')
    source = (args.data/'glm_reference.json').read_bytes()
    rows = json.loads(source)
    assert [r['i'] for r in rows]==list(range(182))
    assert [r['topic'] for r in rows]==data['confirmation']['subject']
    for key in ('prompt_hash','task_hash','item'):
        assert len({r[key] for r in rows})==182
    assert all(-1<=r['answer']<=9 and (r['answer']==-1 or
               (r['status']=='COMPLETED' and r['model']=='zai-org/GLM-5.3')) for r in rows)
    metered = [r for r in rows if r['usd'] is not None]
    assert all(0<=r['usd']<=r['reserve'] and 0<=r['output']<=128 for r in metered)
    assert sum(r['reserve'] for r in rows)<.35
    bank = unpack(data,'confirmation')
    z = np.array([r['answer'] for r in rows])
    # One shared observed reference per question. Never double the sample size.
    def twice(v):
        return np.broadcast_to(v,(1,2,182)).copy()
    bank[0].append(twice(z))
    for b in (1,2):
        cost = [(r['input']+r['output'])/1000 if r['usd'] is not None else
                ((r['nbytes']+1152)/1000 if b==1 else 0) for r in rows]
        bank[b].append(twice(cost))
    g = Game(bank)
    plain, private = components(g.cov,g.starts,6)
    assert len(plain)==200 and len(private)==20
    limits = band(g,np.concatenate(bank[0]),weights(data['confirmation']['subject']))
    sensitivity = completion_bound(bank,z,private)
    results = []
    for name,p in [('original',plain),('private',private)]:
        alpha,k = criterion(p)
        i,a,x,B,C = p[k]
        def margin(q):
            return float((q*p[:,3]-(1-q)*p[:,4]).min())
        results.append(dict(design=name,critical=alpha,agent=data['models'][int(i)],
                       setting=int(a),signal=int(x),B=B,C=C,nonpositive=int((p[:,3]<=1e-12).sum()),
                       equal=margin(1/6),margin_20=margin(.2),margin_80=margin(.8),margin_100=margin(1),
                       upper=limits['upper'] if name=='private' else None))
    write_csv(args.out,'reference_thresholds',results)
    meta = dict(seed=42,provider='Runpod public GLM-5.3',dataset=data['revision'],
                bank_sha256=HASHES['bank'],input_sha256=hashlib.sha256(source).hexdigest(),
                python=platform.python_version(),numpy=np.__version__,attempts=len(rows),
                valid=int((z>=0).sum()),metered=len(metered),sum_usd=sum(r['usd'] for r in metered),
                input_tokens=sum(r['input'] for r in metered),output_tokens=sum(r['output'] for r in metered),
                conservative_usd=sum(r['usd'] if r['usd'] is not None else r['reserve'] for r in rows),
                length_stops=sum(r['finish']=='length' for r in rows),
                post_hoc_completion=sensitivity,private_band=limits)
    (args.out/'reference_audit.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(results,meta)


if __name__ == '__main__':
    main()
