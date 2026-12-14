"""Enumerate all settings conditional on three conventions and test joint deviations."""
import csv
import json
from itertools import product, combinations
import numpy as np
from .game import aware, Game, SIZES, EYE, predictions, reports


def write_csv(out, name, rows):
    with (out / (name+'.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def expand(per_agent):
    return np.repeat(per_agent, SIZES, axis=0)


def weights(subjects):
    rng = np.random.default_rng(42)
    w = np.zeros((2000,len(subjects)),dtype=float)
    for s in sorted(set(subjects)):
        idx, = np.where(np.array(subjects)==s)
        assert len(idx)==13
        w[:,idx] = rng.multinomial(len(idx), np.full(len(idx),1/len(idx)),len(w))
    return np.vstack([np.ones(len(subjects)),w])


def deviations(test, a, maps, r, w):
    # All coefficients (20 settings x 10 signals x 10 reports) across stratified resamples.
    # Row zero uses the original observations. Compute sample covariance by generation.
    n = w.shape[1]
    own = EYE[np.concatenate(test[0])]
    other = EYE[reports(test,a,maps)]
    other = expand((other.sum(0)-other)/5)
    chosen = np.cumsum([0]+list(SIZES[:-1])) + a
    def avg(v):
        return w @ np.concatenate(v).mean(1).T / n
    hi,lo = avg(test[1]),avg(test[2])
    same = np.arange(len(own)) == expand(chosen)
    cost = hi - hi[:,expand(chosen)]
    optimistic = np.where(same,0,lo - hi[:,expand(chosen)])
    mat = np.zeros((len(w),20,10,10))
    for g in range(2):
        def total(x):
            return (w @ np.moveaxis(x,1,0).reshape(n,-1)).reshape(len(w),20,-1)
        l = own[:,g]
        h = other[:,g]
        xy = total(l[:,:,:,None]*h[:,:,None,:]).reshape(mat.shape)
        mat += (xy - total(l)[:,:,:,None]*total(h)[:,:,None,:]/n)/(2*(n-1))
    # For any row matrix T, maximize alternative score minus incumbent over
    # maps including withholding. This also applies to signed differences.
    def gain(T,dc):
        inc = np.einsum('bizk,izk->bi', T[:,chosen], EYE[maps])
        return (np.maximum(T.max(-1),0).sum(-1)-inc[:,expand(np.arange(6))]-dc/r).max(1)
    point = gain(mat[:1],cost[:1])[0]*r
    upper = gain(mat[:1],optimistic[:1])[0]*r
    # max of estimate minus resample, including alternative maps, settings, agents.
    error = gain(mat[:1]-mat[1:],optimistic[:1]-optimistic[1:])
    return max(0,point),max(0,upper),np.maximum(0,error)


def richer(cal,test,a,maps,r):
    # Split each input row into three private cost bins, cut per setting on calibration.
    # Missing meters use the same upper proxy as the costs in Game.
    changes = []
    for i, size in enumerate(SIZES):
        def coef(bank):
            peers = np.delete(EYE[reports(bank,a,maps)], i, axis=0).mean(0)
            peers -= peers.mean(1,keepdims=True)
            z = bank[0][i]
            q = np.quantile(cal[1][i],[1/3,2/3],axis=(1,2))
            b = (bank[1][i][None] > q[:,:,None,None]).sum(0)
            h = np.where(z>=0,3*z+b,-1)
            raw = np.vstack([np.eye(30),np.zeros(30)])[h]
            return np.einsum('agtx,gty->axy',raw,peers)/(2*(peers.shape[1]-1))
        M,T=coef(cal),coef(test)
        c,d=[s[1][i].mean((1,2)) for s in (cal,test)]
        policy=np.where(M.max(2)>0,M.argmax(2),-1)
        choice=int((r*np.maximum(M.max(2),0).sum(1)-c).argmax())
        old = r*(T[a[i]]*EYE[np.repeat(maps[i],3)]).sum()-d[a[i]]
        new = r*(T[choice]*EYE[policy[choice]]).sum()-d[choice]
        oracle = (r*np.maximum(T.max(2),0).sum(1)-d).max()
        changes.append((new-old,oracle-old))
    return np.array(changes).max(0)


def run(cal,test,y,out,data):
    I = np.arange(10)
    games = [Game(b) for b in (cal,test)]
    g,t = games
    choices = np.array(list(product(*(range(k) for k in SIZES))))
    assert choices.shape==(960,6)
    idx = choices + g.starts[:-1]
    costs = np.concatenate(g.costs)[idx].sum(1)
    w = weights(data['confirmation']['subject'])
    rows, selected, errs = [], [], []
    for name,F in [('identity',I),('pairs',2*(I//2)),('two',5*(I//5))]:
        maps = np.tile(F,(6,1))
        q = np.einsum('azbw,zc,wc->ab',g.cov,EYE[F],EYE[F],optimize=True)
        pair = sum(q[idx[:,i],idx[:,j]] for i,j in combinations(range(6),2))/5
        for r in [8,32,128]:
            v = r*pair-costs
            best = int(v.argmax())
            gaps = np.array([g.gaps(a,maps,r).max() for a in choices])
            for j,a in enumerate(choices):
                rows.append(dict(rule=name,r=r,settings=''.join(map(str,a)),phi=v[j],
                                 calibration_gain=gaps[j],selected=int(j==best)))
            a = choices[best]
            assert abs(pair[best]-g.scores(a,maps).sum()/2)<1e-10
            point,upper,err = deviations(test,a,maps,r,w)
            errs.append(err)
            assert abs(point-t.gaps(a,maps,r).max())<1e-10
            fit_rich,oracle_rich = richer(cal,test,a,maps,r)
            assert oracle_rich>=point-1e-10
            acc = lambda B: (predictions(test,a,B)==y).mean(0)
            current = acc(maps)
            alt = acc(np.tile(I,(6,1)))
            lo,hi=np.quantile(w[1:]@(alt-current)/len(y),[.025,.975])
            selected.append(dict(rule=name,r=r,settings=''.join(map(str,a)),
                   equilibria_cal=int((gaps<1e-10).sum()),phi=v[best],cal_gain=gaps[best],
                   score=t.scores(a,maps).mean(),ktok=np.concatenate(t.costs)[g.starts[:-1]+a].sum(),
                   test_gain=point,meter_upper=upper,rich_fitted=fit_rich,rich_test=oracle_rich,
                   aware=aware(test,y,a,maps),aware_control=aware(test,y,a,np.tile(I,(6,1))),accuracy=current.mean(),unchanged=alt.mean(),loss=(alt-current).mean(),
                   loss_lo=lo,loss_hi=hi))
    crit = np.quantile(np.max(errs,axis=0),.95)
    for row in selected:
        row['joint_upper']=row['meter_upper']+crit*row['r']
    write_csv(out,'all_profiles',rows)
    write_csv(out,'selected',selected)
    stats=dict(critical=crit, draws=len(w)-1, unit='question within subject',seed=42)
    for label,b in [('calibration',cal),('confirmation',test)]:
        stats[label] = dict(missing_answer=int((np.concatenate(b[0])<0).sum()),
                            uncertain_usage=int((np.concatenate(b[1])>np.concatenate(b[2])).sum()))
    (out/'bootstrap.json').write_text(json.dumps(stats,indent=2)+'\n')
