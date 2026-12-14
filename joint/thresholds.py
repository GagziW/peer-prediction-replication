"""Exact worst-case reference weights in the empirical centered reporting game."""
import json
from itertools import product
import numpy as np
from .game import EYE, Game
from .profiles import weights, write_csv
from .anchor import margins


def components(cov, starts, j):
    """Return original row contrasts (per signal) and private-code slopes."""
    n = len(starts)-1
    L = cov.shape[1]
    h = np.einsum('azbz->ab',cov)-cov.sum(axis=(1,3))/L
    plain, coded = [], []
    for i in range(n):
        if i==j:
            continue
        for a in range(starts[i],starts[i+1]):
            S = cov[a,:,starts[j],:].copy()
            diagonal = S.diagonal().copy()
            np.fill_diagonal(S,-np.inf)
            B = diagonal-S.max(1)
            C = np.zeros(L)
            hC = 0.
            for k in range(n):
                if k in (i,j):
                    continue
                sl = slice(starts[k],starts[k+1])
                C += np.abs(cov[a,:,sl,:]).sum(2).max(1)/(n-2)
                hk = h[a,sl]
                hC += np.maximum(-hk,hk/(L-1)).max()/(n-2)
            plain.extend((i,a-starts[i],z,B[z],C[z]) for z in range(L))
            coded.append((i,a-starts[i],-1,h[a,starts[j]],hC))
    return np.array(plain),np.array(coded)


def criterion(p):
    B,C = p[:,3],p[:,4]
    if min(B)<=1e-12:
        return None,int(B.argmin())
    a = C/(B+C)
    k = int(a.argmax())
    assert abs(np.min(a[k]*B-(1-a[k])*C))<1e-11
    return float(a[k]),k


def private_bound(test, w):
    # For every fixed configuration let m denote its score slope.
    # Uniform lower confidence band via bootstrap maximum (m* - mhat).
    # By linearity this is minus the worst slope on hhat - h*.
    inputs = EYE[np.concatenate(test[0])]
    h = 0
    m = w.shape[1]
    for v in inputs.transpose(1,2,0,3):
        v = v - v.mean(-1, keepdims=True)
        cross = v @ v.transpose(0,2,1)
        total = (w @ v.reshape(m,-1)).reshape(len(w),20,10)
        h += ((w @ cross.reshape(m,-1)).reshape(len(w),20,20)
              - total @ total.transpose(0,2,1)/m)/(2*(m-1))
    # Evaluate the maximum directly for each anchor and focal action.
    diff = h[1:]-h[0]
    starts = Game(test).starts
    n = len(starts)-1
    maxima = []
    for j in range(n):
        g = diff[:,:,starts[j]].copy()
        for k in range(n):
            if k==j:
                continue
            sl = slice(starts[k],starts[k+1])
            block = diff[:,:,sl]
            term = np.maximum(block,-block/9).max(2)
            term[:,sl] = 0.
            g += term
        g[:,starts[j]:starts[j+1]] = -np.inf
        maxima.append(g.max(1)/(n-1))
    direct = float(np.quantile(np.max(maxima,axis=0),.95))
    agent = np.repeat(np.arange(n),np.diff(starts))
    mask = np.triu(agent[:,None]!=agent[None,:],1)
    radius = float(np.quantile(np.abs(diff[:,mask]).max(1),.95))
    lower = h[0]-radius
    upper = h[0]+radius
    # Propagate the entire simultaneous set through B and C, including both signs.
    risk = {}
    for j in range(n):
        low_B = lower[:,starts[j]]
        high_C = np.zeros(len(agent))
        for k in range(n):
            if k==j:
                continue
            sl = slice(starts[k],starts[k+1])
            high_C += (agent!=k)*np.maximum(-lower[:,sl], upper[:,sl]/9).max(1)/(n-2)
        idx = agent!=j
        if np.any(low_B[idx]<=0):
            limit = None
        else:
            limit = (high_C[idx]/(low_B[idx]+high_C[idx])).max()
        risk[j] = dict(private_upper_weight=limit,
                       joint_pair_lower_20=(.2*low_B[idx]-.8*high_C[idx]).min())
    return direct,risk,dict(joint_pair_radius=radius,n_pairs=int(mask.sum()),
                            min_pair_lower=float(lower[mask].min()))


def verify():
    # Exhaustive independent check with missing inputs and withholding, L=3.
    rng = np.random.default_rng(42)
    L = 3
    x = rng.integers(-1,L,(5,39))
    E = np.vstack([np.eye(L),np.zeros(L)])
    raw = E[x].transpose(0,2,1).reshape(5*L,-1)
    cov = np.cov(raw).reshape(5,L,5,L)
    starts = np.array([0,1,2,4,5])
    plain,_ = components(cov,starts,0)
    P = E[np.array(list(product(range(-1,L),repeat=L)))]
    # For strategic agent 1 at its single setting enumerate all maps of peers 2,3.
    D = np.eye(L)-1/L
    A = cov[1,:,0,:] @ D
    X = np.vstack([(cov[1,:,k,:] @ P @ D) for k in [2,3]])
    Y = cov[1,:,4,:] @ P @ D
    err=0.
    for q in (0.,.2,.5,.8,1.):
        T = q*A + (1-q)*(X[:,None]+Y[None])/2
        for _,_,z,b,c in plain[:3]:
            z = int(z)
            row = T[:,:,z,:]
            np.testing.assert_allclose(row.mean(-1),0,atol=1e-12)
            gap = (row[:,:,z]-np.delete(row,z,axis=-1).max(-1)).min()
            err = max(err,abs(gap-(q*b-(1-q)*c)))
    assert err<1e-12
    # Analytic equal-channel example.
    h = (L*np.eye(L)-1)/(L-1)**2
    matrix = np.tile(h,(4,4)).reshape(4,L,4,L)
    p,c = components(matrix,np.arange(5),0)
    np.testing.assert_allclose([criterion(p)[0],criterion(c)[0]],
                               [2*(L-1)/(3*L-2),1/L])
    return float(err)


def run(cal,test,out,data):
    validation = verify()
    w = weights(data['confirmation']['subject'])
    bound,risk,stats = private_bound(test,w)
    result=[]
    for split,bank in [('calibration',cal),('evaluation',test)]:
        g=Game(bank)
        base = margins(bank,np.ones((1,bank[0][0].shape[-1])))[0]
        for j,name in enumerate(data['models']):
            plain,code = components(g.cov,g.starts,j)
            pc,_=criterion(plain)
            cc,_=criterion(code)
            assert pc is None or (cc is not None and cc<=pc+1e-10)
            for label,arr in [('original',plain),('private',code)]:
                q,k = criterion(arr)
                i,a,z,b,c = arr[k]
                def worst(alpha):
                    return float((alpha*arr[:,3]-(1-alpha)*arr[:,4]).min())
                if label=='private':
                    np.testing.assert_allclose(worst(.2),base[j],atol=1e-12)
                result.append(dict(split=split,anchor=name,design=label,critical=q,
                    minimum_B=float(arr[:,3].min()),n_nonpositive=int((arr[:,3]<=1e-12).sum()),
                    limiting_agent=data['models'][int(i)],setting=int(a),signal=int(z),B=b,C=c,
                    margin_20=worst(.2),margin_50=worst(.5),margin_80=worst(.8),
                    joint_lower_20=worst(.2)-bound if label=='private' and split=='evaluation' else None,
                    **(risk[j] if label=='private' and split=='evaluation' else
                       dict(private_upper_weight=None,joint_pair_lower_20=None))))
    write_csv(out,'weight_thresholds',result)
    (out/'weight_validation.json').write_text(json.dumps(dict(
        seed=42, exhaustive_max_error=validation,bootstrap_draws=len(w)-1,
        simultaneous_private_20_critical=bound,**stats),indent=2)+'\n')
