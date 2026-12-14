"""Worst-case centered incentive to pass through a private code with one fixed peer."""
import numpy as np
from .game import Game, EYE
from .profiles import weights, write_csv


def margins(bank, w):
    # trace of centered pair covariance per generation, then averaged
    g = Game(bank)
    inputs = EYE[np.concatenate(bank[0])]
    h = []
    m = w.shape[1]
    for v in inputs.transpose(1,2,0,3):
        v = v - v.mean(-1, keepdims=True)
        cross = v @ v.transpose(0,2,1)
        total = (w @ v.reshape(m,-1)).reshape(len(w),20,10)
        h.append(((w @ cross.reshape(m,-1)).reshape(len(w),20,20)
                  - total @ total.transpose(0,2,1)/m)/(m-1))
    h = np.mean(h, axis=0)
    np.testing.assert_allclose(h[0],np.einsum('azbz->ab',g.cov)-g.cov.sum(axis=(1,3))/10,atol=1e-12)
    full = []
    for j in range(6):
        hold = h[:,:,g.starts[j]].copy()
        for k in range(6):
            if k == j:
                continue
            worst = h[:,:,g.starts[k]:g.starts[k+1]]
            err = np.minimum(worst, -worst/9).min(2)
            err[:,g.starts[k]:g.starts[k+1]] = 0
            hold += err
        hold[:,g.starts[j]:g.starts[j+1]] = np.inf
        full.append(hold.min(1)/5)
    return np.stack(full).T


def run(cal,test,y,out,data):
    wc = np.ones((1,252))
    wt = weights(data['confirmation']['subject'])
    c = margins(cal,wc)[0]
    t = margins(test,wt)
    rows = []
    for j in range(6):
        lo,hi=np.quantile(t[1:,j],[.025,.975])
        rows.append(dict(anchor=data['models'][j],cal=c[j],test=t[0,j],lo=lo,hi=hi))
    write_csv(out,'anchor_margins',rows)
    from .coded_learning import run_anchors
    run_anchors(cal,test,y,out)
