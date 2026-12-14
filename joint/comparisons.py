"""Question-paired comparisons across fixed-peer treatments at frozen policies."""
import csv
import numpy as np
from .game import predictions
from .profiles import weights, write_csv


def run(test,y,out,data):
    w=weights(data['confirmation']['subject'])[1:]
    def rows(name):
        with (out / name).open(newline='') as f:
            return list(csv.DictReader(f))
    anchored=rows('anchor_endpoints.csv')
    raw=rows('weighted_endpoints.csv')
    groups={str(a):[x for x in raw if x['alpha']==str(a)] for a in (.2,.5,.8,1.)}
    groups['private']=[x for x in anchored if x['design']=='private']
    I=np.tile(np.arange(10),(6,1))
    low=predictions(test,np.zeros(6,dtype=int),I)
    ref=(low==y).mean(0)
    cost0=sum(c[0].mean() for c in test[1])
    clean={}
    results=[]
    controls=None
    for name,pool in groups.items():
        keys=[(r['anchor'],r['start'],r['stream']) for r in pool]
        assert len(set(keys))==len(keys)==384
        if controls is None:
            controls=set(keys)
        assert set(keys)==controls
        items=[]
        for row in pool:
            a=tuple(map(int,row['actions'].split('|')))
            F=np.array([[int(v) if v!='-' else -1 for v in m] for m in row['maps'].split('|')])
            # Private codes never change a vote at identity. Stop if that ceases to hold.
            if name=='private':
                assert np.array_equal(F,I)
            ok=(predictions(test,a,F)==y).mean(0)
            np.testing.assert_allclose(ok.mean(),float(row['accuracy']),atol=1e-12)
            if a not in clean:
                clean[a]=(predictions(test,a,I)==y).mean(0)
            items.append((ok,clean[a]))
        observed,forward=np.mean(items,axis=0)
        diff=observed-ref
        lo,hi=np.quantile(w@diff/len(y),[.025,.975])
        results.append(dict(design=name,identity=sum(int(r['identity']) for r in pool),
                            accuracy=observed.mean(),unchanged=forward.mean(),ktok=np.mean(
                            [float(r['test_ktok']) for r in pool]),minimum=ref.mean(),
                            minimum_ktok=cost0,delta=diff.mean(),lo=lo,hi=hi))
    write_csv(out,'weight_quality',results)
