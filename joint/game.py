"""Finite setting and reporting game. No evaluator labels are read by Game."""
import gzip
import json
import hashlib
from pathlib import Path
import numpy as np

L = 10
EYE = np.vstack([np.eye(L), np.zeros(L)])
SIZES = (4, 4, 5, 3, 2, 2)
HASHES = {'bank':'cbf19b7eedcc6fe935980e2d4b3e7062dc718f5d1bdc0469d4ac7bb3e7252816',
          'evaluation':'d2df9e41509b3c2c9a958c585db281ac6af191e6ee0eee67245932e7b308329b'}


def read(root, name):
    payload = gzip.decompress((Path(root)/(name + '.json.gz')).read_bytes())
    if hashlib.sha256(payload).hexdigest() != HASHES[name]:
        raise ValueError(f'Unexpected data hash for {name}')
    return json.loads(payload)


def unpack(data, split):
    rows = data[split]
    m = len(rows['subject'])
    R = [np.full((k, 2, m), -2, dtype=int) for k in SIZES]
    C = [np.full(r.shape, np.nan) for r in R]
    lower = [np.full(r.shape, np.nan) for r in R]
    for i,a,g,t,z,c,lo in rows['calls']:
        assert R[i][a,g,t] == -2 and -1 <= z < L and 0 <= lo <= c
        R[i][a,g,t], C[i][a,g,t], lower[i][a,g,t] = z, c, lo
    assert all(r.min() >= -1 for r in R)
    return R, C, lower


class Game:
    def __init__(self, bank):
        R, C, _ = bank
        self.n = len(R)
        self.starts = np.cumsum([0]+[len(r) for r in R])
        self.costs = [c.mean(axis=(1,2)) for c in C]
        # Pairwise sample cross-covariances. Compute within generation before
        # averaging. Missing inputs contribute zero to every valid indicator.
        raw = EYE[np.concatenate(R)].transpose(1,0,3,2)
        g,k,l,m = raw.shape
        raw = raw.reshape(g,k*l,m)
        raw -= raw.mean(axis=-1, keepdims=True)
        self.cov = ((raw @ raw.transpose(0,2,1)).mean(0)/(m-1)).reshape(k,l,k,l)

    def coefficients(self, i, actions, maps):
        a = self.starts[:-1] + np.asarray(actions)
        ix = np.arange(self.n) != i
        # Only the peers' reports enter a candidate's coefficients.
        parts = self.cov[self.starts[i]:self.starts[i+1]][:,:,a[ix],:]
        return np.einsum('azjw,jwb->azb',parts,EYE[np.asarray(maps)[ix]])/(self.n-1)

    def best(self, i, actions, maps, r):
        M = self.coefficients(i, actions, maps)
        costs = self.costs[i]
        j = actions[i]
        current = r*(M[j]*EYE[maps[i]]).sum()-costs[j]
        vals = r*np.maximum(0,M.max(axis=2)).sum(axis=1)-costs
        a = int(vals.argmax())
        mapping = np.where(M[a].max(axis=1) > 0, M[a].argmax(axis=1), -1)
        return a, mapping, float(vals[a]), float(current)

    def gaps(self, actions, maps, r):
        out = []
        for i in range(self.n):
            _,_,best,cur = self.best(i, actions, maps, r)
            out.append(max(0, best-cur))
        return np.array(out)

    def scores(self, actions, maps):
        return np.array([(self.coefficients(i,actions,maps)[a]*EYE[maps[i]]).sum()
                         for i,a in enumerate(actions)])


def reports(bank, actions, maps):
    return np.stack([np.append(maps[i], -1)[bank[0][i][a]] for i,a in enumerate(actions)])


def predictions(bank, actions, maps):
    votes = EYE[reports(bank, actions, maps)].sum(0)
    return np.where(votes.max(axis=-1)>0, votes.argmax(axis=-1), -1)


def evaluate(bank, y, actions, maps):
    return (predictions(bank,actions,maps) == y).mean()


def aware(bank, y, actions, maps):
    """Vote for all input labels compatible with each valid report. Break ties uniformly."""
    v = reports(bank,actions,maps)[...,None]
    tally = ((v == maps[:,None,None,:]) & (v>=0)).sum(0)
    high = tally.max(-1, keepdims=True)
    top = tally == high
    mass = top / top.sum(-1,keepdims=True) * (high>0)
    return float((mass*EYE[y]).sum(-1).mean())
