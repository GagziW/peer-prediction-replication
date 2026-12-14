"""One-pass, test-then-update replay on archived fixed-setting pilot calls."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import platform
from pathlib import Path

import numpy as np


SEED, W, T, B, N, L, S = 42, 5, 15, 7, 3, 10, 16
I = np.arange(L)
MODELS = ("gpt-5-nano", "qwen3.5-flash", "deepseek-v4.1-flash")
MAX = (3, 4, 1)
STARTS = ("near_truth", "near_pairs", "permutations", "iid")
ARMS = {"equal": 5, "weighted": 8, "reference": 10, "private": 5}
P = N*len(STARTS)*S
K, J = np.arange(P)[:, None], np.arange(N)[None, :]
REF = np.arange(P)//(len(STARTS)*S)
STREAM = np.arange(P) % S
ACTIVE = REF[:, None] != J
DEN = 10*L*B*(B-1)


def _records(path):
    with path.open(newline="") as f:
        for x in csv.DictReader(f):
            if x["method"] in ("fixed_min", "fixed_max"):
                yield x


def _load(live):
    protocol = live/"online_protocol.json"
    path = live/"audited_assignments.csv"
    if not path.exists():
        path = live/"verification"/path.name
    p = json.loads(protocol.read_text())
    assert (p["runs"], p["rounds"], p["batch"], tuple(p["models"])) == (W,T,B,MODELS)
    order = {h:j for j,h in enumerate(p["task_hashes"])}
    assert len(order) == len(p["task_hashes"]) == W*T*B
    # Only model signals, token cost and charge enter the bank. Gold is
    # parsed in a separate pass after every deployment has finished.
    bank = np.full((W,T,2,N,B,3), np.nan)
    for x in _records(path):
        w, pos = divmod(order[x["task_hash"]], T*B)
        t, b = divmod(pos, B)
        i = MODELS.index(x["model"])
        a = int(x["method"] == "fixed_max")
        assert (w,t) == (int(x["run"]), int(x["round"]))
        assert int(x["action_index"]) == a*MAX[i]
        z, cost, usd = int(x["answer"]), float(x["cost_upper_ktok"]), float(x["guard_charge_usd"])
        assert -1 <= z < L and (z >= 0) == (x["status"] == "ok")
        assert 0 <= float(x["cost_lower_ktok"]) <= cost
        assert 0 <= usd <= float(x["reserve_usd"])+1e-9
        if x["status"] == "unknown_failure":
            assert abs(usd-float(x["reserve_usd"])) < 1e-9
        assert np.isnan(bank[w,t,a,i,b]).all()
        bank[w,t,a,i,b] = z, cost, usd
    assert np.isfinite(bank).all()
    return bank, order, path, {x.name:hashlib.sha256(x.read_bytes()).hexdigest()
                               for x in (protocol, path)}


def _gold(order, path):
    y = np.full(W*T*B, -1, dtype=int)
    for x in _records(path):
        j, label = order[x["task_hash"]], int(x["gold"])
        assert 0 <= label < L and y[j] in (-1, label)
        y[j] = label
    assert (y >= 0).all()
    return y.reshape(W,T,B)


def _vote(x):
    votes = (x[..., None] == I).sum(axis=-3)
    return np.where(votes.max(axis=-1) > 0, votes.argmax(axis=-1), -1)


def _lookup(table, x):
    y = np.take_along_axis(table, np.maximum(0, x)[..., None], axis=-1)[..., 0]
    return np.where(x < 0, -1, y)


def _initial(rng):
    a = rng.integers(2, size=(S,N))
    shape = (S,N,L)
    disturbed = rng.random(shape).argsort(axis=-1) < 2
    shift = disturbed*rng.integers(1,L,size=shape)
    maps = np.concatenate([(I+shift)%L, (2*(I//2)+shift)%L,
                           rng.random(shape).argsort(axis=-1), rng.integers(L,size=shape)])
    a, maps = a[STREAM], np.tile(maps, (N,1,1))
    a[~ACTIVE], maps[~ACTIVE] = 0, I
    return a, maps


def _feedback(local, reports, inverse, maps, weights):
    """Integer numerator of the table for each played setting, including failures."""
    peer = np.einsum("pij,pjtb->pitb", weights, (reports[...,None] == I).astype(int))
    delta = B*peer - peer.sum(axis=2, keepdims=True)
    delta = L*delta - delta.sum(axis=-1, keepdims=True)
    # A candidate report at t is decoded with the focal key at t even for
    # comparisons against reports on v != t.
    delta = np.take_along_axis(delta, inverse, axis=-1)
    table = np.swapaxes((local[...,None] == I).astype(int), -1, -2) @ delta
    # Independent ordered-pair check for every realized payment in every batch.
    x, y = reports[:,:,None,:,None], reports[:,None,:,None,:]
    match = (L*(x == y)-1)*((x >= 0) & (y >= 0))
    pairs = B*np.trace(match, axis1=-2, axis2=-1) - match.sum(axis=(-2,-1))
    realized = (table*(maps[...,None] == I)).sum(axis=(-2,-1))
    np.testing.assert_array_equal(realized, (pairs*weights).sum(axis=2))
    return table


def _deploy(workload, w, design):
    """Batch commitments precede data access. This function has no label argument."""
    rng = np.random.default_rng([SEED,w,0])
    keys = np.random.default_rng([SEED,w,1])
    first, initial = _initial(rng)
    weights = np.full((P,N,N), 10-ARMS[design], dtype=int)
    weights[K, J, REF[:,None]] = ARMS[design]
    weights[:,np.arange(N),np.arange(N)] = 0
    weights[~ACTIVE] = 0
    np.testing.assert_array_equal(weights.sum(axis=-1), 10*ACTIVE)
    visits = np.zeros((P,N,2), dtype=int)
    sums = np.zeros((P,N,2,L,L), dtype=int)
    costs = np.zeros((P,N,2))
    log = []
    for t in range(len(workload)):
        if t < 2:
            a = first.copy() if t == 0 else 1-first
            F = initial.copy()
        else:
            explore = rng.random((S,N)) < .2
            random_a = rng.integers(2,size=(S,N))
            a = np.where(explore[STREAM], random_a[STREAM], best_a)
            F = rules[K,J,a]
        a[~ACTIVE], F[~ACTIVE] = 0, I
        # The controller has committed to both choices. Retrieve only selected calls.
        selected = workload[t][a,J]
        z = selected[...,0].astype(int)
        cost, charge = selected[...,1], selected[...,2]
        if design == "private":
            keys_t = keys.permuted(np.broadcast_to(I,(S,N,B,L)),axis=-1)[STREAM]
        else:
            keys_t = np.broadcast_to(I,(P,N,B,L))
        inverse = keys_t.argsort(axis=-1)
        local = _lookup(keys_t, z)
        reports = _lookup(inverse, _lookup(F[:,:,None,:], local))
        np.testing.assert_array_equal(_lookup(inverse, local), z)
        np.testing.assert_array_equal(reports[~ACTIVE], z[~ACTIVE])
        valid = (z >= 0) & ACTIVE[:,:,None]
        # Lock emitted votes, immediate predictions and actions before any update.
        log.append(dict(actions=a.copy(), maps=F.copy(), pred=_vote(reports), clean=_vote(z),
                        valid=valid.sum(axis=(1,2)), forwarded=((reports == z)&valid).sum(axis=(1,2)),
                        withheld=((reports < 0)&valid).sum(axis=(1,2)),
                        ktok=cost.sum(axis=(1,2)), usd=charge.sum(axis=(1,2))))
        table = _feedback(local, reports, inverse, F, weights)
        sums[K,J,a] += table
        costs[K,J,a] += cost.mean(axis=2)*ACTIVE
        visits[K,J,a] += ACTIVE
        if t == 0:
            continue
        assert (visits[ACTIVE] > 0).all()
        best = sums.max(axis=-1).clip(min=0)
        first_max = np.where(best > 0, sums.argmax(axis=-1), -1)
        prior = np.take_along_axis(sums, initial[:,:,None,:,None], axis=-1)[...,0]
        rules = np.where(prior == best, initial[:,:,None,:], first_max)
        util = (32*best.sum(axis=-1)/DEN - costs)/visits.clip(min=1)
        best_a = util.argmax(axis=-1)
        best_a[~ACTIVE] = 0
    final = rules[K,J,best_a]
    final[~ACTIVE] = I
    return {k:np.stack([r[k] for r in log],axis=1) for k in log[0]}, best_a, final


def _digits(values):
    return "".join("-" if x < 0 else str(int(x)) for x in values)


def _maps(f):
    return "|".join(_digits(row) for row in f)


def _evaluate(run, bank, gold):
    details, rounds, baseline = [], [], []
    for w in range(W):
        for a in range(2):
            x = bank[w,:,a]
            acc = float((_vote(x[...,0]) == gold[w]).mean())
            baseline.append(dict(workload=w, method=("minimum","maximum")[a], accuracy=acc,
                                 ktok=float(x[...,1].sum()/(T*B)), usd=float(x[...,2].sum())))
    for a, count, charge in [(0,432,.0847051887),(1,442,.5686012233)]:
        check = baseline[a::2]
        np.testing.assert_allclose(np.mean([x["accuracy"] for x in check]),count/525,atol=1e-12)
        np.testing.assert_allclose(np.mean([x["usd"] for x in check]),charge,atol=1e-9,rtol=0)
    for (w,design), (data, end_a, end_F) in run.items():
        low = baseline[2*w]
        for k in range(P):
            f = {name:v[k] for name,v in data.items()}
            key = dict(workload=w, design=design, anchor=int(REF[k]),
                       start=STARTS[(k//S)%len(STARTS)], stream=int(STREAM[k]))
            active = ACTIVE[k]
            def rate(period):
                den = f["valid"][period].sum()
                assert den > 0
                return float(f["forwarded"][period].sum()/den)
            hit, clean = f["pred"] == gold[w], f["clean"] == gold[w]
            details.append(dict(**key, early_forward=rate(slice(5)), late_forward=rate(slice(10,15)),
                forwarding=rate(slice(None)), coverage=f["valid"].sum()/(2*T*B),
                withheld=f["withheld"].sum()/f["valid"].sum(),
                played_identity_rows=(f["maps"][:,active] == I).mean(),
                max_setting=f["actions"][:,active].mean(),
                accuracy=hit.mean(), early_accuracy=hit[:5].mean(), late_accuracy=hit[10:].mean(),
                unchanged=clean.mean(), accuracy_loss=clean.mean()-hit.mean(),
                minimum=low["accuracy"], delta_min=hit.mean()-low["accuracy"],
                ktok=f["ktok"].sum()/(T*B), usd=f["usd"].sum(),
                minimum_ktok=low["ktok"], minimum_usd=low["usd"],
                terminal_identity=int((end_F[k] == I).all()),
                terminal_identity_rows=(end_F[k,active] == I).mean(),
                terminal_actions=_digits(end_a[k]), terminal_maps=_maps(end_F[k])))
            for t in range(T):
                rounds.append(dict(**key, round=t+1, actions=_digits(f["actions"][t]),
                    maps=_maps(f["maps"][t]), predictions=_digits(f["pred"][t]),
                    unchanged=_digits(f["clean"][t]), correct=hit[t].sum(),
                    **{j:f[j][t] for j in ("valid","forwarded","withheld","ktok","usd")}))
    return details, rounds, baseline


def _aggregate(rows):
    omit = {"workload","design","anchor","stream","start","terminal_actions","terminal_maps"}
    metrics = [k for k in rows[0] if k not in omit]
    summaries, contrasts = [], []
    for w in [*range(W), "all"]:
        for start in [*STARTS, "all"]:
            group = [x for x in rows if (w == "all" or x["workload"] == w)
                     and (start == "all" or x["start"] == start)]
            sub = {}
            for d in ARMS:
                cases = [x for x in group if x["design"] == d]
                means = {k:float(np.mean([x[k] for x in cases])) for k in metrics}
                row = dict(workload=w, start=start, design=d, profiles=len(cases), **means)
                summaries.append(row)
                sub[d] = row
            for d in ("equal", "weighted", "private"):
                contrasts.append(dict(workload=w, start=start, design=d, comparator="reference",
                    **{k:sub[d][k]-sub["reference"][k] for k in metrics}))
    return summaries, contrasts


def _write(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode()
    path.write_bytes(gzip.compress(data, compresslevel=6, mtime=0) if path.suffix==".gz" else data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=[SEED],default=SEED)
    parser.add_argument("--live",type=Path)
    parser.add_argument("--out",type=Path,default=os.getenv("SIMIS_RUN_DIR"))
    args = parser.parse_args()
    if not args.out:
        parser.error("Pass --out or set SIMIS_RUN_DIR")
    if not __debug__:
        parser.error("Checks require Python without -O")
    live = args.live or Path(__file__).resolve().parents[3]/"ICLR2027/evidence/fresh_online"
    bank, order, path, hashes = _load(live)
    runs = {}
    for w in range(W):
        for d in ARMS:
            runs[w,d] = _deploy(bank[w], w, d)
            # Later rounds cannot alter the first ten played actions or outputs.
            prefix, _, _ = _deploy(bank[w,:10], w, d)
            for k, v in prefix.items():
                np.testing.assert_array_equal(v, runs[w,d][0][k][:,:10])
    y = _gold(order, path)
    rows, rounds, baseline = _evaluate(runs, bank, y)
    summary, contrasts = _aggregate(rows)
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    for name, result in [("endpoints.csv",rows),("rounds.csv.gz",rounds),("baseline.csv",baseline),
                         ("summary.csv",summary),("contrasts.csv",contrasts)]:
        _write(out/("stream_"+name),result)
    meta = dict(seed=SEED, inputs=hashes, source=os.getenv("SIMIS_REVISION"),
                numpy=np.__version__, python=platform.python_version(), api_calls=0,
                dataset="September MMLU-Pro online pilot, 525 protocol-ordered question hashes",
                methods_reference_weight={d:v/10 for d,v in ARMS.items()}, private_codes=["private"],
                workload_count=W, rounds=T, batch=B, random_streams=S, starts=STARTS,
                reward=32, exploration=.2, models=MODELS, native_max_indices=MAX,
                fixed_calls=3150, profiles=len(rows), prefix_rounds_verified=10,
                units="Rates are fractions. Upper kTok per task, accounted USD per workload.",
                reported_periods="Early rounds 1-5 and late rounds 11-15. All rounds count in accuracy.",
                summary="Equal-weight trajectory means. Five disjoint workloads, 16 paired streams.",
                coding="Actions 0/1=min/max. Row digits A-J=0-9. A dash means withheld or missing.",
                timing="Protocol replay order only. No raw timestamps available.",
                terminal="Greedy prescription after round 15, never scored retrospectively.")
    (out/"stream_settings.json").write_text(json.dumps(meta,indent=2)+"\n")
    for x in summary:
        if x["workload"] == "all" and x["start"] == "all":
            print(x)


if __name__ == "__main__":
    main()
