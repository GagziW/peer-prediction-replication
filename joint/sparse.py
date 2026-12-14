"""Sparse reference replay on archived MMLU-Pro responses. No network access."""
import argparse
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

from .game import HASHES, read, unpack
from .learning import (SEED, STARTS, STREAMS, N, L, TRUTH, ROUNDS, BATCH, EXPLORE,
                       _draw_starts, _profile, _write)
from .coded_learning import R, DRAWS, _learn, _lookup, _permutations, _se
from .profiles import weights

# Name, check probability, private codes, unchecked payments against strategic peers.
ARMS = (
    ("peer_original_20", .2, False, True),
    ("peer_original_80", .8, False, True),
    ("reference_100", 1., False, True),
    ("peer_private_20", .2, True, True),
    ("audit_original_20", .2, False, False),
    ("audit_private_20", .2, True, False),
)
PRIMARY = "peer_private_20"
BASELINE = "minimum"
CHECK_KEY = 731


def _feedback(raw, mapping, code, ref, checks, peers, verify):
    """Five active agents. Ref contains only checked observations, missing elsewhere."""
    local = raw if code is None else _lookup(code[0], raw)
    sent = _lookup(mapping[:, :, None, :], local)
    reports = sent if code is None else _lookup(code[1], sent)
    hot = (reports[..., None] == TRUTH).astype(float)
    ref_hot = (ref[:, None, :, None] == TRUTH).astype(float)
    unchecked = (hot.sum(1, keepdims=True)-hot)/(N-2) if peers else np.zeros_like(hot)
    others = np.where(checks[:, None, None, None], ref_hot, unchecked)
    delta = BATCH*others - others.sum(axis=2, keepdims=True)
    delta = (L*delta - delta.sum(axis=-1, keepdims=True))/(L*(BATCH-1))
    if code is not None:
        delta = np.take_along_axis(delta, code[1], axis=-1)
    local_hot = (local[..., None] == TRUTH).astype(float)
    table = np.swapaxes(local_hot, -1, -2) @ delta / BATCH
    if verify:
        # Direct ordered question pairs in each available branch.
        for branch in (False, True):
            hit = np.flatnonzero(checks == branch)
            if not len(hit):
                continue
            k = hit[0]
            x = reports[k, :, None, :, None]
            pool = ref[k, None] if branch else reports[k]
            w = pool[None, :, None, :]
            match = ((x == w).astype(float)-1/L)*((x >= 0) & (w >= 0))
            pair = (BATCH*np.trace(match, axis1=-2, axis2=-1) -
                    match.sum(axis=(-2, -1)))/(BATCH*(BATCH-1))
            if branch:
                target = pair[:, 0]
            else:
                target = (pair.sum(axis=1)-np.diag(pair))/(N-2) * float(peers)
            got = (table[k]*(mapping[k, ..., None] == TRUTH)).sum(axis=(-2, -1))
            np.testing.assert_allclose(got, target, atol=1e-12, rtol=0)
        if not peers:
            assert np.all(table[~checks] == 0)
    return table


def _fit(cal, a0, m0, j, p, private, peers):
    """Retain the original random workload and exploration order in all six slots."""
    bank, upper, _ = cal
    sizes = np.array([len(r) for r in bank])
    D, n = int(sizes.max()), bank[0].shape[-1]
    raw = np.full((N, D, 2, n), -1, dtype=int)
    cost = np.zeros_like(raw, dtype=float)
    for agent, size in enumerate(sizes):
        raw[agent, :size], cost[agent, :size] = bank[agent], upper[agent]
    active = np.flatnonzero(np.arange(N) != j)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1]))
    keys = np.random.default_rng(np.random.SeedSequence([SEED, 64, 0]))
    audit = np.random.default_rng(np.random.SeedSequence([SEED, CHECK_KEY]))
    a, initial = a0[:, active].copy(), m0[:, active].copy()
    runs = len(a)
    k, i = np.arange(runs)[:, None], np.arange(N-1)[None, :]
    stream = np.arange(runs) % STREAMS
    warm = rng.random((STREAMS, N, D))
    warm[np.arange(STREAMS)[:, None], np.arange(N)[None], a0[:STREAMS]] = -1
    warm = np.where(np.arange(D) < sizes[:, None], warm, 2.).argsort(axis=-1)
    visits = np.zeros((runs, N-1, D), dtype=int)
    spending = np.zeros_like(visits, dtype=float)
    sums = np.zeros((*visits.shape, L, L))
    checked = np.zeros(runs, dtype=int)
    ref_spent = np.zeros(runs)
    for t in range(1, ROUNDS+1):
        if t <= D:
            action = np.where(t <= sizes, warm[stream, :, t-1], a0)[:, active]
            mapping = initial
        else:
            explore = rng.random((STREAMS, N)) < EXPLORE
            random_a = rng.integers(sizes, size=(STREAMS, N))
            action = np.where(explore[stream][:, active], random_a[stream][:, active], a)
            mapping = rules[k, i, action]
        g = rng.integers(2, size=STREAMS)[stream]
        ix = np.argpartition(rng.random((STREAMS, n)), BATCH-1, axis=1)[stream, :BATCH]
        at = active[None, :, None], action[:, :, None], g[:, None, None], ix[:, None, :]
        code = None
        if private:
            code = tuple(key[stream[:, None], active[None, :]]
                         for key in _permutations(keys, (STREAMS, N, BATCH)))
        # The independent check is drawn only after actions and mappings are fixed.
        check = audit.random(STREAMS)[stream] < p
        checked += check
        ref = np.full((runs, BATCH), -1, dtype=int)
        at_ref = j, 0, g[check, None], ix[check]
        ref[check] = raw[at_ref]
        ref_spent[check] += cost[at_ref].sum(axis=-1)
        feedback = _feedback(raw[at], mapping, code, ref, check, peers,
                             verify=t in (1, D, ROUNDS))
        sums[k, i, action] += feedback
        spending[k, i, action] += cost[at].mean(axis=-1)
        visits[k, i, action] += 1
        if t < D:
            continue
        best = sums.max(axis=-1).clip(min=0)
        first = np.where(best > 0, sums.argmax(axis=-1), -1)
        old = np.take_along_axis(sums, initial[:, :, None, :, None], axis=-1)[..., 0]
        rules = np.where(old == best, initial[:, :, None, :], first)
        value = (R*best.sum(axis=-1)-spending)/visits.clip(min=1)
        value[visits == 0] = -np.inf
        a = value.argmax(axis=-1)
    assert np.all(visits.sum(-1) == ROUNDS)
    return a, rules[k, i, a], checked, ref_spent, spending.sum((1, 2))*BATCH


def _freeze(cal):
    sizes = np.array([len(r) for r in cal[0]])
    a0, m0 = _draw_starts(np.random.default_rng(SEED), sizes)
    frozen = []
    for name, p, private, peers in ARMS:
        print("Fitting", name, flush=True)
        for j in range(N):
            A, F, checked, ref, agents = _fit(cal, a0, m0, j, p, private, peers)
            if p == 1:
                orig_a, orig_f = _learn(cal, a0, m0, "centered", [], anchor=j, alpha=1.)
                np.testing.assert_array_equal(A, np.delete(orig_a, j, axis=1))
                np.testing.assert_array_equal(F, np.delete(orig_f, j, axis=1))
                assert np.all(checked == ROUNDS)
            for k, (a, f) in enumerate(zip(A, F)):
                info = dict(design=name, p=p, private=int(private), anchor=j,
                            start=STARTS[k//STREAMS], stream=k % STREAMS,
                            train_checked_batches=int(checked[k]),
                            train_reference_calls=int(checked[k])*BATCH,
                            train_check_rate=float(checked[k]/ROUNDS),
                            train_reference_total_ktok=float(ref[k]),
                            train_strategic_total_ktok=float(agents[k]),
                            train_reference_ktok=float(ref[k]/(ROUNDS*BATCH)),
                            train_ktok=float((ref[k]+agents[k])/(ROUNDS*BATCH)))
                frozen.append((info, a.copy(), f.copy()))
    return frozen


def _correct(reports, y):
    votes = (reports[..., None] == TRUTH).sum(axis=-4)
    pred = np.where(votes.max(axis=-1) > 0, votes.argmax(axis=-1), -1)
    return (pred == y).mean(axis=-2)


def _accuracy(z, f, y, keys, active):
    """No check votes. Shape is draws by question after averaging generations."""
    if keys is None or np.all(f == TRUTH):
        sent = _lookup(f[:, None, None, :], z)
        return np.broadcast_to(_correct(sent, y), (DRAWS, len(y)))
    p, inv = keys
    # For each local report lookup use the same agent's own key on that item.
    local = _lookup(p[:, active], z[None])
    sent = _lookup(f[None, :, None, None, :], local)
    return _correct(_lookup(inv[:, active], sent), y)


def _evaluate(frozen, test, y, subjects, out):
    truthful = np.tile(TRUTH, (N-1, 1))
    output, draws = [], []
    names = [x[0] for x in ARMS]
    metrics = {name: np.zeros((2, len(y))) for name in names+[BASELINE]}
    minima = []
    for j in range(N):
        active = np.flatnonzero(np.arange(N) != j)
        z = np.stack([test[0][i][0] for i in active])
        acc = _correct(z, y)
        cost = sum(test[1][i][0].mean(0) for i in active)
        metrics[BASELINE] += np.stack([acc, cost])/N
        minima.append(dict(anchor=j, accuracy=float(acc.mean()), test_ktok=float(cost.mean())))
    _write(out/"sparse_minimum.csv", minima)
    for stream in range(STREAMS):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 64, 1, stream]))
        keys = _permutations(rng, (DRAWS, N, 2, len(y)))
        for info, a, f in frozen:
            if info["stream"] != stream:
                continue
            j = info["anchor"]
            active = np.flatnonzero(np.arange(N) != j)
            z = np.stack([test[0][i][b] for i, b in zip(active, a)])
            costs = sum(test[1][i][b].mean(0) for i, b in zip(active, a))
            ref = info["p"]*test[1][j][0].mean(0)
            clean = _correct(z, y)
            samples = _accuracy(z, f, y, keys if info["private"] else None, active)
            if np.all(f == truthful):
                np.testing.assert_array_equal(samples[0], clean)
            acc = samples.mean(0)
            metrics[info["design"]] += np.stack([acc, costs+ref])/(N*STREAMS*len(STARTS))
            row = dict(**info, **_profile(a, f),
                       identity_agents=float((f == TRUTH).all(axis=1).mean()),
                       accuracy=float(acc.mean()), accuracy_code_se=_se(samples.mean(1)),
                       identity_same_settings=float(clean.mean()),
                       accuracy_loss=float((clean-acc).mean()),
                       strategic_ktok=float(costs.mean()), reference_ktok=float(ref.mean()),
                       test_ktok=float((costs+ref).mean()))
            output.append(row)
            draws.append(samples.mean(1))
    _write(out/"sparse_endpoints.csv", output)
    summary = []
    for name in names:
        for start in ("all", *STARTS):
            idx = [k for k, x in enumerate(output) if x["design"] == name
                   and (start == "all" or x["start"] == start)]
            omit = {"design","anchor","stream","start","maps","actions","accuracy_code_se"}
            means = {k:float(np.mean([output[i][k] for i in idx]))
                     for k in output[0] if k not in omit}
            if start == "all":
                np.testing.assert_allclose(metrics[name].mean(1),
                                           [means["accuracy"], means["test_ktok"]], atol=1e-12)
            summary.append(dict(design=name, start=start, profiles=len(idx),
                                identity_count=sum(output[i]["identity"] for i in idx),
                                **means, accuracy_code_se=_se(np.mean([draws[i] for i in idx], axis=0))))
    _write(out/"sparse_summary.csv", summary)
    w = weights(subjects)[1:]/len(y)
    paired = []
    for left in names:
        for right in names+[BASELINE]:
            if left == right or (left != PRIMARY and right != BASELINE):
                continue
            for metric, diff in zip(("accuracy", "test_ktok"), metrics[left]-metrics[right]):
                lo, hi = np.quantile(w @ diff, [.025,.975])
                paired.append(dict(design=left, comparator=right, metric=metric,
                                   difference=float(diff.mean()), low=float(lo), high=float(hi)))
    _write(out/"sparse_paired.csv", paired)
    return dict(accuracy=float(metrics[BASELINE][0].mean()),
                test_ktok=float(metrics[BASELINE][1].mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    default = Path(os.getenv("SIMIS_DATA_DIR", "data"))/"swarm-iclr-20260925"
    parser.add_argument("--data", type=Path, default=default)
    parser.add_argument("--out", type=Path, default=os.getenv("SIMIS_RUN_DIR"))
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11) or not args.out:
        parser.error("Use Python 3.11 and provide an output directory")
    args.out.mkdir(exist_ok=True, parents=True)
    data = read(args.data, "bank")
    frozen = _freeze(unpack(data, "calibration"))
    print("All policies frozen. Scoring five strategic votes.", flush=True)
    y = np.array(read(args.data, "evaluation"))
    assert y.shape == (182,) and y.min()>=0 and y.max()<L
    baseline = _evaluate(frozen, unpack(data, "confirmation"), y,
                         data["confirmation"]["subject"], args.out)
    meta = dict(seed=args.seed, reward=R, rounds=ROUNDS, batch=BATCH, streams=STREAMS,
                exploration=EXPLORE, code_draws=DRAWS, starts=STARTS, api_calls=0,
                data_sha256=HASHES, models=data["models"], revision=data["revision"],
                python=platform.python_version(), numpy=np.__version__,
                designs=ARMS, check_seed_sequence=[SEED, CHECK_KEY],
                design_fields=["name","check probability","private codes","peer score if unchecked"],
                continuous_reference_profiles_verified=N*STREAMS*len(STARTS),
                primary="peer_private_20 versus audit_original_20 on exact identity",
                voting="Five adaptive agents only. Missing reports have no votes.",
                ordering="Actions and maps follow model order with the zero-indexed anchor omitted",
                reference="Existing minimum setting on checked batches only. No vote.",
                pairing="Same check uniforms by stream and round across all treatments and anchors",
                units="Accuracy as fraction. Costs in upper kTok per task except training totals.",
                evaluation="Strategic costs plus p times reference cost. Paired stratified bootstrap.",
                minimum_five_without_checks=baseline)
    (args.out/"sparse_settings.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    print("Sparse reference replay complete", flush=True)


if __name__ == "__main__":
    main()
