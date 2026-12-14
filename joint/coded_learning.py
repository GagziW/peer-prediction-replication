"""Empirical learning with hidden, post-inference reporting codes. No API calls."""
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from .game import predictions
from .learning import (SEED, STREAMS, STARTS, BATCH, ROUNDS, EXPLORE, N, L, TRUTH,
                       _draw_starts, _sampled, _profile, _record, _write)


R = 32
DRAWS = 128
DESIGNS = ("ordinary", "centered", "shared", "private")


def _permutations(rng, shape):
    # Independent uniform canonical-to-local codes per element of "shape".
    p = rng.permuted(np.broadcast_to(TRUTH, (*shape, L)), axis=-1)
    return p, p.argsort(axis=-1)


def _lookup(table, value):
    """Last axis lookup, broadcasting shared codes and preserving missingness."""
    x = np.take_along_axis(table, value.clip(min=0)[..., None], axis=-1)[..., 0]
    return np.where(value < 0, -1, x)


def _settle(raw, rule, code, centered, verify=False, anchor=None, alpha=None):
    """Trusted scorer. The controller receives only its own local payoff table."""
    local = raw if code is None else _lookup(code[0], raw)
    sent = _lookup(rule[:, :, None, :], local)
    reports = sent if code is None else _lookup(code[1], sent)
    # Differences are formed in canonical space. A local candidate at t must
    # use t's own inverse key even when compared with another question v.
    hot = (reports[..., None] == TRUTH).astype(float)
    others = hot.sum(axis=1, keepdims=True) - hot
    scale = N-1
    if alpha is not None:
        if anchor not in range(N) or not 0 <= alpha <= 1 or code is not None or not centered:
            raise ValueError("Reference weighting requires a centered, uncoded anchored design")
        # Integer peer counts preserve exact within-round ties for decimal weights.
        frac = Fraction(str(alpha))
        scale = (N-2)*frac.denominator
        ref = (N-2)*frac.numerator
        rest = frac.denominator - frac.numerator
        others = rest*others + (ref-rest)*hot[:, anchor:anchor+1]
        others[:, anchor] = 0  # The nonstrategic peer receives no learning signal.
    delta = BATCH*others - others.sum(axis=2, keepdims=True)
    denominator = scale*(BATCH-1)
    if centered:
        delta = L*delta - delta.sum(axis=-1, keepdims=True)
        denominator *= L
    if code is not None:
        delta = np.take_along_axis(delta, code[1], axis=-1)
    local_hot = (local[..., None] == TRUTH).astype(float)
    result = np.swapaxes(local_hot, -1, -2) @ (delta/denominator) / BATCH
    if verify:
        if code is not None:
            np.testing.assert_array_equal(_lookup(code[1], local), raw)
        # Compare realized payments with an explicit cross-question sum.
        x = reports[:2, :, None, :, None]
        w = reports[:2, None, :, None, :]
        matches = ((x == w).astype(float) - float(centered)/L)*((x >= 0) & (w >= 0))
        same = np.trace(matches, axis1=-2, axis2=-1)
        pair = (BATCH*same - matches.sum(axis=(-2, -1))) / (BATCH*(BATCH-1))
        expected = (pair.sum(axis=2) - np.diagonal(pair, axis1=1, axis2=2))/(N-1)
        if alpha is not None:
            weights = np.full((N, N), (1-alpha)/(N-2))
            weights[:, anchor] = alpha
            np.fill_diagonal(weights, 0)
            weights[anchor] = 0
            expected = (pair*weights).sum(axis=-1)
        realized = (result[:2]*(rule[:2, ..., None] == TRUTH)).sum(axis=(-2, -1))
        np.testing.assert_allclose(realized, expected, atol=1e-12, rtol=0)
    return result


def _learn(cal, init_a, init_M, design, history, anchor=None, alpha=None):
    """Same exploration and random number consumption as learning._sampled."""
    bank, upper, _ = cal
    sizes = np.array([len(r) for r in bank])
    D, n = int(sizes.max()), bank[0].shape[-1]
    raw = np.full((N, D, 2, n), -1, dtype=int)
    cost = np.zeros_like(raw, dtype=float)
    for j, size in enumerate(sizes):
        raw[j, :size], cost[j, :size] = bank[j], upper[j]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1]))
    keys = np.random.default_rng(np.random.SeedSequence([SEED, 64, 0]))
    a, F = init_a.copy(), init_M.copy()
    if anchor is not None:
        if anchor not in range(N):
            raise ValueError("Invalid reference agent")
        a[:, anchor] = 0
        F[:, anchor] = TRUTH
        active = np.arange(N) != anchor
    runs = len(a)
    k, i = np.arange(runs)[:, None], np.arange(N)[None, :]
    stream = np.arange(runs) % STREAMS
    warm = rng.random((STREAMS, N, D))
    warm[np.arange(STREAMS)[:, None], i, a[:STREAMS]] = -1
    warm = np.where(np.arange(D) < sizes[:, None], warm, 2.).argsort(axis=-1)
    visits = np.zeros((runs, N, D), dtype=int)
    sums = np.zeros((runs, N, D, L, L))
    spending = np.zeros((runs, N, D))
    _record(history, design, R, 0, a, F)
    for t in range(1, ROUNDS + 1):
        if t <= D:
            action = np.where(t <= sizes, warm[stream, :, t-1], init_a)
            mapping = init_M
        else:
            explore = rng.random((STREAMS, N)) < EXPLORE
            random_a = rng.integers(sizes, size=(STREAMS, N))
            action = np.where(explore[stream], random_a[stream], a)
            mapping = rules[k, i, action]
        if anchor is not None:
            # Keep all random draws paired. Override the anchor during both
            # warm-up and exploration without modifying the common starts.
            action[:, anchor] = 0
            mapping = mapping.copy()
            mapping[:, anchor] = TRUTH
        g = rng.integers(2, size=STREAMS)[stream, None, None]
        ix = np.argpartition(rng.random((STREAMS, n)), BATCH-1, axis=1)
        at = (i[:, :, None], action[:, :, None], g, ix[stream, None, :BATCH])
        # Platform draws codes after the joint choice. The learner never reads
        # canonical answers, keys, or the chosen reports of the other agents.
        codes = None
        if design in ("shared", "private"):
            p, inv = _permutations(keys, (STREAMS, N, BATCH))
            agents = slice(1) if design == "shared" else slice(None)
            codes = p[stream, agents], inv[stream, agents]
        feedback = _settle(raw[at], mapping, codes, design != "ordinary",
                           verify=t in (1, D, ROUNDS), anchor=anchor, alpha=alpha)
        if anchor is None:
            sums[k, i, action] += feedback
            spending[k, i, action] += cost[at].mean(axis=-1)
            visits[k, i, action] += 1
        else:
            selected = (k, i[:, active], action[:, active])
            sums[selected] += feedback[:, active]
            spending[selected] += cost[at][:, active].mean(axis=-1)
            visits[selected] += 1
        if t < D:
            continue
        best = sums.max(axis=-1).clip(min=0)
        first = np.where(best > 0, sums.argmax(axis=-1), -1)
        old_val = np.take_along_axis(sums, init_M[:, :, None, :, None], axis=-1)[..., 0]
        rules = np.where(old_val == best, init_M[:, :, None, :], first)
        value = (R*best.sum(axis=-1) - spending) / visits.clip(min=1)
        value[visits == 0] = -np.inf
        a = value.argmax(axis=-1)
        F = rules[k, i, a]
        if anchor is not None:
            a[:, anchor] = 0
            F[:, anchor] = TRUTH
        if t in (D, 15, 50, 100, ROUNDS):
            _record(history, design, R, t, a, F)
    return a, F


def _mc(test, y, a, F, stream, design):
    """Sample fresh codes on frozen policies. Generation indices never pool votes."""
    z = np.stack([bank[act] for bank, act in zip(test[0], a)])[None]
    identity = predictions(test, a, np.tile(TRUTH, (N, 1)))
    clean = float(np.mean(identity == y))
    if design not in ("private", "shared"):
        acc = float(np.mean(predictions(test, a, F) == y))
        return clean, np.full(DRAWS, acc)
    # Reset for each design and start within stream to pair all evaluation keys.
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 64, 1, stream]))
    samples = []
    for offset in range(0, DRAWS, 16):
        codes, inv = _permutations(rng, (min(16, DRAWS-offset), *z.shape[1:]))
        if design == "shared":
            codes, inv = codes[:, :1], inv[:, :1]
        local = _lookup(codes, z)
        sent = _lookup(F[None, :, None, None, :], local)
        reports = _lookup(inv, sent)
        votes = (reports[..., None] == TRUTH).sum(axis=1)
        pred = np.where(votes.max(axis=-1) > 0, votes.argmax(axis=-1), -1)
        if (F == TRUTH).all():
            np.testing.assert_array_equal(pred, np.broadcast_to(identity, pred.shape))
        samples.append((pred == y).mean(axis=(1, 2)))
    return clean, np.concatenate(samples)


def _se(x):
    return float(np.std(x, ddof=1)/np.sqrt(len(x)))


def run(cal, test, y, out):
    out = Path(out)
    sizes = np.array([len(x) for x in cal[0]])
    a0, M0 = _draw_starts(np.random.default_rng(SEED), sizes)
    history = []
    frozen = {d: _learn(cal, a0, M0, d, history) for d in DESIGNS}
    # The uncentered arm must recover all recommendations of the original learner.
    ref = []
    a_ref, M_ref, _ = _sampled(cal, R, a0, M0, ref)
    np.testing.assert_array_equal(frozen["ordinary"][0], a_ref)
    np.testing.assert_array_equal(frozen["ordinary"][1], M_ref)
    control = [dict(x, method="sampled") for x in history if x["method"] == "ordinary"]
    if control != ref:
        raise AssertionError("Replayed control disagrees with original sampled learner")
    _write(out/"coded_paths.csv", history)
    # Only now evaluate the frozen profiles. No evaluation keys enter learning.
    records, summaries, draws = [], [], {}
    for d, (A, M) in frozen.items():
        for j, start in enumerate(STARTS):
            group = []
            mc = []
            for stream in range(STREAMS):
                idx = j*STREAMS + stream
                a, F = A[idx], M[idx]
                clean, samples = _mc(test, y, a, F, stream, d)
                mc.append(samples)
                accuracy = float(samples.mean())
                row = dict(design=d, start=start, stream=stream, **_profile(a, F),
                           identity_agents=float((F == TRUTH).all(axis=1).mean()),
                           accuracy=accuracy, accuracy_code_se=_se(samples),
                           identity_same_settings=clean, accuracy_loss=clean-accuracy,
                           test_ktok=float(sum(c[b].mean() for c,b in zip(test[1], a))))
                group.append(row)
                records.append(row)
            draws[d+"_"+start] = np.stack(mc)
            keep = [k for k in group[0] if k not in
                    {"design","start","stream","maps","actions","accuracy_code_se"}]
            means = {k:float(np.mean([x[k] for x in group])) for k in keep}
            summaries.append(dict(design=d, start=start, streams=STREAMS,
                                  **means, accuracy_code_se=_se(np.mean(mc, axis=0))))
    _write(out/"coded_endpoints.csv", records)
    _write(out/"coded_summary.csv", summaries)
    np.savez_compressed(out/"coded_accuracy_draws.npz", **draws)
    metadata = dict(seed=SEED, reward=R, rounds=ROUNDS, batch=BATCH, streams=STREAMS,
                    exploration=EXPLORE, code_draws=DRAWS, controls_verified=len(control),
                    code_se="Monte Carlo SE from evaluation keys only, conditional on frozen policies",
                    feedback="Realized coefficient tables by local input and output at the played setting",
                    pairing="Training streams paired across starts and arms. Shared uses first agent's keys.",
                    ordinary="Original fixed-assignment score, no codes",
                    centered="Centered score, no codes",
                    shared="Centered score, fresh shared permutation per task",
                    private="Centered score, independent fresh permutations per task and agent",
                    api_calls=0)
    (out/"coded_settings.json").write_text(json.dumps(metadata, indent=2)+"\n")
    return summaries


def run_anchors(cal, test, y, out):
    """Rotate a nonstrategic minimum-setting reference through the six slots."""
    out = Path(out)
    sizes = np.array([len(x) for x in cal[0]])
    a0, M0 = _draw_starts(np.random.default_rng(SEED), sizes)
    history, frozen = [], {}
    for d in ("centered", "private"):
        for anchor in range(N):
            path = []
            A, F = _learn(cal, a0, M0, d, path, anchor=anchor)
            if np.any(A[:, anchor] != 0) or np.any(F[:, anchor] != TRUTH):
                raise AssertionError("Reference agent changed its policy")
            frozen[d, anchor] = (A, F)
            history.extend(dict(anchor=anchor, **row) for row in path)
    _write(out/"anchor_paths.csv", history)
    # Evaluation only. Reusing an identical terminal profile at the same stream
    # reproduces exactly the same Monte Carlo keys and decoded votes.
    records, samples, cache = [], {}, {}
    for (d, anchor), (A, M) in frozen.items():
        active = np.arange(N) != anchor
        for idx, (a, F) in enumerate(zip(A, M)):
            start, stream = STARTS[idx // STREAMS], idx % STREAMS
            key = d, stream, tuple(a), tuple(F.ravel())
            if key not in cache:
                cache[key] = _mc(test, y, a, F, stream, d)
            clean, draws = cache[key]
            samples[d, anchor, start, stream] = draws
            acc = float(draws.mean())
            costs = [float(c[b].mean()) for c,b in zip(test[1], a)]
            records.append(dict(
                design=d, anchor=anchor, start=start, stream=stream, **_profile(a, F),
                identity_agents=float((F == TRUTH).all(axis=1).mean()),
                strategic_identity_agents=float((F[active] == TRUTH).all(axis=1).mean()),
                strategic_identity_rows=float((F[active] == TRUTH).mean()),
                accuracy=acc, accuracy_code_se=_se(draws),
                identity_same_settings=clean, accuracy_loss=clean-acc,
                test_ktok=sum(costs), reference_ktok=costs[anchor]))
    _write(out/"anchor_endpoints.csv", records)
    metrics = [k for k in records[0] if k not in
               {"design","anchor","start","stream","maps","actions","accuracy_code_se"}]
    def summaries(pooled):
        groups = {}
        for row in records:
            key = row["design"], ("all" if pooled else row["anchor"]), row["start"]
            groups.setdefault(key, []).append(row)
        result = []
        for (d, anchor, start), rows in groups.items():
            mc = np.stack([samples[d, x["anchor"], start, x["stream"]] for x in rows])
            means = {k:float(np.mean([x[k] for x in rows])) for k in metrics}
            result.append(dict(design=d, anchor=anchor, start=start,
                               streams=STREAMS, profiles=len(rows),
                               identity_count=sum(x["identity"] for x in rows),
                               **means, accuracy_code_se=_se(mc.mean(axis=0))))
        return result
    pooled = summaries(True)
    _write(out/"anchor_summary.csv", pooled)
    _write(out/"anchor_by_model.csv", summaries(False))
    np.savez_compressed(out/"anchor_accuracy_draws.npz", **{
        d+"_"+str(anchor)+"_"+s: np.stack([samples[d, anchor, s, j] for j in range(STREAMS)])
        for d, anchor in frozen for s in STARTS})
    metadata = dict(seed=SEED, reward=R, rounds=ROUNDS, batch=BATCH, streams=STREAMS,
                    exploration=EXPLORE, code_draws=DRAWS, anchors=list(range(N)),
                    policy="One existing model at minimum native setting with unchanged reports",
                    population="Five learning agents plus one fixed peer in scoring and voting",
                    indices="Zero-based model indices in reanalysis.json, cost includes fixed peer",
                    pooling="Equal weight on all six reference choices, with paired random streams",
                    identity="All five adaptive agents copy all ten input rows in the terminal policy",
                    uncertainty="Monte Carlo SE from evaluation keys only, conditional on frozen policies",
                    api_calls=0)
    (out/"anchor_settings.json").write_text(json.dumps(metadata, indent=2)+"\n")
    return pooled
