"""Centered excess agreement with an explicitly weighted, fixed reference."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .coded_learning import R, _learn
from .game import EYE, Game, evaluate
from .learning import (SEED, STREAMS, STARTS, BATCH, ROUNDS, EXPLORE, N, L,
                       TRUTH, _draw_starts, _profile, _write)


ALPHAS = (.2, .5, .8, 1.)


def _reuse_uniform(path, sizes):
    """Read only frozen action and map fields from the no-code centered baseline."""
    profiles = {}
    with path.open(newline="") as file:
        for x in csv.DictReader(file):
            if x["design"] != "centered":
                continue
            key = int(x["anchor"]), x["start"], int(x["stream"])
            if key in profiles:
                raise ValueError(f"Duplicate uniform control {key}")
            actions = np.array([int(a) for a in x["actions"].split("|")])
            maps = np.array([[-1 if ch == "-" else int(ch) for ch in f]
                             for f in x["maps"].split("|")])
            if (actions.shape != (N,) or maps.shape != (N, L) or (actions < 0).any()
                    or (actions >= sizes).any() or (maps < -1).any() or (maps >= L).any()):
                raise ValueError(f"Malformed uniform control {key}")
            profiles[key] = (actions, maps)
    if len(profiles) != N*len(STARTS)*STREAMS:
        raise ValueError("Uniform control should have 384 complete profiles")
    return profiles


def _identity_change(game, a, F, anchor, alpha):
    """Post-freeze unilateral change to identity, holding all settings fixed."""
    # The joint covariance blocks already include both generations and failures.
    # Centering the valid output columns leaves withholding rows identically zero.
    P = EYE[F]
    D = P - P.mean(axis=-1, keepdims=True)
    offsets = game.starts[:-1] + a
    deltas = []
    for i in range(N):
        if i == anchor:
            continue
        w = np.full(N, (1-alpha)/(N-2))
        w[anchor], w[i] = alpha, 0
        blocks = game.cov[offsets[i]][:, offsets, :]
        table = np.einsum("zjw,jwb,j->zb", blocks, D, w)
        deltas.append(np.trace(table) - (table*P[i]).sum())
    if (F == TRUTH).all():
        np.testing.assert_allclose(deltas, 0., atol=1e-12)
    return float(np.mean(deltas))


def run(cal, test, y, out):
    """Use only the calibration bank to train. Report all starts and weights."""
    out = Path(out)
    sizes = np.array([len(x) for x in cal[0]])
    a0, M0 = _draw_starts(np.random.default_rng(SEED), sizes)
    baseline = Path(os.environ.get("SWARM_ANCHOR_ENDPOINTS", out/"anchor_endpoints.csv"))
    if "SWARM_ANCHOR_ENDPOINTS" in os.environ and not baseline.is_file():
        raise FileNotFoundError(baseline)
    frozen = {}
    for alpha in ALPHAS[1:]:
        for anchor in range(N):
            A, F = _learn(cal, a0, M0, "centered", [], anchor=anchor, alpha=alpha)
            for k, (a, f) in enumerate(zip(A, F)):
                frozen[alpha, anchor, STARTS[k//STREAMS], k%STREAMS] = a, f
    # Match the original uniformly weighted implementation, including tie handling.
    A, F = _learn(cal, a0, M0, "centered", [], anchor=0, alpha=.2)
    if baseline.is_file():
        uniform = _reuse_uniform(baseline, sizes)
        source = "anchor_endpoints.csv"
        digest = hashlib.sha256(baseline.read_bytes()).hexdigest()
    else:
        source, digest, uniform = "recomputed original centered arm", None, {}
        for anchor in range(N):
            U, V = _learn(cal, a0, M0, "centered", [], anchor=anchor)
            for k, (a, f) in enumerate(zip(U, V)):
                uniform[anchor, STARTS[k//STREAMS], k%STREAMS] = a, f
    for k, (a, f) in enumerate(zip(A, F)):
        orig_a, orig_f = uniform[0, STARTS[k//STREAMS], k%STREAMS]
        np.testing.assert_array_equal(a, orig_a)
        np.testing.assert_array_equal(f, orig_f)
    for key, policy in uniform.items():
        frozen[(.2, *key)] = policy

    # All choices have been frozen. Only the accuracy calls below use labels.
    game = Game(test)
    rows, summary = [], []
    for alpha in ALPHAS:
        for anchor in range(N):
            active = np.arange(N) != anchor
            for start in STARTS:
                for stream in range(STREAMS):
                    a, f = frozen[alpha, anchor, start, stream]
                    if a[anchor] != 0 or np.any(f[anchor] != TRUTH):
                        raise AssertionError("The fixed peer changed its behavior")
                    acc = float(evaluate(test, y, a, f))
                    clean = float(evaluate(test, y, a, np.tile(TRUTH, (N, 1))))
                    if (f == TRUTH).all() and acc != clean:
                        raise AssertionError("Identity must preserve the output")
                    costs = [float(c[b]) for c, b in zip(game.costs, a)]
                    rows.append(dict(
                        alpha=alpha, anchor=anchor, start=start, stream=stream,
                        **_profile(a, f),
                        strategic_identity_agents=float((f[active] == TRUTH).all(axis=1).mean()),
                        strategic_identity_rows=float((f[active] == TRUTH).mean()),
                        strategic_withheld_rows=float((f[active] < 0).mean()),
                        accuracy=acc, identity_same_settings=clean, accuracy_loss=clean-acc,
                        test_ktok=sum(costs), reference_ktok=costs[anchor],
                        unilateral_identity_score_gain=_identity_change(game, a, f, anchor, alpha)))
        for start in (*STARTS, "all"):
            group = [x for x in rows if x["alpha"] == alpha
                     and (start == "all" or x["start"] == start)]
            omit = {"alpha","anchor","stream","start","maps","actions"}
            means = {k:float(np.mean([x[k] for x in group])) for k in group[0] if k not in omit}
            summary.append(dict(alpha=alpha, start=start, streams=STREAMS, profiles=len(group),
                                identity_count=sum(x["identity"] for x in group), **means))
    _write(out/"weighted_endpoints.csv", rows)
    _write(out/"weighted_summary.csv", summary)
    meta = dict(seed=SEED, reward=R, rounds=ROUNDS, batch=BATCH, streams=STREAMS,
                exploration=EXPLORE, starts=STARTS, alphas=ALPHAS, api_calls=0,
                reference="One of the existing six models, fixed minimum, always forwards",
                score="Centered, no codes. Reference weight alpha, (1-alpha)/4 per other peer",
                rights="All native settings, all answer-to-label maps and withholding",
                valid_inputs="Missing inputs stay missing, all assignments in denominators",
                checks="Explicit pair payments at rounds 1, 5 and 200 on sampled paths",
                uniform_source=source, uniform_file_sha256=digest, uniform_ref0_profiles_checked=len(A),
                identity="All five strategic agents copy all ten input labels",
                identity_same_settings="Plurality with all maps replaced by identity",
                unilateral_identity_score_gain="Mean change for one learner at fixed settings, unscaled",
                units="Accuracy as fraction. Costs in upper kTok per task, including fixed peer.",
                pairing="Same sampled batches, settings exploration and initial policies across weights",
                pooling="Equal weight per anchor, stream and included start. Descriptive only.")
    (out/"weighted_settings.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    return summary
