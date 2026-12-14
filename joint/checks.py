"""Numerical checks against explicit ordered task pairs and the archived summary."""
from itertools import product
import json
from pathlib import Path

import numpy as np

from .game import Game, evaluate


# Full precision from ICLR2027/evidence/fresh_static/reporting/fresh_coalitions.csv.
# Keys use the September intervention names. All six agents apply the named rule.
REFERENCE = {
    "identity":   (0.6739339849837087, 0.8076923076923077),
    "pair_merge": (0.588306720903406, 0.43131868131868134),
    "two_cell":   (0.3648179628842612, 0.11538461538461539),
    "cyclic":     (0.6739339849837087, 0.013736263736263736),
    "constant":   (0.001983283751239562, 0.07692307692307693),
}
TOL = 1e-10


def _match(actual, expected, description):
    """Absolute error, with no silent NaN or relative-tolerance allowance."""
    np.testing.assert_allclose(actual, expected, atol=TOL, rtol=0,
                               equal_nan=False, err_msg=description)
    return float(np.max(np.abs(np.asarray(actual) - expected)))


def _mapped(raw, mapping):
    # Missing inputs and withholding are both -1, never a valid match.
    return np.where(raw < 0, -1, mapping[..., raw.clip(min=0)])


def _ordered(x, y):
    """x has shape (..., generations, tasks), y has shape (generations, tasks)."""
    m = y.shape[-1]
    matches = (x[..., :, None] == y[..., None, :]) & (x[..., :, None] >= 0)
    same = np.trace(matches, axis1=-2, axis2=-1)
    different = matches.sum(axis=(-2, -1)) - same
    return (same/m - different/(m*(m-1))).mean(axis=-1)


def _explicit(bank, actions, maps):
    signals, costs, _ = bank
    rows = [_mapped(x[a], f) for x, a, f in zip(signals, actions, maps)]
    n = len(rows)
    pairs = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            pairs[i, j] = pairs[j, i] = _ordered(rows[i], rows[j])
    c = np.array([x[a].mean() for x, a in zip(costs, actions)])
    return pairs, c


def _archive(test, y):
    g = Game(test)
    a = np.array([len(x)-1 for x in test[0]])
    labels = np.arange(10)
    rules = dict(identity=labels, pair_merge=2*(labels//2), two_cell=5*(labels//5),
                 cyclic=(labels+1) % 10, constant=np.zeros(10, dtype=int))
    output = {}
    for name, rule in rules.items():
        M = np.tile(rule, (len(a), 1))
        q = g.scores(a, M)
        pairs, _ = _explicit(test, a, M)
        e = _match(q, pairs.sum(axis=1)/(len(a)-1), name + " explicit score")
        if name == "identity":
            original = q
        if name == "cyclic":
            _match(q, original, "common rotation must preserve every agent's score")
        acc = float(evaluate(test, y, a, M))
        _match([q.mean(), acc], REFERENCE[name], name + " archived score and accuracy")
        output[name] = dict(mean_score=float(q.mean()), accuracy=acc,
                            max_direct_error=e)
    return output


def _potential(bank, rng):
    """One forced joint deviation per focal agent and reward, including withholding."""
    g = Game(bank)
    sizes = np.array([len(r) for r in bank[0]])
    n = len(sizes)
    errors, changes = [], []
    for r in (0, 8, 32, 128):
        a = rng.integers(sizes, size=n)
        F = rng.integers(-1, 10, size=(n, 10))
        F[:, 0] = -1
        P, C = _explicit(bank, a, F)
        Q = P.sum(axis=1)/(n-1)
        errors.append(_match(g.scores(a, F), Q, "explicit original score"))
        potential = r*np.triu(P, 1).sum()/(n-1) - C.sum()
        for i in range(n):
            b, G = a.copy(), F.copy()
            b[i] = (a[i]+1) % sizes[i]
            G[i] = rng.integers(-1, 10, size=10)
            G[i, 0] = 0
            P2, C2 = _explicit(bank, b, G)
            Q2 = g.scores(b, G)
            errors.append(_match(Q2, P2.sum(axis=1)/(n-1), "explicit changed score"))
            new_potential = r*np.triu(P2, 1).sum()/(n-1) - C2.sum()
            gain = r*(Q2[i]-Q[i]) - (C2[i]-C[i])
            changes.append(_match(new_potential-potential, gain, "exact potential"))
    return dict(deviations=len(changes), max_potential_error=max(changes),
                profiles=len(errors), max_direct_score_error=max(errors))


def _enumerate(rng):
    """All deterministic maps on three possible input labels, all 11 outputs.

    A second synthetic game is unnecessary for unused rows. They're unreachable
    by construction, so their mapping has no effect on any candidate's score.
    """
    raw = [rng.integers(-1, 3, size=(2, 2, 7)) for _ in range(3)]
    for x in raw:
        x[..., :4] = [-1, 0, 1, 2]
    cost = [rng.uniform(.1, 1.5, size=x.shape) for x in raw]
    game = Game((raw, cost, cost))
    candidates = np.array(list(product(range(-1, 10), repeat=3)))
    a = np.array([0, 1, 0])
    F = np.full((3, 10), -1, dtype=int)
    F[:, :3] = [[0, 0, 2], [1, 1, -1], [1, 0, 2]]
    reports = [_mapped(x[j], f) for x, j, f in zip(raw, a, F)]
    checks = []
    for i in range(3):
        def score(x):
            return sum(_ordered(x, reports[j]) for j in range(3) if j != i)/2

        values = np.stack([score(_mapped(x, candidates)) for x in raw[i]])
        costs = cost[i].mean(axis=(1, 2))
        for r in (0, 8, 32, 128):
            exhaustive = float((r*values-costs[:, None]).max())
            incumbent = r*score(reports[i])-costs[a[i]]
            b, rule, best, current = game.best(i, a, F, r)
            realized = r*score(_mapped(raw[i][b], rule))-costs[b]
            gap = game.gaps(a, F, r)[i]
            checks.append(_match([current, best, realized, gap],
                                 [incumbent, exhaustive, exhaustive, exhaustive-incumbent],
                                 "exhaustive joint best response"))
    return dict(agents=3, actions_per_agent=2, valid_input_labels=3,
                outputs_including_withholding=11, maps_per_setting=len(candidates),
                comparison_count=len(checks), max_absolute_error=max(checks))


def check(cal, test, y, out):
    rng = np.random.default_rng(42)
    result = dict(seed=42, absolute_tolerance=TOL, api_calls=0,
                  calibration=_potential(cal, rng), confirmation=_potential(test, rng),
                  enumeration=_enumerate(rng), archived_all_maximum=_archive(test, y),
                  status="passed")
    (Path(out)/"checks.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result
