"""Exploratory offline dynamics using a fixed response bank. No model calls."""
import csv
import json
from pathlib import Path

import numpy as np

from .game import aware, Game, evaluate


SEED = 42
REWARDS = (8, 32, 128)
STARTS = ("near_truth", "near_pairs", "permutations", "iid")
STREAMS = 16
ROUNDS, BATCH, EXPLORE = 200, 28, .2
SWEEPS = 100
TOL = 1e-10
N, L = 6, 10
TRUTH = np.arange(L)
PAIRS = (TRUTH // 2) * 2


def _write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _encode(M):
    return "|".join("".join("-" if x < 0 else str(int(x)) for x in row) for row in M)


def _profile(a, M):
    same = bool(np.all(M == M[0]))
    complete = bool((M >= 0).all())
    n_labels = ((M[:, :, None] == TRUTH).any(axis=1)).sum(axis=1)
    return dict(
        actions="|".join(map(str, a)), maps=_encode(M),
        identity=int(np.all(M == TRUTH)), pairs=int(np.all(M == PAIRS)),
        shared_map=int(same), shared_lossy=int(same and complete and 1 < n_labels[0] < L),
        shared_bijection=int(same and n_labels[0] == L),
        mean_labels=float(np.mean(n_labels)), withheld_rows=float(np.mean(M < 0)),
        identity_rows=float(np.mean(M == TRUTH)),
        pair_rows=float(np.mean(M == PAIRS)),
        nonminimum_agents=int(np.count_nonzero(a)))


def _draw_starts(rng, sizes):
    """Match the initial setting, random perturbation and update order across arms."""
    a = rng.integers(sizes, size=(STREAMS, N))
    rows = rng.random((STREAMS, N, L)).argsort(axis=-1) < 2
    shifts = rows * rng.integers(1, L, size=rows.shape)
    M = np.concatenate([(TRUTH + shifts) % L, (PAIRS + shifts) % L,
                        rng.random(rows.shape).argsort(axis=-1),
                        rng.integers(L, size=rows.shape)])
    return np.tile(a, (len(STARTS), 1)), M


def _key(k, method, reward):
    return dict(method=method, start=STARTS[k // STREAMS],
                reward=reward, stream=k % STREAMS)


def _record(history, method, reward, period, a, M):
    for k in range(len(a)):
        history.append(dict(**_key(k, method, reward), period=period,
                            **_profile(a[k], M[k])))


def _oracle(game, reward, init_a, init_M, orders, history):
    """Sequential deviations to a strict improvement, keeping incumbent on ties."""
    A, F = init_a.copy(), init_M.copy()
    _record(history, "sequential", reward, 0, A, F)
    records = []
    for k, (a, M) in enumerate(zip(A, F)):
        changes = settings = maps = 0
        for t, order in enumerate(orders[:, k % STREAMS], 1):
            moved = False
            for i in order:
                action, mapping, best, current = game.best(int(i), a, M, reward)
                if best > current + TOL:
                    changes += 1
                    settings += int(a[i] != action)
                    maps += int(np.any(M[i] != mapping))
                    a[i], M[i] = action, mapping
                    moved = True
            history.append(dict(**_key(k, "sequential", reward), period=t,
                                **_profile(a, M)))
            if not moved:
                break
        records.append(dict(periods=t, action_updates=settings, map_updates=maps,
                            joint_policy_updates=changes, stopped_stable=int(not moved)))
    return A, F, records


def _sampled(cal, reward, init_a, init_M, history):
    """All agents choose before seeing any current reports. No unplayed feedback."""
    R, C, _ = cal
    sizes = np.array([len(r) for r in R])
    D, n = int(sizes.max()), R[0].shape[-1]
    bank = np.full((N, D, 2, n), -1, dtype=int)
    cost = np.zeros_like(bank, dtype=float)
    for i, size in enumerate(sizes):
        bank[i, :size], cost[i, :size] = R[i], C[i]
    # Reset for each reward. Same resampling, warm-up order and exploration by stream.
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1]))
    a, F = init_a.copy(), init_M.copy()
    runs = len(a)
    k, i = np.arange(runs)[:, None], np.arange(N)[None, :]
    stream = np.arange(runs) % STREAMS
    warm = rng.random((STREAMS, N, D))
    warm[np.arange(STREAMS)[:, None], i, a[:STREAMS]] = -1
    warm = np.where(TRUTH[:D] < sizes[:, None], warm, 2.).argsort(axis=-1)
    visits = np.zeros((runs, N, D), dtype=int)
    sums = np.zeros((runs, N, D, L, L))
    spending = np.zeros((runs, N, D))
    counters = np.zeros((runs, 3), dtype=int)
    _record(history, "sampled", reward, 0, a, F)
    for t in range(1, ROUNDS + 1):
        if t <= D:
            action = np.where(t <= sizes, warm[stream, :, t-1], init_a)
            mapping = init_M
        else:
            explore = rng.random((STREAMS, N)) < EXPLORE
            random_a = rng.integers(sizes, size=(STREAMS, N))
            action = np.where(explore[stream], random_a[stream], a)
            mapping = rules[k, i, action]
        # Uniformly sample a generation and a without-replacement question batch.
        g = rng.integers(2, size=STREAMS)[stream, None, None]
        ix = np.argpartition(rng.random((STREAMS, n)), BATCH-1, axis=1)
        ix = ix[stream, None, :BATCH]
        at = (i[:, :, None], action[:, :, None], g, ix)
        z = bank[at]
        c = cost[at].mean(axis=-1)
        reports = np.take_along_axis(mapping, z.clip(min=0), axis=2)
        reports[z < 0] = -1
        hot = (reports[..., None] == TRUTH).astype(float)
        peer = hot.sum(axis=1, keepdims=True) - hot
        # For each possible output: same-question peer frequency minus its
        # mean on other questions. Missing answers have no indicator row.
        diff = (BATCH * peer - peer.sum(axis=2, keepdims=True)) / ((N-1)*(BATCH-1))
        own = (z[..., None] == TRUTH).astype(float)
        sums[k, i, action] += np.swapaxes(own, -1, -2) @ diff / BATCH
        spending[k, i, action] += c
        visits[k, i, action] += 1
        if t < D:
            continue
        if t == D:
            assert np.all((visits > 0) == (np.arange(D) < sizes[:, None]))
        # For every previously visited setting, fit the best report by signal.
        # Withholding pays zero. Preserve the initial map for tied rows if optimal.
        best = sums.max(axis=-1).clip(min=0)
        first = np.where(best > 0, sums.argmax(axis=-1), -1)
        old_val = np.take_along_axis(sums, init_M[:, :, None, :, None], axis=-1)[..., 0]
        rules = np.where(old_val == best, init_M[:, :, None, :], first)
        value = (reward * best.sum(axis=-1) - spending) / visits.clip(min=1)
        value[visits == 0] = -np.inf
        new_a = value.argmax(axis=-1)
        new_M = rules[k, i, new_a]
        ac = new_a != a
        mc = (new_M != F).any(axis=-1)
        counters += np.stack([ac.sum(1), mc.sum(1), (ac | mc).sum(1)], axis=1)
        a, F = new_a, new_M
        if t in (D, 15, 50, 100, ROUNDS):
            _record(history, "sampled", reward, t, a, F)
    records = [dict(periods=ROUNDS, action_updates=int(x), map_updates=int(y),
                    joint_policy_updates=int(z), stopped_stable="") for x, y, z in counters]
    return a, F, records


def run(cal, test, y, out):
    """Save frozen profiles, calibration dynamics, and descriptive evaluation tables."""
    out = Path(out)
    g = Game(cal)
    sizes = np.array([len(r) for r in cal[0]])
    rng = np.random.default_rng(SEED)
    a0, M0 = _draw_starts(rng, sizes)
    orders = rng.random((SWEEPS, STREAMS, N)).argsort(axis=-1)
    history, frozen = [], []
    for r in REWARDS:
        for method in ("sequential", "sampled"):
            if method == "sequential":
                A, F, stats = _oracle(g, r, a0, M0, orders, history)
            else:
                A, F, stats = _sampled(cal, r, a0, M0, history)
            for k, (a, M, info) in enumerate(zip(A, F, stats)):
                frozen.append((_key(k, method, r), a.copy(), M.copy(), info))
    _write(out / "learning_paths.csv", history)
    # No confirmation data or evaluator labels are used above.
    gt = Game(test)
    mean_costs = [x.mean(axis=(1, 2)) for x in test[1]]
    rows = []
    for key, a, M, info in frozen:
        r = key["reward"]
        cal_gap = g.gaps(a, M, r)
        test_gap = gt.gaps(a, M, r)
        if info["stopped_stable"] == 1 and np.max(cal_gap) > 1e-8:
            raise AssertionError("Sequential stopping and calibration gaps disagree")
        q = gt.scores(a, M)
        c = np.array([x[j] for x, j in zip(mean_costs, a)])
        acc = float(evaluate(test, y, a, M))
        same = float(evaluate(test, y, a, np.tile(TRUTH, (N, 1))))
        rows.append(dict(**key, **info, **_profile(a, M),
                         cal_stable=int(np.max(cal_gap) <= TOL),
                         cal_max_gain=float(np.max(cal_gap)),
                         test_max_gain=float(np.max(test_gap)),
                         test_mean_gain=float(np.mean(test_gap)),
                         test_score=float(np.mean(q)), test_ktok=float(c.sum()),
                         test_mean_utility=float(np.mean(r*q-c)), aware=aware(test,y,a,M),aware_control=aware(test,y,a,np.tile(TRUTH,(N,1))),accuracy=acc,
                         identity_same_settings=same, accuracy_loss=same-acc,
                         test_gains="|".join(map(str, test_gap))))
    _write(out / "learning_endpoints.csv", rows)
    summary = []
    grouping = ("method", "start", "reward")
    fields = [name for name in rows[0] if name not in
              (*grouping, "stream", "actions", "maps", "test_gains", "stopped_stable")]
    for group in dict.fromkeys(tuple(row[x] for x in grouping) for row in rows):
        subset = [row for row in rows if tuple(row[x] for x in grouping) == group]
        summary.append(dict(**dict(zip(grouping, group)), streams=len(subset),
                            **{x: float(np.mean([row[x] for row in subset])) for x in fields}))
    _write(out / "learning_summary.csv", summary)
    (out / "learning_settings.json").write_text(json.dumps(dict(
        seed=SEED, streams=STREAMS, starts=STARTS, rewards=REWARDS, cap_sweeps=SWEEPS,
        rounds=ROUNDS, batch=BATCH, uniform_exploration=EXPLORE, tolerance=TOL,
        sample_design="Matched streams across rewards and starts, descriptive replay only",
        cost="upper kTok, input plus output", lower_cost_sensitivity=False,
        numpy=np.__version__, train_questions=cal[0][0].shape[-1],
        eval_questions=test[0][0].shape[-1]), indent=2) + "\n")
    return summary
