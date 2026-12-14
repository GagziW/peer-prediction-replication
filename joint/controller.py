"""Deterministic, label-free two-player controller and trusted batch scorer.

Commit decide() before the batch, then reveal check() for non-minimum arms.
Use settle() with per-call kilotoken costs and append its JSON-safe result
to this arm's own chronological history. Only the scorer handles codebooks.
All indices are zero-based. Missing answers and withholding are -1.
"""
import math
import numpy as np


SEED, R, L = 42, 32, 10
EXPLORE, CHECK_RATE = .2, .2
ARMS = ("private", "ordinary", "audit", "minimum")
STARTS = ("near_truth", "near_pairs", "permutations", "iid")
I = np.arange(L, dtype=np.int64)


def _rng(workload, t, purpose):
    """Separate paired randomness by purpose and time, never by treatment."""
    if any(not isinstance(x, (int, np.integer)) or x < 0 for x in (workload, t)):
        raise ValueError("Workload and round must be nonnegative integer indices")
    return np.random.default_rng([SEED, purpose, int(workload), int(t)])


def check(workload: int, round_index: int) -> bool:
    """One common Bernoulli draw per batch. The fixed minimum never uses it."""
    return bool(_rng(workload, round_index, 731).random() < CHECK_RATE)


def _initial(workload):
    rng = _rng(workload, 0, 1)
    first = rng.integers(2, size=2)
    kind = workload % len(STARTS)
    if kind < 2:
        base = I if kind == 0 else 2*(I//2)
        disturbed = rng.random((2,L)).argsort(axis=-1) < 2
        maps = (base + disturbed*rng.integers(1,L,size=(2,L))) % L
    elif kind == 2:
        maps = rng.random((2,L)).argsort(axis=-1)
    else:
        maps = rng.integers(L, size=(2,L))
    return first, maps


def _agent(past, initial, explore, draw):
    """Consume only one agent's played-setting feedback. No peer observations."""
    # Equal weight per past round. A common denominator keeps exact ties even
    # when batch lengths vary. Python integers avoid overflow in the LCM.
    visits = [0, 0]
    cost = [0., 0.]
    total = np.zeros((2, L, L), dtype=object)
    den = math.lcm(*(x["denominator"] for x in past))
    for x in past:
        a = x["action"]
        visits[a] += 1
        cost[a] += x["mean_cost_ktok"]
        total[a] += np.asarray(x["numerators"], dtype=object)*(den//x["denominator"])
    if min(visits) < 1:
        raise ValueError("Each learner must visit both native settings in warm-up")
    best = np.maximum(0, total.max(axis=2))
    utility = [(R*(sum(best[a])/den)-cost[a])/visits[a] for a in range(2)]
    a = int(draw) if explore else int(utility[1] > utility[0])
    incumbent = total[a, I, initial]
    # Preserve the initial output when optimal. Otherwise take the first
    # maximizing positive entry, or withhold for a zero maximum.
    winner = np.where(best[a] > 0, total[a].argmax(axis=1), -1)
    mapping = np.where(incumbent == best[a], initial, winner)
    return a, mapping.astype(int).tolist()


def decide(workload: int, arm: str, history: list) -> dict:
    """Return actions and all rows of the two maps before the check is drawn."""
    if arm not in ARMS:
        raise ValueError(f"Unknown treatment {arm}")
    t = len(history)
    for j, record in enumerate(history):
        if (record["workload"], record["arm"], record["round_index"]) != (workload,arm,j):
            raise ValueError("History must be a contiguous prefix of this workload and arm")
    if arm == "minimum":
        return {"actions": [0, 0], "maps": [I.tolist(), I.tolist()]}
    first, initial = _initial(workload)
    if t < 2:
        return {"actions": (first if not t else 1-first).tolist(), "maps": initial.tolist()}
    rng = _rng(workload, t, 2)
    explore = rng.random(2) < EXPLORE
    draws = rng.integers(2, size=2)
    choices = [_agent([record["feedback"][i] for record in history],
                      initial[i], explore[i], draws[i]) for i in range(2)]
    return {"actions": [a for a, _ in choices], "maps": [m for _, m in choices]}


def _indices(data, shape, low=-1, high=L):
    x = np.asarray(data)
    if x.shape != shape or x.dtype.kind not in "iu" or (x < low).any() or (x >= high).any():
        raise ValueError(f"Expected integers of shape {shape} from {low} through {high-1}")
    return x.astype(np.int64)


def _vote(votes, u):
    """A common uniform selects among sorted tied valid outputs."""
    low, high = votes.min(axis=0), votes.max(axis=0)
    return np.where((low >= 0) & (u < .5), low, high).tolist()


def _direct(reports, peers):
    """Explicit ordered pairs in canonical space, independently of local codes."""
    b = reports.shape[1]
    result = np.zeros(2, dtype=np.int64)
    for t in range(b):
        x = reports[:, t, None]
        match = ((x == peers)*L-1)*((x >= 0) & (peers >= 0))
        result += b*match[:,t]-match.sum(axis=1)
    return result


def _table(local, inverse, peers):
    """Sum over private inputs. The tested report at t always uses key t."""
    b = local.shape[1]
    hot = (peers[...,None] == I).astype(np.int64)
    contrast = b*hot - hot.sum(axis=1, keepdims=True)
    centered = L*contrast - contrast.sum(axis=2, keepdims=True)
    local_rewards = np.take_along_axis(centered, inverse, axis=2)
    return (local[:,None,:] == I[None,:,None]).astype(np.int64) @ local_rewards


def settle(workload: int, arm: str, round_index: int, decision: dict,
           answers: list[list[int]], costs: list[list[float]], ref: list[int] | None) -> dict:
    """Decode and vote first, then compute centered feedback on assigned calls.

    The third model supplies a canonical reference on checked batches only,
    always excluded from voting. On unchecked batches zero feedback still
    counts as one visit and the full cost of the played setting is charged.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown treatment {arm}")
    if len(answers) != 2 or len(answers[0]) < 2:
        raise ValueError("Centered agreement requires two players and at least two questions")
    b = len(answers[0])
    z = _indices(answers, (2,b))
    a = _indices(decision["actions"], (2,), 0, 2)
    F = _indices(decision["maps"], (2,L))
    c = np.asarray(costs, dtype=float)
    if c.shape != z.shape or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("Supply finite nonnegative costs in kilotokens, one per call")
    if arm == "minimum" and (a.any() or (F != I).any()):
        raise ValueError("Minimum controls must pass through both minimum-setting answers")
    checked = arm != "minimum" and check(workload, round_index)
    if checked != (ref is not None):
        raise ValueError("Only a checked batch requires reference answers, including missing values")

    # An independent uniform code for each player and task after inference.
    codes = np.broadcast_to(I, (2,b,L))
    if arm == "private":
        codes = _rng(workload, round_index, 3).permuted(codes, axis=-1)
    inverse = codes.argsort(axis=-1)
    i, t = np.arange(2)[:,None], np.arange(b)[None,:]
    local = np.where(z < 0, -1, codes[i,t,z])
    sent = np.where(local < 0, -1, F[i,local])
    reports = np.where(sent < 0, -1, inverse[i,t,sent])
    np.testing.assert_array_equal(np.where(local < 0, -1, inverse[i,t,local]), z)
    u = _rng(workload, round_index, 4).random(b)
    predictions, unchanged = _vote(reports,u), _vote(z,u)

    if checked:
        peers = np.broadcast_to(_indices(ref,(b,)), (2,b))
    elif arm in ("private", "ordinary"):
        peers = reports[::-1]
    else:
        peers = np.full_like(reports, -1)
    den = L*b*(b-1)
    table = _table(local, inverse, peers)
    actual = (table*(F[...,None] == I)).sum(axis=(1,2))
    np.testing.assert_array_equal(actual, _direct(reports, peers))
    if not checked and arm in ("audit", "minimum"):
        np.testing.assert_array_equal(table, np.zeros_like(table))
    scores = actual/den
    means = c.mean(axis=1)
    feedback = [dict(action=int(a[j]), numerators=table[j].tolist(),
                     denominator=den, mean_cost_ktok=float(means[j])) for j in range(2)]
    return dict(workload=int(workload), arm=arm, round_index=int(round_index), checked=checked,
                actions=a.tolist(), maps=F.tolist(), reports=reports.tolist(),
                predictions=predictions, unchanged=unchanged, feedback=feedback,
                scores=scores.tolist(), utilities=(R*scores-means).tolist())


def selfcheck():
    """Offline deterministic tests. No calls, credentials or benchmark inputs."""
    import json
    checked = next(t for t in range(1000) if check(0,t))
    unchecked = next(t for t in range(1000) if not check(0,t))
    for w in range(4):
        histories = {name: [] for name in ARMS}
        for t, b in enumerate((2, 7, 3, 5, 9)):
            x = _rng(w,t,5).integers(-1,L,size=(2,b)).tolist()
            costs = _rng(w,t,6).random((2,b)).tolist()
            ref = _rng(w,t,7).integers(-1,L,size=b).tolist()
            moves = {arm:decide(w,arm,h) for arm,h in histories.items()}
            if t < 2 and not all(moves[d] == moves["private"] for d in ARMS[:3]):
                raise AssertionError("Unpaired initialization")
            for arm, h in histories.items():
                target = ref if arm != "minimum" and check(w,t) else None
                row = settle(w,arm,t,moves[arm],x,costs,target)
                if row != settle(w,arm,t,moves[arm],x,costs,target):
                    raise AssertionError("Nondeterministic settlement")
                h.append(json.loads(json.dumps(row,allow_nan=False)))
    # Exhaustively check each local output as a constant map in both branches.
    x = [[0,2,-1,7,7],[2,2,3,7,-1]]
    for t in (checked, unchecked):
        for d in range(-1,L):
            rule = dict(actions=[0,1],maps=[[d]*L,I.tolist()])
            settle(0,"private",t,rule,x,[[.25]*5]*2,[3,2,2,7,-1] if t == checked else None)
    if _vote(np.array([[-1,-1,2,3,5],[1,-1,2,7,3]]),np.array([0,0,0,.2,.9])) != [1,-1,2,3,5]:
        raise AssertionError("Invalid tie or missing-vote handling")
    return True
