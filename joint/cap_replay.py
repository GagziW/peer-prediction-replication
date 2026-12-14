"""One-pass controller replay on matched paid responses, without answer keys.

A trajectory gets only the two chosen settings and the reference on a check.
Each cap uses the same low calls. All starts share the workload's random draws.
The public entry point is replay(bank, workloads). Run this module for the
offline self-check, which needs just NumPy and the adjacent controller.py.
"""
import math
from numbers import Integral

import numpy as np

if __package__:
    from . import controller as ctl
else:
    import controller as ctl


BATCH, ROUNDS = 4, 12
SIZE = BATCH * ROUNDS
CAPS = ("short", "long")
STARTS = ("identity", "near_pairs", "near_truth", "permutations", "iid")
VARIANTS = ("low1", "low2", "short1", "short2", "long1", "long2")


def _initial(w, start):
    """Same construction as controller._initial, crossing starts with workloads."""
    rng = ctl._rng(w, 0, 1)
    first = rng.integers(2, size=2)
    shape = (2, ctl.L)
    if start == "identity":
        maps = np.tile(ctl.I, (2, 1))
    elif start in ("near_truth", "near_pairs"):
        base = ctl.I if start == "near_truth" else 2 * (ctl.I // 2)
        disturbed = rng.random(shape).argsort(axis=-1) < 2
        maps = (base + disturbed * rng.integers(1, ctl.L, size=shape)) % ctl.L
    elif start == "permutations":
        maps = rng.random(shape).argsort(axis=-1)
    elif start == "iid":
        maps = rng.integers(ctl.L, size=shape)
    else:
        raise ValueError(f"Unknown start {start}")
    return first, maps


def _decide(w, arm, t, first, initial, past):
    """past[i] contains only voter i's own earlier feedback in this trajectory."""
    if arm == "minimum":
        return ctl.decide(w, arm, [])
    if t < 2:
        return dict(actions=(first if t == 0 else 1-first).tolist(), maps=initial.tolist())
    rng = ctl._rng(w, t, 2)
    explore = rng.random(2) < ctl.EXPLORE
    draws = rng.integers(2, size=2)
    moves = [ctl._agent(past[i], initial[i], explore[i], draws[i]) for i in range(2)]
    return dict(actions=[a for a, _ in moves], maps=[m for _, m in moves])


def _call(bank, index, variant):
    cell = bank[index, variant]
    answer, ktok, usd = cell["answer"], cell["ktok"], cell["usd"]
    if (isinstance(answer, bool) or not isinstance(answer, Integral)
            or not -1 <= answer < ctl.L
            or not all(math.isfinite(x) and x >= 0 for x in (ktok, usd))):
        raise ValueError(f"Invalid record at {(index, variant)}")
    return int(answer), float(ktok), float(usd)


def _trajectory(bank, w, cap, start, arm):
    """One history per voter, reset at every workload, cap, start and arm."""
    first, initial = _initial(w, "identity" if arm == "minimum" else start)
    past = [[], []]
    previous = None
    for t in range(ROUNDS):
        decision = _decide(w, arm, t, first, initial, past)
        actions = decision["actions"]
        offset = w * SIZE + t * BATCH
        indices = range(offset, offset+BATCH)
        calls = [[_call(bank, j, (cap if a else "low") + str(i+1)) for j in indices]
                 for i, a in enumerate(actions)]
        answers = [[x[0] for x in voter] for voter in calls]
        costs = [[x[1] for x in voter] for voter in calls]
        checked = arm != "minimum" and ctl.check(w, t)
        refs = [_call(bank, j, "ref") for j in indices] if checked else []
        ref = [x[0] for x in refs] if checked else None
        row = ctl.settle(w, arm, t, decision, answers, costs, ref)
        if arm != "minimum":
            for i in range(2):
                past[i].append(row["feedback"][i])
        # Reset only the map on these same calls. No diagnostic enters past.
        fixed = dict(actions=actions, maps=initial.tolist())
        baseline = (row if fixed == decision else
                    ctl.settle(w, arm, t, fixed, answers, costs, ref))
        switches = 0 if t < 2 else sum(a != b for a, b in zip(actions, previous, strict=True))
        previous = actions
        for slot, j in enumerate(indices):
            voter_ktok = math.fsum(x[slot][1] for x in calls)
            voter_usd = math.fsum(x[slot][2] for x in calls)
            yield dict(index=j, workload=w, round_index=t, slot=slot, cap=cap,
                       start=start, arm=arm, checked=checked, actions=actions.copy(),
                       high=sum(actions), switches=switches,
                       answers=[z[slot] for z in answers],
                       reports=[z[slot] for z in row["reports"]],
                       initial_reports=[z[slot] for z in baseline["reports"]],
                       prediction=row["predictions"][slot], unchanged=row["unchanged"][slot],
                       initial_prediction=baseline["predictions"][slot],
                       voter_ktok=voter_ktok, voter_usd=voter_usd,
                       ktok=voter_ktok + (refs[slot][1] if checked else 0.),
                       usd=voter_usd + (refs[slot][2] if checked else 0.))


def replay(bank, workloads):
    """Return one row per item per trajectory for completed workloads.

    workloads is a count starting at zero or an iterable of distinct indices.
    bank[index, variant] supplies answer (-1 for missing), ktok and usd, using
    booked fallbacks for missing meters. index = 48*w + 4*t + slot. Voter
    variants are low1/2, short1/2 and long1/2. Checks also require ref.

    Integrate ties on reports, answers or initial_reports for the played,
    forced or initial-map diagnostic. The singular prediction, unchanged and
    initial_prediction instead use realized tie draws. high and switches count
    voters per batch, repeated across its four items. Sum once (slot == 0)
    and divide by two times the eligible rounds for rates. Switches begin
    with the transition into round three. ktok and usd include the check if
    used. These are replay costs, not additional charges. Minimum repeats
    across starts and caps as a shared control.
    """
    if isinstance(workloads, Integral):
        if isinstance(workloads, bool) or workloads <= 0:
            raise ValueError("Provide at least one complete workload")
        workloads = range(workloads)
    ids = list(workloads)
    if (not ids or any(isinstance(w, bool) or not isinstance(w, Integral) or w < 0 for w in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Expected distinct nonnegative workload indices")
    rows = []
    for value in ids:
        w = int(value)
        for cap in CAPS:
            for start in STARTS:
                for arm in ctl.ARMS:
                    rows.extend(_trajectory(bank, w, cap, start, arm))
        # Verify even unchosen cells exist only after all choices are fixed.
        for j in range(w*SIZE, (w+1)*SIZE):
            for variant in VARIANTS:
                if (j, variant) not in bank:
                    raise ValueError(f"Incomplete workload at {(j, variant)}")
    return rows


def selfcheck():
    """Only deterministic synthetic data. No service access or evaluation key."""
    for w in range(16):
        start = ctl.STARTS[w % len(ctl.STARTS)]
        first, maps = _initial(w, start)
        np.testing.assert_array_equal(first, ctl._initial(w)[0])
        np.testing.assert_array_equal(maps, ctl._initial(w)[1])
    rng = np.random.default_rng(42)
    bank = {}
    for j in range(SIZE):
        for v in VARIANTS + (("ref",) if ctl.check(0, j//BATCH) else ()):
            bank[j, v] = dict(answer=int(rng.integers(-1, ctl.L)),
                              ktok=float(rng.random()), usd=.001)
    rows = replay(bank, 1)
    assert len(rows) == SIZE * len(CAPS) * len(STARTS) * len(ctl.ARMS)
    for r in rows:
        if r["arm"] == "minimum":
            assert r["reports"] == r["answers"] == r["initial_reports"]
            assert not r["checked"] and not r["high"] and not r["switches"]
        if r["start"] == "identity":
            assert r["initial_reports"] == r["answers"]
        if r["round_index"] < 2:
            assert r["reports"] == r["initial_reports"] and not r["switches"]
        assert r["usd"] == .002 + .001*r["checked"]
    # Reconstruct the original controller's complete history at its assigned start.
    history = []
    first, maps = _initial(0, ctl.STARTS[0])
    past = [[], []]
    for t in range(ROUNDS):
        d = ctl.decide(0, "private", history)
        assert _decide(0, "private", t, first, maps, past) == d
        batch = [r for r in rows if r["arm"] == "private" and r["start"] == ctl.STARTS[0]
                 and r["cap"] == "short" and r["round_index"] == t]
        cells = [[bank[r["index"], ("short" if a else "low") + str(i+1)] for r in batch]
                 for i, a in enumerate(d["actions"])]
        ref = [bank[r["index"], "ref"]["answer"] for r in batch] if ctl.check(0, t) else None
        result = ctl.settle(0, "private", t, d,
                            [[c["answer"] for c in x] for x in cells],
                            [[c["ktok"] for c in x] for x in cells], ref)
        assert [r["reports"] for r in batch] == np.array(result["reports"]).T.tolist()
        history.append(result)
        for i in range(2):
            past[i].append(result["feedback"][i])
    # Changing the last batch preserves all earlier rows and its own decisions.
    other = {k: (v if k[0] < SIZE-BATCH else dict(answer=-1, ktok=12., usd=.05))
             for k, v in bank.items()}
    for a, b in zip(rows, replay(other, [0]), strict=True):
        assert a["actions"] == b["actions"]
        if a["round_index"] < ROUNDS-1:
            assert a == b
    return True


if __name__ == "__main__":
    print("Synthetic replay checks passed" if selfcheck() else "Checks failed")
