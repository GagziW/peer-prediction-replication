"""Post hoc reporting-menu and check-reward sensitivity on the matched panel."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np

from . import cap_audit, cap_replay, controller as ctl
from .cap_analysis import CELLS, _half
from .cap_orders import CORE, SEED, SIZE, bundle
from .cap_replay import BATCH


# Per arm and workload, in hundred-millionths of a dollar, as in trial two.
ALLOWANCE = 45_385_884
CASES = (("private", 32, False), ("ordinary", 32, False),
         ("audit", 32, False), ("audit", 160, False),
         ("audit", 32, True), ("minimum", 32, False))


def restricted(past, initial, explore, draw):
    """Choose one whole map per setting from this agent's own history."""
    # Argmax breaks ties in favor of the initial rule, then the earliest
    # cyclic shift (including identity), then withholding every report.
    rules = [initial] + [(ctl.I + k) % ctl.L for k in range(ctl.L)]
    rules.append(-np.ones_like(ctl.I))
    denominators = {x["denominator"] for x in past}
    assert len(denominators) == 1
    denominator = denominators.pop()
    values, winners = [], []
    for action in (0, 1):
        history = [x for x in past if x["action"] == action]
        assert history
        totals = sum(np.asarray(x["numerators"]) for x in history)
        scores = [totals[ctl.I, rule].sum() for rule in rules[:-1]] + [0]
        winners.append(rules[int(np.argmax(scores))])
        cost = sum(x["mean_cost_ktok"] for x in history)
        values.append((ctl.R * (max(scores) / denominator) - cost) / len(history))
    a = int(draw) if explore else int(values[1] > values[0])
    return a, winners[a].astype(int).tolist()


def prefix(trajectory, reserves):
    """Keep the original decisions up to the first unaffordable batch."""
    used = 0
    for offset in range(0, SIZE, BATCH):
        batch = trajectory[offset:offset+BATCH]
        bound = 0
        for row in batch:
            prices = reserves[row["index"]]
            for voter, action in enumerate(row["actions"], 1):
                variant = (row["cap"] if action else "low") + str(voter)
                bound += prices[variant]
            # Reserve the reference before the check draw, then book only
            # the calls actually used on this path.
            if row["arm"] != "minimum":
                bound += prices["ref"]
        if used + bound > ALLOWANCE:
            return trajectory[:offset]
        fee = sum(round(row["usd"] * 1e8) for row in batch)
        assert fee <= bound
        used += fee
    return trajectory


def freeze(bank, tasks):
    """Replay the same warm-up and paired random draws in each treatment."""
    reserves = [{x["variant"]: x["reserve"] for x in bundle(i, t["bytes"])}
                for i, t in enumerate(tasks[:CORE*SIZE])]
    original = ctl._agent, ctl.R, ctl.check
    frozen = []
    try:
        for menu, agent in (("unrestricted", original[0]), ("restricted", restricted)):
            ctl._agent = agent
            for arm, reward, full in CASES:
                # Direct minimum ignores the reporting menu.
                if arm == "minimum" and menu == "restricted":
                    continue
                ctl.R = reward
                ctl.check = (lambda w, t: True) if full else original[2]
                for cap, start in CELLS:
                    paths = [list(cap_replay._trajectory(bank, w, cap, start, arm))
                             for w in range(CORE)]
                    for budgeted in (False, True):
                        groups = [prefix(g, reserves) for g in paths] if budgeted else paths
                        frozen.append((menu, cap, start, arm, reward, full, budgeted, groups))
    finally:
        ctl._agent, ctl.R, ctl.check = original
    return frozen


def evaluate(frozen, keys):
    """Use all assigned questions as the denominator, even after a stop."""
    for menu, cap, start, arm, reward, full, budgeted, groups in frozen:
        seq = [row for group in groups for row in group]
        points = [sum(_half(x["reports"], keys[x["index"]]) for x in g) / 2
                  for g in groups]
        yield dict(menu=menu, cap=cap, start=start, arm=arm, reward=reward,
                   all_checked=full, budgeted=budgeted, served=len(seq),
                   accuracy=sum(points) / (CORE * SIZE),
                   ktok_per_assignment=math.fsum(x["ktok"] for x in seq) / (CORE * SIZE),
                   replay_usd=math.fsum(x["usd"] for x in seq),
                   high_count=sum(x["high"] for x in seq if x["slot"] == 0),
                   **{f"credit_{w}": value for w, value in enumerate(points)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=[SEED], required=True)
    args = p.parse_args()
    assert (ctl.SEED, ctl.R, ctl.CHECK_RATE) == (args.seed, 32, .2)
    panel = json.loads(gzip.decompress((args.data / "panel.json.gz").read_bytes()))
    lock = json.loads((args.data / "panel_lock.json").read_bytes())
    assert cap_audit.digest(cap_audit.encoded(panel)) == lock["panel_sha256"]
    bank, _, n, paid = cap_audit.verify(panel)
    assert n == lock["items"] >= CORE * SIZE and paid == lock["booked_units"]
    frozen = freeze(bank, panel["tasks"])
    keys = json.loads((args.data / "panel_keys.json").read_bytes())
    rows = list(evaluate(frozen, keys))
    assert len(rows) == 88
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "sensitivity.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Post hoc sensitivity rows", len(rows), "seed", args.seed)


if __name__ == "__main__":
    main()
