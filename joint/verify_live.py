"""Reproduce the live pilot from parsed audit records, offline and stdlib only.

Usage: python verify_live.py live
Checks chosen-action probabilities and compatibility with common uniforms,
without regenerating NumPy's random sequence or remeasuring provider charges.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

# Native menu size, output cap and frozen per-million input/output tariffs.
MODELS = {"gpt-5-nano": (4, 16384, .05, .4), "qwen3.5-flash": (5, 8192, .065, .26),
          "deepseek-v4.1-flash": (2, 16384, .3, 1.2)}
METHODS = ["excess", "agreement", "flat", "fixed_min", "fixed_max"]


def check(row, **expected):
    for k, v in expected.items():
        assert abs(float(row[k])-v) < 1e-9, (k, row[k], v)


def verify(root):
    def read(name):
        path = root / (name + ".csv")
        if not path.exists():
            path = root / "verification" / path.name
        with path.open(newline="") as f:
            return list(csv.DictReader(f))

    p = json.loads((root / "online_protocol.json").read_text())
    assert p["methods"] == METHODS and p["models"] == list(MODELS)
    check(p, runs=5, rounds=15, batch=7, reward=32, gamma=.2, primary_budget=1)
    ids = p["task_hashes"]
    assert len(set(ids)) == len(ids) == 525 and p["seeds"] == list(range(42, 47))
    order = {h: j for j, h in enumerate(ids)}
    calls, status = {}, Counter()
    for x in read("audited_assignments"):
        j, m, i = order[x["task_hash"]], x["method"], x["model"]
        check(x, run=j//105, round=(j % 105)//7)
        assert (j, m, i) not in calls
        calls[j, m, i] = x
        status[x["status"]] += 1
        assert -1 <= int(x["answer"]) < 10 and (int(x["answer"]) >= 0) == (x["status"] == "ok")
        assert 0 <= float(x["guard_charge_usd"]) <= float(x["reserve_usd"])+1e-9
        if x["status"] == "unknown_failure":
            check(x, guard_charge_usd=float(x["reserve_usd"]))
    assert len(calls) == 7875 and status == {"ok": 7706, "invalid_answer": 158, "unknown_failure": 11}
    print(len(calls), "attempts", dict(status))

    # Scores and decisions use no gold labels. Recover input allowance from the
    # documented reservation formula, with the original 10% guard margin.
    traj = read("trajectories")
    log = {(int(x["run"]), x["method"], int(x["round"]), x["model"]): x for x in traj}
    assert len(log) == len(traj) == 1125
    choices, intervals = {}, {}
    for run in range(5):
        for m in METHODS:
            for i, (k, cap, inp, out) in MODELS.items():
                w = [0.] * k
                for t in range(15):
                    start = 105*run + 7*t
                    batch = range(start, start+7)
                    rows = [calls[j, m, i] for j in batch]
                    a, = {int(x["action_index"]) for x in rows}
                    assert 0 <= a < k
                    choices[run, m, t, i] = a
                    cost = mean(float(x["cost_upper_ktok"]) for x in rows)
                    ans = [int(x["answer"]) for x in rows]
                    same = cross = 0
                    for peer in MODELS:
                        if peer == i:
                            continue
                        for q, x in enumerate(ans):
                            for v, j in enumerate(batch):
                                if x >= 0 and x == int(calls[j, m, peer]["answer"]):
                                    same += q == v
                                    cross += q != v
                    score = {"agreement": same/14, "excess": same/14-cross/84}.get(m, 0.)
                    utility = 32*score - cost
                    z = sum(map(math.exp, w))
                    prob = [.8*math.exp(b)/z + .2/k for b in w]
                    check(log[run, m, t, i], action_index=a, seed=42+run, probability=prob[a],
                          score=score, mean_ktok_upper=cost, utility_lower=utility,
                          normalized_action=a/(k-1), validity=mean(x >= 0 for x in ans))
                    if m in ("fixed_min", "fixed_max"):
                        assert a == (0 if m == "fixed_min" else k-1)
                        continue
                    lo, hi = intervals.get((run, t, i), (0., 1.))
                    lo, hi = max(lo, sum(prob[:a])), min(hi, sum(prob[:a+1]))
                    assert lo < hi
                    intervals[run, t, i] = lo, hi
                    allowance = mean((float(x["reserve_usd"])*1e6/1.1-cap*out)/inp for x in rows)
                    loss = (32-utility)/(64+(cap+allowance)/1000)
                    assert 0 <= loss <= 1
                    w[a] -= .2*loss/(k*prob[a])
    print("Reproduced 1,125 recorded decisions, scores, utilities and chosen probabilities.")

    gold = {}
    for (j, m, i), x in calls.items():
        y = int(x["gold"])
        assert 0 <= y < 10 and gold.setdefault(j, y) == y
    results = {}
    for row in read("verified_budget_quality"):
        run, m, limit = int(row["run"]), row["method"], float(row["budget_usd"])
        jobs = [calls[j, m, i] for j in range(105*run, 105*(run+1)) for i in MODELS]
        kept, spent = [], 0.
        for x in jobs:
            if spent + float(x["reserve_usd"]) > limit + 1e-12:
                break
            spent += float(x["guard_charge_usd"])
            kept.append(int(x["answer"]))
        count, correct = len(kept)//3, 0
        for j in range(count):
            votes = Counter(b for b in kept[3*j:3*j+3] if b >= 0)
            if votes:
                correct += min(votes, key=lambda b: (-votes[b], b)) == gold[105*run+j]
        check(row, correct_tasks=correct, complete_tasks=count, guard_spent_usd=spent,
              accuracy=correct/105, completed_task_fraction=count/105, attempted_accuracy=correct/count,
              valid_report_fraction=sum(b >= 0 for b in kept)/315, workload_n=105,
              kept_calls=len(kept), full_trajectory_calls=315,
              full_trajectory_guard_usd=sum(float(x["guard_charge_usd"]) for x in jobs))
        assert (run, m, limit) not in results
        results[run, m, limit] = correct, count, spent
    assert len(results) == 150
    print("Policy       $1 correct / accuracy / mean spend     $0.25 accuracy / coverage")
    for m in METHODS:
        high = [results[r, m, 1.] for r in range(5)]
        low = [results[r, m, .25] for r in range(5)]
        assert all(x[1] == 105 for x in high)
        total = sum(x[0] for x in high)
        print(f"{m:12} {total}/525  {total/525:.2%}  {mean(x[2] for x in high):.6f} USD"
              f"         {sum(x[0] for x in low)/525:.2%}   {sum(x[1] for x in low)/525:.1%}")
    counts = {}
    for row in read("paired_action_choices"):
        r, m = int(row["run"]), row["comparator"]
        n = sum(choices[r,m,t,i] != choices[r,"excess",t,i] for i in MODELS for t in range(15))
        check(row, different_actions=n, total_decisions=45)
        counts[r,m] = n
    assert len(counts) == 20
    for m in ("agreement", "flat"):
        ds = [counts[r,m] for r in range(5)]
        diff = [results[r,"excess",1][0] - results[r,m,1][0] for r in range(5)]
        assert sum(ds) == 3 and sum(diff) == (1 if m == "agreement" else -1)
        print(f"Excess vs {m}: {ds} different settings ({sum(ds)}/225), "
              f"{diff} correct-answer differences ({sum(diff):+d} overall)")
    print("All recorded comparisons passed.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so checks remain enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("live", type=Path)
    verify(parser.parse_args().live)
