"""Verify the frozen prospective trial, then score the eight matched workloads.

Run with python -m joint.analysis --data TRIAL_DIR --out OUTPUT_DIR.
No prompts, provider access, or fitting to evaluation labels are needed.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np

if __package__:
    from . import controller as ctl
else:
    import controller as ctl


WORKLOADS, ROUNDS, BATCH = 8, 8, 4
ASSIGNED = ROUNDS * BATCH
PRIMARY = "private"
CONTROLS = ("ordinary", "audit", "minimum")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ratio(num, den):
    return float(num / den) if den else None


def mean(values):
    observed = [v for v in values if v is not None]
    return ratio(math.fsum(observed), len(observed))


def diagnostic(w, arm, t, history, decision, row):
    """Local comparisons at the realized history, never simulated future paths."""
    initial = history[0]["maps"]
    # Keep actions, inputs and (under private codes) the same question keys.
    # Only the map is reset. This alternative never enters the observed history.
    frozen = ctl.settle(w, arm, t, dict(actions=decision["actions"], maps=initial),
                        row["answers"], row["costs"], row["ref"])
    result = dict(initial_reports=frozen["reports"], greedy=[0, 0],
                  cheapest=[0, 0], exploration=[False, False])
    if arm != "minimum":
        rng = ctl._rng(w, t, 2)
        result["exploration"] = (rng.random(2) < ctl.EXPLORE).tolist()
        for i in range(2):
            past = [record["feedback"][i] for record in history]
            result["greedy"][i] = ctl._agent(past, np.array(initial[i]), False, 0)[0]
            # Strip the agreement reward but retain this agent's actual visits.
            costs, visits = [0., 0.], [0, 0]
            for obs in past:  # Accumulate in the controller's original order.
                a = obs["action"]
                costs[a] += obs["mean_cost_ktok"]
                visits[a] += 1
            result["cheapest"][i] = int(costs[1]/visits[1] < costs[0]/visits[0])
    return result


def verify(rows):
    """Replay all decisions from each arm's own prefix before opening the key."""
    require(ctl.SEED == 42 and ctl.L == 10, "Unexpected controller configuration")
    index = {}
    for row in rows:
        w, t, arm = key = row["workload"], row["round_index"], row["arm"]
        require(type(w) is int and type(t) is int and type(row["served"]) is bool,
                f"Bad indices or served flag at {key}")
        require(0 <= w < WORKLOADS and 0 <= t < ROUNDS and arm in ctl.ARMS,
                f"Unexpected assignment at {key}")
        require(key not in index, f"Duplicate assignment at {key}")
        hashes = row["hashes"]
        require(isinstance(hashes, list) and len(hashes) == BATCH and
                all(isinstance(h, str) and h for h in hashes), f"Invalid question IDs at {key}")
        charge = row["charge"]
        require(type(charge) in (float, int) and math.isfinite(charge) and charge >= 0,
                f"Invalid charge at {key}")
        index[key] = row
    require(len(index) == WORKLOADS * ROUNDS * len(ctl.ARMS), "Incomplete assignment grid")

    ids, runs = set(), {}
    for w in range(WORKLOADS):
        for t in range(ROUNDS):
            tasks = index[w, t, PRIMARY]["hashes"]
            require(len(set(tasks)) == BATCH and ids.isdisjoint(tasks),
                    f"Repeated question in workload {w}, round {t}")
            require(all(index[w, t, a]["hashes"] == tasks for a in ctl.ARMS),
                    f"Unmatched question order in workload {w}, round {t}")
            ids.update(tasks)
        for arm in ctl.ARMS:
            history, batches, charges = [], [], []
            for t in range(ROUNDS):
                row = index[w, t, arm]
                key = (w, t, arm)
                charges.append(row["charge"])
                if not row["served"]:
                    require(row.get("record") is None, f"Settlement on unserved batch {key}")
                    if row.get("decision") is not None:
                        require(t == len(history) and row["decision"] == ctl.decide(w, arm, history),
                                f"Unverified stopping decision at {key}")
                    continue
                require(t == len(history), f"Service resumed after stopping at {key}")
                decision = ctl.decide(w, arm, history)
                require(row["decision"] == decision, f"Decision mismatch at {key}")
                require(np.shape(row["answers"]) == (2, BATCH), f"Invalid answer shape at {key}")
                record = ctl.settle(w, arm, t, decision, row["answers"], row["costs"], row["ref"])
                require(row["record"] == record, f"Settlement mismatch at {key}")
                diag = diagnostic(w, arm, t, history, decision, row) if t >= 2 else None
                batches.append((row, record, diag))
                history.append(record)
            runs[w, arm] = (batches, math.fsum(charges))
    return ids, runs


def half_points(votes, labels):
    """Twice the expected correct count with uniform ties and two voters."""
    # With one valid report it gets both half-points. No valid report earns zero.
    valid = (votes >= 0).sum(axis=0)
    correct = (votes == labels).sum(axis=0)
    return int(np.where(valid == 1, 2 * correct, correct).sum())


def workload(w, arm, run, labels):
    batches, usd = run
    served = len(batches) * BATCH
    hits = forced = initial = realized = forced_realized = ties = voted = checks = 0
    valid, forwarded = [0, 0], [0, 0]
    high = withheld = post_high = switches = changed_rows = changed_inputs = 0
    greedy_high = greedy_switches = explore = reward_changes = 0
    previous_greedy = None
    for t, (row, rec, diag) in enumerate(batches):
        y = np.array([labels[h] for h in row["hashes"]])
        z, votes = np.asarray(row["answers"]), np.asarray(rec["reports"])
        hits += half_points(votes, y)
        forced += half_points(z, y)
        initial += half_points(votes if t < 2 else np.asarray(diag["initial_reports"]), y)
        realized += int(np.sum(np.asarray(rec["predictions"]) == y))
        forced_realized += int(np.sum(np.asarray(rec["unchanged"]) == y))
        voted += int((votes >= 0).any(axis=0).sum())
        ties += int(((votes >= 0).all(axis=0) & (votes[0] != votes[1])).sum())
        checks += int(rec["checked"])
        period = int(t >= ROUNDS // 2)
        valid[period] += int((z >= 0).sum())
        forwarded[period] += int(((z >= 0) & (votes == z)).sum())
        withheld += int(((z >= 0) & (votes < 0)).sum())
        high += sum(rec["actions"])
        if t < 2:
            continue
        post_high += sum(rec["actions"])
        switches += int(np.sum(np.array(rec["actions"]) != batches[t-1][1]["actions"]))
        changed_rows += int(np.sum(np.array(rec["maps"]) != batches[0][1]["maps"]))
        changed_inputs += int(np.sum((z >= 0) & (votes != diag["initial_reports"])))
        greedy, random = np.array(diag["greedy"]), np.array(diag["exploration"])
        greedy_high += int(greedy.sum())
        explore += int(random.sum())
        reward_changes += int(np.sum(~random & (greedy != diag["cheapest"])))
        if previous_greedy is not None:
            greedy_switches += int(np.sum(greedy != previous_greedy))
        previous_greedy = greedy

    post = 2 * max(0, len(batches) - 2)
    post_valid = sum(int((np.asarray(row["answers"]) >= 0).sum())
                     for row, _, _ in batches[2:])
    return dict(workload=w, arm=arm, start=ctl.STARTS[w % len(ctl.STARTS)],
                half_points=hits, accuracy=hits/(2*ASSIGNED), tie_broken=realized/ASSIGNED,
                forced=forced/(2*ASSIGNED), forced_tie_broken=forced_realized/ASSIGNED,
                forced_minus_played=(forced-hits)/(2*ASSIGNED), tied_questions=ties,
                initial_map_accuracy=initial/(2*ASSIGNED), played_minus_initial=(hits-initial)/(2*ASSIGNED),
                served=served, coverage=served/ASSIGNED, vote_coverage=voted/ASSIGNED,
                accuracy_served=ratio(hits, 2*served), usd=usd, checked_batches=checks,
                valid_inputs=sum(valid), valid_rate=ratio(sum(valid), 2*served),
                forward=ratio(sum(forwarded), sum(valid)), withheld=withheld,
                early_valid=valid[0], late_valid=valid[1],
                early_forward=ratio(forwarded[0], valid[0]),
                late_forward=ratio(forwarded[1], valid[1]),
                high_rate=ratio(high, 2*len(batches)), post_decisions=post,
                post_high_rate=ratio(post_high, post), switches=switches,
                switch_rate=ratio(switches, post), exploration_draws=explore,
                greedy_high_rate=ratio(greedy_high, post), greedy_switches=greedy_switches,
                greedy_switch_rate=ratio(greedy_switches, max(0, post-2)),
                reward_changes=reward_changes, reward_change_rate=ratio(reward_changes, post-explore),
                changed_rows=changed_rows, changed_row_rate=ratio(changed_rows, post*ctl.L),
                changed_inputs=changed_inputs, changed_input_rate=ratio(changed_inputs, post_valid))


def summarize(per_workload):
    result = []
    for start in ("all", *ctl.STARTS):
        for arm in ctl.ARMS:
            group = [x for x in per_workload if x["arm"] == arm and
                     (start == "all" or x["start"] == start)]
            values = {k: mean(x[k] for x in group) for k in group[0]
                      if k not in ("workload", "start", "arm")}
            result.append(dict(arm=arm, start=start, workloads=len(group),
                               early_observed=sum(x["early_valid"] > 0 for x in group),
                               late_observed=sum(x["late_valid"] > 0 for x in group),
                               **values))
    return result


def contrast(per_workload, runs, comparator):
    by_key = {(x["workload"], x["arm"]): x for x in per_workload}
    pairs = []
    for w in range(WORKLOADS):
        left, right = by_key[w, PRIMARY], by_key[w, comparator]
        differences = {k: (None if left[k] is None or right[k] is None else left[k]-right[k])
                       for k in left if k not in ("workload", "arm", "start")}
        # Count matched decisions that actually differed even if marginal rates agree.
        joint = list(zip(runs[w, PRIMARY][0][2:], runs[w, comparator][0][2:]))
        different = sum(int(np.sum(np.array(a[1]["actions"]) != b[1]["actions"]))
                        for a, b in joint)
        pairs.append(dict(workload=w, start=left["start"], arm=PRIMARY, comparator=comparator,
                          left_accuracy=left["accuracy"], right_accuracy=right["accuracy"],
                          matched_post_decisions=2*len(joint), differing_actions=different,
                          **differences))
    d = [p["half_points"] for p in pairs]
    stats = dict(mean_delta=mean(p["accuracy"] for p in pairs),
                 wins=sum(x > 0 for x in d), ties=d.count(0), losses=sum(x < 0 for x in d),
                 by_start={s: mean(p["accuracy"] for p in pairs if p["start"] == s)
                           for s in ctl.STARTS})
    if comparator == "ordinary":
        # Exact integer comparison includes every assignment tied with the observed one.
        extreme = sum(abs(sum(sign*x for sign, x in zip(signs, d))) >= abs(sum(d))
                      for signs in itertools.product((-1, 1), repeat=len(d)))
        stats.update(swap_assignments=2**len(d), at_least_as_extreme=extreme,
                     exact_two_sided_p=extreme/2**len(d))
    return pairs, stats


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=os.getenv("SIMIS_RUN_DIR"))
    parser.add_argument("--seed", type=int, default=42, choices=[42])
    args = parser.parse_args()
    if not args.out:
        parser.error("Provide --out or SIMIS_RUN_DIR")
    trial = (args.data / "trial.json").read_bytes()
    ids, runs = verify(json.loads(trial))
    # No evaluation labels are accessed until every played batch has been replayed.
    gold = (args.data / "evaluation_labels.json").read_bytes()
    labels = json.loads(gold)
    require(set(labels) == ids and all(type(y) is int and 0 <= y < ctl.L for y in labels.values()),
            "The evaluation key must contain one valid label per assigned question")
    rows = [workload(w, arm, run, labels) for (w, arm), run in runs.items()]
    deltas, tests = [], {}
    for control in CONTROLS:
        pairs, stats = contrast(rows, runs, control)
        deltas.extend(pairs)
        tests[control] = stats
    report = dict(
        seed=args.seed, workloads=WORKLOADS, rounds=ROUNDS, batch=BATCH, assigned=ASSIGNED,
        trial_sha256=hashlib.sha256(trial).hexdigest(),
        labels_sha256=hashlib.sha256(gold).hexdigest(),
        verified_settlements=sum(len(batches) for batches, _ in runs.values()),
        primary="private minus ordinary on delivered accuracy. Other comparisons are descriptive.",
        inference="Exact paired swaps for the sharp null conditional on independently randomized "
                  "slots within workloads, the other assignments and no interference.",
        contrasts=tests,
        definitions=[
            "Accuracy integrates uniform ties. Unserved and no-valid questions earn zero. "
            "Tie_broken uses the realized seeded draw. Forced holds settings and inputs fixed.",
            "Rates are fractions. Summary rows are equal-workload means, including means of "
            "counts and booked USD. Undefined ratios are blank and excluded from means.",
            "Coverage counts served questions. Vote coverage requires a valid reported vote.",
            "Forwarding counts unchanged valid inputs. Early and late span rounds 1-4 and 5-8.",
            "High is setting 1. Post measures begin in round 3. Switches compare with the "
            "preceding played setting. Greedy switches compare adjacent post-warm-up prescriptions.",
            "Reward changes count nonexploration choices different from minimizing observed mean "
            "cost at the same history. They do not reconstruct an alternative learning path.",
            "Changed rows compare played maps to initialization. Changed inputs count post-warm-up "
            "valid inputs whose actual report differs from the initial rule using the same keys.",
            "Initial map accuracy reuses the actual settings, inputs and keys in every batch. "
            "It changes only reporting and does not model any subsequent policy response.",
            "Matched post decisions and differing actions are paired counts after warm-up "
            "over rounds served in both arms.",
            "Minimum always plays 0 and identity. Its start indexes the matched workload only.",
            "Deltas are private minus comparator. Conditional ratios require both observations."
        ])
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "live_workloads.csv", rows)
    write_csv(args.out / "live_summary.csv", summarize(rows))
    write_csv(args.out / "live_deltas.csv", deltas)
    (args.out / "live_stats.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
