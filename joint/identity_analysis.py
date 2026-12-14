"""Offline evaluation of the verified, initially faithful two-arm live trial.

Pass the two outputs of live_identity.verify and an index-to-displayed-key
dictionary to run(). No evaluation label enters the controller or payment.
"""
from collections import defaultdict
from itertools import product
import json
import math
from numbers import Integral

from .cap_analysis import _half
from .live_identity import ARMS, B, MAX_W, SCALE, SEED, T
from .profiles import write_csv


PERIODS = {"all": range(T), "early": range(T//2), "late": range(T//2, T)}
STRATA = ("both_valid", "both_incomplete", "private_only", "ordinary_only", "neither")


def _rate(n, d):
    return n/d if d else None


def _meters(entries):
    observed = [e["result"] for e in entries if e["result"]["usd"] is not None]
    tokens = sum(r["input"] + r["output"] for r in observed)
    extra = sum(e["order"]["n"] + e["order"]["max_tokens"] for e in entries
                if e["result"]["usd"] is None)
    return dict(calls=len(entries), unmetered=len(entries)-len(observed),
                metered_usd=math.fsum(r["usd"] for r in observed),
                booked_usd=sum(e["booked_units"] for e in entries)/SCALE,
                metered_ktok=tokens/1000, booked_ktok=(tokens+extra)/1000)


def _arm(group, batches, calls, keys):
    """Count only served decisions. Every assigned item contributes credit."""
    items, entries, last = {}, [], {}
    checked = voted = served = realized = high = post_high = switches = 0
    valid = changed = withheld = post_valid = post = map_changes = row_changes = 0
    for w, arm, t in group:
        row = batches[w, arm, t]
        if not row["served"]:
            for j in row["indices"]:
                items[j] = (-1, 0, 0)
            continue
        rec = row["record"]
        entries.extend(calls[w, arm, t])
        served += B
        checked += int(rec["checked"])
        high += sum(rec["actions"])
        if t >= 2:
            prev = batches[w, arm, t-1]["record"]["actions"]
            switches += sum(x != y for x, y in zip(rec["actions"], prev, strict=True))
            post += 2
            post_high += sum(rec["actions"])
            diffs = [sum(i != v for i, v in enumerate(m)) for m in rec["maps"]]
            last[w] = sum(v > 0 for v in diffs)
            map_changes += last[w]
            row_changes += sum(diffs)
        for b, j in enumerate(row["indices"]):
            raw = [v[b] for v in row["answers"]]
            sent = [v[b] for v in rec["reports"]]
            count = sum(x >= 0 for x in raw)
            valid += count
            voted += int(max(sent) >= 0)
            realized += int(rec["predictions"][b] == keys[j])
            items[j] = (count, _half(sent, keys[j]), _half(raw, keys[j]))
            if t >= 2:
                post_valid += count
                changed += sum(x >= 0 and y != x for x, y in zip(raw, sent, strict=True))
                withheld += sum(x >= 0 and y < 0 for x, y in zip(raw, sent, strict=True))
    n, decisions = len(items), 2*(served//B)
    hits, forced = (sum(x[i] for x in items.values()) for i in (1, 2))
    voters = [e for e in entries if e["order"]["mi"]]
    if (len(voters) != 2*served or len(entries) != 2*served+B*checked
            or sum(e["booked_units"] for e in entries)
            != sum(batches[k]["charge_units"] for k in group)):
        raise ValueError("Verified trajectory and receipt totals disagree")
    counts = dict(assigned=n, served=served, coverage=served/n, voted=voted,
                  vote_coverage=voted/n, half_points=hits, accuracy=hits/(2*n),
                  accuracy_served=_rate(hits, 2*served), tie_broken=realized/n,
                  forced=forced/(2*n), loss=(forced-hits)/(2*n), checks=checked,
                  decisions=decisions, high=high, high_rate=_rate(high, decisions),
                  post_decisions=post, post_high=post_high, switches=switches,
                  switch_rate=_rate(switches, post), valid_inputs=valid,
                  validity=_rate(valid, 2*served), post_valid_inputs=post_valid,
                  changed_inputs=changed, changed_rate=_rate(changed, post_valid),
                  withheld=withheld, nonidentity_maps=map_changes,
                  nonidentity_rows=row_changes, last_maps=2*len(last),
                  last_nonidentity_maps=sum(last.values()), **_meters(entries))
    counts.update({"voter_"+k: v for k, v in _meters(voters).items()})
    return counts, items


def _comparison(group, batches, left, right):
    """Split the accuracy difference additively over the original denominator."""
    if left.keys() != right.keys():
        raise ValueError("Unpaired questions")
    matched = different = 0
    for w, t in group:
        a, b = (batches[w, arm, t] for arm in ARMS)
        if t >= 2 and a["served"] and b["served"]:
            matched += 2
            different += sum(x != y for x, y in zip(a["record"]["actions"],
                                                      b["record"]["actions"], strict=True))
    parts = {s: dict(questions=0, private=0., ordinary=0., forced_delta_credit=0.)
             for s in STRATA}
    for j, (valid_a, a, forced_a) in left.items():
        valid_b, b, forced_b = right[j]
        name = ("both_valid" if valid_a == valid_b == 2 else
                "both_incomplete" if min(valid_a, valid_b) >= 0 else
                "private_only" if valid_a >= 0 else "ordinary_only" if valid_b >= 0 else "neither")
        cell = parts[name]
        cell["questions"] += 1
        cell["private"] += a/2
        cell["ordinary"] += b/2
        cell["forced_delta_credit"] += (forced_a-forced_b)/2
    n = len(left)
    for cell in parts.values():
        cell["delta_credit"] = cell["private"] - cell["ordinary"]
        cell["contribution"] = cell["delta_credit"]/n
    common = sum(parts[s]["delta_credit"] for s in STRATA[:2])
    differential = sum(parts[s]["delta_credit"] for s in STRATA[2:4])
    forced = sum(p["forced_delta_credit"] for p in parts.values())
    delta = sum(x[1] for x in left.values()) - sum(x[1] for x in right.values())
    if delta != 2*(common+differential):
        raise ValueError("Coverage decomposition does not reconcile")
    return dict(delta_half_points=delta, mean_delta=delta/(2*n), common_delta=common/n,
                forced_delta=forced/n, played_minus_forced_delta=(delta/2-forced)/n,
                differential_delta=differential/n, matched_post_decisions=matched,
                differing_actions=different, decomposition=parts)


def _test(d):
    extreme = sum(abs(sum(s*v for s, v in zip(signs, d, strict=True))) >= abs(sum(d))
                  for signs in product((-1, 1), repeat=len(d)))
    return dict(wins=sum(x > 0 for x in d), ties=d.count(0), losses=sum(x < 0 for x in d),
                swap_assignments=2**len(d), at_least_as_extreme=extreme,
                exact_two_sided_p=extreme/2**len(d))


def run(trial, receipts, keys, out):
    """Return summary, workloads and stats and write their three output files."""
    batches = {(r["workload"], r["arm"], r["round_index"]): r for r in trial}
    n = len(trial)//(T*len(ARMS))
    if (not 1 <= n <= MAX_W or len(trial) != len(batches)
            or set(batches) != set(product(range(n), ARMS, range(T)))):
        raise ValueError("Incomplete paired trial")
    if any(isinstance(keys[j], bool) or not isinstance(keys[j], Integral)
           or not 0 <= keys[j] < 10 for j in range(n*T*B)):
        raise ValueError("Expected one displayed answer key per question")
    slots = {(r["workload"], r["slot"]): r["arm"] for r in trial}
    calls = defaultdict(list)
    for entry in receipts:
        job = entry["order"]
        w, j = divmod(job["ix"], T*B)
        calls[w, slots[w, job["slot"]], j//B].append(entry)
    tables, workloads, pairs, periods = [], [], [], {}
    for period, rounds in PERIODS.items():
        for w in [None, *range(n)]:
            selected = range(n) if w is None else [w]
            counts, scored = {}, {}
            for arm in ARMS:
                group = [(i, arm, t) for i in selected for t in rounds]
                a, scores = _arm(group, batches, calls, keys)
                counts[arm], scored[arm] = a, scores
                row = dict(period=period, arm=arm, **a)
                if w is None:
                    tables.append(dict(workloads=n, booked_per_workload=a["booked_usd"]/n, **row))
                else:
                    workloads.append(dict(workload=w, **row))
            paired = _comparison(product(selected, rounds), batches,
                                 scored["private"], scored["ordinary"])
            paired.update({arm+"_accuracy": a["accuracy"] for arm, a in counts.items()})
            if w is None:
                periods[period] = paired
            elif period == "all":
                pairs.append(dict(workload=w, **paired))
    d = [p["delta_half_points"] for p in pairs]
    main = periods.pop("all")
    if sum(d) != main["delta_half_points"]:
        raise ValueError("Workload contrasts do not reconcile")
    stats = dict(seed=SEED, workloads=n, assigned_per_workload=T*B, pairs=pairs,
                 primary="Private minus ordinary accuracy over all assigned questions.",
                 inference="Two-sided sharp-null slot swaps per workload assuming no interference.",
                 **main, **_test(d), periods=periods, meters=_meters(receipts), definitions=[
                     "Accuracy integrates uniform ties. Empty or unserved votes earn zero. "
                     "Forced reuses the actual calls and service. Loss is forced minus played. "
                     "The played minus forced delta is the between-arm difference in reporting gains.",
                     "Early and late are rounds 1-8 and 9-16. Counts and costs are totals. "
                     "Booked totals include conservative missing meters. Voter totals exclude checks.",
                     "Post measures begin in round 3. Switches compare with the preceding round. "
                     "Matched post decisions require both arms served.",
                     "Changed inputs count departures on valid post-warm-up answers including "
                     "withholding. Nonidentity maps and rows count all post-warm-up plays. "
                     "Last maps use the last such play per workload in the selected period.",
                     "Both_valid requires all four voter answers. Both_incomplete means both "
                     "arms served with at least one invalid input. Stratum credit is in questions. "
                     "Contributions use the full assigned denominator. These subsets depend on play."
                 ])
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out, "identity_summary", tables)
    write_csv(out, "identity_workloads", workloads)
    (out/"identity_stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False)+"\n",
                                           encoding="utf-8")
    return dict(summary=tables, workloads=workloads, stats=stats)
