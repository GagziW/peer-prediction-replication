"""Score frozen cap_replay trajectories. No model or policy selection.

Call run(rows, keys, out) only after replay is complete. Input keys map
zero-based question indices to the correct option in displayed order.
"""
import csv
import itertools
import json
import math
from collections import defaultdict
from numbers import Integral

if __package__:
    from .cap_replay import BATCH, CAPS, ROUNDS, SIZE, STARTS
    from .controller import ARMS, L
else:
    from cap_replay import BATCH, CAPS, ROUNDS, SIZE, STARTS
    from controller import ARMS, L


CORE, MAX_W, EARLY = 12, 16, 8
CELLS = tuple(itertools.product(CAPS, ("identity", "near_pairs")))
CREDIT_FIELDS = ("reports", "answers", "initial_reports")


def _half(pair, y):
    """Integer twice-credit, including empty, singleton and tied votes."""
    if len(pair) != 2 or any(type(x) is not int or not -1 <= x < L for x in pair):
        raise ValueError(f"Bad pair of votes {pair}")
    a, b = pair
    if a < 0 or b < 0:
        return 2 * int(max(a, b) == y)
    return int(a == y) + int(b == y)


def _group(rows, keys):
    """Require the full Cartesian product for a contiguous workload prefix."""
    groups = defaultdict(list)
    for r in rows:
        w, t, i, j = (r[f] for f in ("workload", "round_index", "slot", "index"))
        if (not all(type(v) is int for v in (w, t, i, j))
                or not (0 <= w < MAX_W and 0 <= t < ROUNDS and 0 <= i < BATCH)
                or j != w*SIZE + t*BATCH + i):
            raise ValueError(f"Invalid question coordinate {(w, t, i, j)}")
        key = w, r["cap"], r["start"], r["arm"]
        if key[1] not in CAPS or key[2] not in STARTS or key[3] not in ARMS:
            raise ValueError(f"Invalid trajectory {key}")
        y = keys[j]
        if isinstance(y, bool) or not isinstance(y, Integral) or not 0 <= y < L:
            raise ValueError(f"Invalid key for question {j}")
        groups[key].append((r, *(_half(r[f], y) for f in CREDIT_FIELDS)))
    if not groups:
        raise ValueError("No complete trajectories")
    count = 1 + max(k[0] for k in groups)
    for key in itertools.product(range(count), CAPS, STARTS, ARMS):
        cells = groups[key]
        cells.sort(key=lambda x: x[0]["index"])
        offset = SIZE*key[0]
        if [x[0]["index"] for x in cells] != list(range(offset, offset+SIZE)):
            raise ValueError(f"Incomplete or duplicated trajectory {key}")
    return count, groups


def _metrics(cells):
    den = 2*len(cells)
    played, forward, initial = (sum(x[i] for x in cells) for i in (1, 2, 3))
    batches = [x[0] for x in cells if x[0]["slot"] == 0]
    high = sum(r["high"] for r in batches)
    switches = sum(r["switches"] for r in batches)
    post = [r for r in batches if r["round_index"] >= 2]
    return dict(questions=len(cells), accuracy=played/den, forward=forward/den,
                initial=initial/den, loss=(forward-played)/den,
                improvement=(played-initial)/den,
                checks=sum(r["checked"] for r in batches),
                high=high, decisions=2*len(batches), high_rate=high/(2*len(batches)),
                post_high=sum(r["high"] for r in post), post_decisions=2*len(post),
                switches=switches, switch_rate=switches/(2*len(post)),
                usd=math.fsum(x[0]["usd"] for x in cells),
                ktok=math.fsum(x[0]["ktok"] for x in cells),
                voter_usd=math.fsum(x[0]["voter_usd"] for x in cells),
                voter_ktok=math.fsum(x[0]["voter_ktok"] for x in cells))


def _policies(panel, workloads, groups):
    for cap, start, arm in itertools.product(CAPS, STARTS, ARMS):
        cells = [x for w in workloads for x in groups[w, cap, start, arm]]
        row = dict(panel=panel, cap=cap, start=start, arm=arm,
                   workloads=len(workloads), **_metrics(cells))
        row["usd_per_workload"] = row["usd"] / len(workloads)
        for period in ("early", "late"):
            subset = [x for x in cells if (x[0]["round_index"] < EARLY) == (period == "early")]
            row.update({period+"_"+k: v for k, v in _metrics(subset).items()})
        yield row


def _effects(panel, w, groups):
    """One paired contrast per workload. Keep all differences in half-points."""
    row = dict(panel=panel, workload=w)
    loss = {}
    for cap, start in CELLS:
        prefix = cap + "_" + start + "_"
        private = groups[w, cap, start, "private"]
        played = sum(x[1] for x in private)
        forced = sum(x[2] for x in private)
        loss[cap, start] = forced - played
        row[prefix+"accuracy"] = played/(2*SIZE)
        row[prefix+"forward"] = forced/(2*SIZE)
        row[prefix+"loss"] = loss[cap, start]/(2*SIZE)
        for arm in ("ordinary", "minimum"):
            control = sum(x[1] for x in groups[w, cap, start, arm])
            row[prefix+"private_minus_"+arm] = (played-control)/(2*SIZE)
    contrasts = {cap: loss[cap, "near_pairs"]-loss[cap, "identity"] for cap in CAPS}
    for cap in CAPS:
        row[cap+"_loss_contrast"] = contrasts[cap]/(2*SIZE)
    d = contrasts["long"] - contrasts["short"]
    row.update(interaction_half_points=d, interaction=d/(2*SIZE))
    return row


def _exact(d):
    """Two-sided assignment test including all ties and zero differences."""
    if len(d) != CORE:
        raise ValueError("The test requires exactly the twelve core workloads")
    observed = abs(sum(d))
    extreme = sum(abs(sum(s*v for s, v in zip(signs, d, strict=True))) >= observed
                  for signs in itertools.product((-1, 1), repeat=CORE))
    return dict(swap_assignments=2**CORE, at_least_as_extreme=extreme,
                exact_two_sided_p=extreme/(2**CORE))


def _write(path, table):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def run(rows, keys, out):
    """Write the three analysis files, returning policies, effects and test."""
    n, groups = _group(rows, keys)
    policies, effects = [], []
    test = dict(seed=42, complete_workloads=n, questions_per_workload=SIZE,
                primary="Core private reporting loss, near_pairs minus identity, "
                        "at long minus short. Loss is forward accuracy minus played accuracy.",
                inference="Two-sided sharp-null slot swaps within the twelve core workloads, "
                          "including ties, assuming no interference. Extension is descriptive.",
                definitions=[
                    "Accuracy integrates uniform ties, giving zero to no valid report.",
                    "Forward and initial reuse the settings chosen by the played controller.",
                    "Improvement is played minus initial. Rates and accuracies are fractions.",
                    "Early covers rounds 1-8 and late covers 9-12. Warm-up counts in accuracy.",
                    "High counts voter decisions. Switches begin with the transition into "
                    "round 3. Checks count batches. These counts are totals across workloads.",
                    "USD and kTok sum the chosen calls plus checked references. Voter totals "
                    "exclude references. Do not sum replay costs across policies or starts.",
                    "Minimum is the same control in every cap and start. All private-minus-"
                    "control differences compare played accuracy on the same questions."
                ])
    for panel, workloads in (("core", range(min(n, CORE))), ("extension", range(CORE, n))):
        if not workloads:
            test[panel] = dict(workloads=0, means={})
            continue
        policies.extend(_policies(panel, workloads, groups))
        paired = [_effects(panel, w, groups) for w in workloads]
        effects.extend(paired)
        d = [x["interaction_half_points"] for x in paired]
        means = {k: math.fsum(x[k] for x in paired)/len(paired) for k in paired[0]
                 if k not in ("panel", "workload", "interaction_half_points")}
        means["interaction"] = sum(d)/(2*SIZE*len(paired))
        test[panel] = dict(workloads=len(paired), means=means, positive=sum(v > 0 for v in d),
                           zero=d.count(0), negative=sum(v < 0 for v in d))
        if panel == "core" and len(paired) == CORE:
            test.update(_exact(d))
    if n < CORE:
        test["inference"] = "Incomplete core. Descriptive summaries only."
    out.mkdir(exist_ok=True, parents=True)
    _write(out/"cap_policies.csv", policies)
    _write(out/"cap_effects.csv", effects)
    (out/"cap_test.json").write_text(json.dumps(test, indent=2, allow_nan=False)+"\n",
                                      encoding="utf-8")
    return dict(policies=policies, effects=effects, test=test)
