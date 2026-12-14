"""Prospective paired identity-start trial with hard per-arm dollar budgets.

Use python -m swarm_pp.joint.live_identity --tasks FILE --workloads W --units U.
U is the allowance per workload per arm in hundred-millionths of a dollar.
The transport submits each nonempty YY[v|r].orders.json array once and
atomically publishes a matching YY[v|r].answers.json array with provider IDs.
After an interruption, --resume reuses the same directory and existing files.
The transport must resolve pending attempts without dispatching them again.

The supplement needs protocol.json, assignments.json, receipts.json and
frozen.json only. verify(directory) reconstructs the trial from those files
without prompts, keys, provider IDs, service access or a writable directory.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import time

import numpy as np

from . import cap_audit, cap_orders, cap_replay, controller, live_trial


SEED, MAX_W, T, B, SCALE = 42, 8, 16, 4, 100_000_000
ARMS = ("private", "ordinary")
STREAM = 914
LOW, HIGH = 512, 3072
RESULT_FIELDS = ("tag", "status", "finish", "answer", "model",
                 "input", "output", "reasoning", "usd")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _line(obj):
    return cap_audit.encoded(obj) + b"\n"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _rng(w, t, purpose):
    return np.random.default_rng([SEED, STREAM, purpose, w, t])


def _slots(w):
    return _rng(w, 0, 1).permutation(list(ARMS)).tolist()


def _settings(workloads, units, available):
    if not __debug__:
        raise RuntimeError("Run without -O so validation remains enabled")
    _require(controller.SEED == cap_orders.SEED == SEED and live_trial.B == B,
             "Unexpected controller settings")
    _require(type(workloads) is int and 1 <= workloads <= MAX_W, "Invalid workload count")
    _require(type(units) is int and units > 0 and type(available) is int
             and len(ARMS)*workloads*units <= available <= cap_orders.LIMIT,
             "Allowances exceed the available integer budget")
    return dict(seed=SEED, dataset="TIGER-Lab/MMLU-Pro", workloads=workloads, rounds=T,
                batch=B, arms=list(ARMS), start="identity", units=units,
                scale=SCALE, available_units=available, max_units=2*workloads*units,
                reference_probability=controller.CHECK_RATE, reward=controller.R,
                exploration=controller.EXPLORE, low_cap=LOW, high_cap=HIGH,
                reference_cap=LOW, models=list(cap_orders.MODELS),
                rates=[list(rate) for rate in cap_orders.RATES],
                dispatch="paired, balanced first slot within model and batch",
                stream=STREAM, slots=[_slots(w) for w in range(workloads)])


def _validate_assignments(tasks, workloads):
    _require(len(tasks) == workloads*T*B, "Incomplete assignment")
    for field in ("hash", "id", "prompt_sha256"):
        _require(len({q[field] for q in tasks}) == len(tasks), "Repeated " + field)
    for j, q in enumerate(tasks):
        _require(set(q) == {"index", "workload", "round", "slot", "id", "category",
                            "hash", "prompt_sha256", "bytes"}, "Unexpected task fields")
        _require((q["index"], q["workload"], q["round"], q["slot"])
                 == (j, j//(T*B), j//B % T, j % B), f"Invalid task order at {j}")
        _require(_hash(q["hash"]) and _hash(q["prompt_sha256"])
                 and type(q["bytes"]) is int and q["bytes"] > 0
                 and re.fullmatch(r"mmlupro-\d+", q["id"]), f"Invalid task at {j}")
        if j % B == 0:
            _require(sorted(z["category"] for z in tasks[j:j+B])
                     == ["economics", "math", "math", "math"], f"Wrong batch mix at {j}")


def _mask(public, workloads):
    _require(len(public) in (workloads*T*B, MAX_W*T*B), "Unexpected public assignment size")
    masked = []
    for q in public:
        _require({"gold", "label", "answer", "answer_index"}.isdisjoint(q),
                 "Use only the public task file")
        raw = q["prompt"].encode("utf-8")
        masked.append(dict(index=q["index"], workload=q["workload"], round=q["round"],
                           slot=q["slot"], id=q["item_id"], category=q["category"],
                           hash=q["hash"], bytes=len(raw), prompt_sha256=_sha(raw)))
    _validate_assignments(masked, len(public)//(T*B))
    return masked[:workloads*T*B]


def _order(q, slot, mi, high):
    variant = f"v{slot}m{mi}"
    return cap_orders.order(q["index"], mi, high, HIGH if high else LOW,
                            q["bytes"], variant, slot)


def _dispatch(state, w, t, reference=False):
    """Interleave paired slots, balancing which slot goes first for each model.

    All draws precede filtering stopped slots and are independent of assignment.
    """
    count = 1 if reference else 2
    seq = _rng(w, t, 3 if reference else 2).permutation(count*B).tolist()
    rng = _rng(w, t, 5 if reference else 4)
    starts = [rng.permutation([0, 0, 1, 1]).tolist() for _ in range(count)]
    for j in seq:
        i, b = divmod(j, B)
        first = starts[i][b]
        for slot in (first, 1-first):
            if (w, slot) in state:
                _, voters, refs = state[w, slot]
                yield refs[b] if reference else voters[i][b]


def _clean(job, raw, ids):
    """Check attempt identity before discarding all transport-only fields."""
    if ids is not None:
        token = raw["id"]
        if token is not None:
            _require(isinstance(token, str) and token and token not in ids,
                     "Empty or repeated provider ID")
            ids.add(token)
        else:
            _require(raw["status"] != "COMPLETED" and raw["usd"] is None,
                     "Completed or metered attempt missing a provider ID")
    r = {field: raw[field] for field in RESULT_FIELDS}
    for name in ("input", "output", "reasoning"):
        _require(r[name] is None or type(r[name]) is int and r[name] >= 0,
                 f"Invalid token meter in {job['tag']}")
    for name in ("status", "finish"):
        _require(isinstance(r[name], str) and re.fullmatch(r"[a-zA-Z0-9_.-]{0,64}", r[name]),
                 f"Invalid {name} field in {job['tag']}")
    _require(r["model"] in ("", None, cap_orders.MODELS[job["mi"]]), "Model mismatch")
    _require(r["usd"] is None or
             type(r["usd"]) in (int, float) and math.isfinite(r["usd"]), "Invalid cost")
    booked, cell = cap_audit.validate(job, r)
    return dict(order=job, result=r, booked_units=booked), cell


class _Bridge:
    """Live file exchange or deterministic replay of a sanitized ledger."""

    def __init__(self, out=None, resume=False, receipts=None):
        self.out, self.resume = out, resume
        self.recorded = receipts
        self.receipts = []
        self.ids = set() if receipts is None else None
        self.tags = set()
        self.trace = hashlib.sha256()

    def publish(self, name, obj):
        data = _line(obj)
        self.trace.update(name.encode() + b"\0" + data)
        if self.recorded is not None:
            return
        path = self.out / name
        if path.exists():
            _require(self.resume and path.read_bytes() == data,
                     f"Existing {name} requires --resume with identical inputs")
            return
        # A concurrent reader sees no partial files. Never overwrite an order.
        with tempfile.NamedTemporaryFile(dir=self.out) as temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
            os.link(temp.name, path)

    def batch(self, key, orders):
        target = key + ".orders.json"
        if self.recorded is None:
            source = self.out / (key + ".answers.json")
            _require(not source.exists() or (self.out / target).exists(),
                     "Receipts predate their orders")
        self.publish(target, orders)
        if not orders:
            return {}
        if self.recorded is None:
            print(key, "requests", len(orders), flush=True)
            while not source.exists():
                time.sleep(.25)
            raw = json.loads(source.read_bytes())
            by_tag = {r["tag"]: r for r in raw}
            _require(len(raw) == len(by_tag) == len(orders)
                     and set(by_tag) == {j["tag"] for j in orders}, "Missing or extra receipts")
        results = {}
        for job in orders:
            tag = job["tag"]
            _require(tag not in self.tags, "Repeated request tag")
            self.tags.add(tag)
            if self.recorded is not None:
                saved = self.recorded[len(self.receipts)]
                raw = saved["result"]
            else:
                raw = by_tag[tag]
            receipt, cell = _clean(job, raw, self.ids)
            if self.recorded is not None:
                _require(_line(receipt) == _line(saved), f"Ledger mismatch at {tag}")
            self.receipts.append(receipt)
            results[tag] = (cell["answer"], cell["ktok"], receipt["booked_units"])
        return results


def _simulate(tasks, protocol, bridge):
    """Make decisions, lock reports, reveal checks, then settle each round."""
    workloads, units = protocol["workloads"], protocol["units"]
    _validate_assignments(tasks, workloads)
    keys = [(w, slot) for w in range(workloads) for slot in range(2)]
    past = {k: [[], []] for k in keys}
    spent = dict.fromkeys(keys, 0)
    stopped, rows = set(), []
    for t in range(T):
        prefix = f"{t:02d}"
        state, plans = {}, []
        for k in keys:
            w, slot = k
            arm = protocol["slots"][w][slot]
            start = (w*T+t)*B
            batch = tasks[start:start+B]
            row = dict(workload=w, round_index=t, slot=slot, arm=arm, served=False,
                       hashes=[q["hash"] for q in batch], indices=[q["index"] for q in batch],
                       charge=0., charge_units=0, prior_units=spent[k])
            rows.append(row)
            if k in stopped:
                continue
            first, maps = cap_replay._initial(w, "identity")
            d = cap_replay._decide(w, arm, t, first, maps, past[k])
            voters = [[_order(q, slot, i+1, a) for q in batch] for i, a in enumerate(d["actions"])]
            possible = [_order(q, slot, 0, 0) for q in batch]
            reserve = sum(j["reserve"] for j in voters[0] + voters[1] + possible)
            row.update(decision=d, reserve=reserve/SCALE, reserve_units=reserve)
            funded = spent[k]+reserve <= units
            plans.append(dict(workload=w, slot=slot, arm=arm, decision=d, funded=funded,
                              reserve_units=reserve, prior_units=spent[k]))
            if not funded:
                stopped.add(k)
                continue
            state[k] = (row, voters, possible)
        bridge.publish(prefix+".committed.json", plans)

        orders = [j for w in range(workloads) for j in _dispatch(state, w, t)]
        votes = bridge.batch(prefix+"v", orders)
        locked = {}
        for k, (row, voters, _) in state.items():
            raw = [[votes[j["tag"]] for j in voter] for voter in voters]
            row.update(answers=[[x[0] for x in voter] for voter in raw],
                       costs=[[x[1] for x in voter] for voter in raw],
                       charge_units=sum(x[2] for voter in raw for x in voter))
            reports = live_trial.submit(k[0], row["arm"], t, row["decision"], row["answers"])
            locked[k] = dict(workload=k[0], slot=k[1], arm=row["arm"], reports=reports)
        bridge.publish(prefix+".submitted.json", list(locked.values()))

        # No check or reference has been revealed to the reporting operation.
        checked = [w for w in sorted({k[0] for k in state}) if controller.check(w, t)]
        orders = [j for w in checked for j in _dispatch(state, w, t, reference=True)]
        refs = bridge.batch(prefix+"r", orders)
        for k, (row, _, possible) in state.items():
            ref = None
            if k[0] in checked:
                ref = [refs[j["tag"]][0] for j in possible]
                row["charge_units"] += sum(refs[j["tag"]][2] for j in possible)
            record = controller.settle(k[0], row["arm"], t, row["decision"],
                                       row["answers"], row["costs"], ref)
            _require(record["reports"] == locked[k]["reports"], "Report lock mismatch")
            row.update(record=record, ref=ref, served=True, charge=row["charge_units"]/SCALE)
            for i, feedback in enumerate(record["feedback"]):
                past[k][i].append(feedback)
            spent[k] += row["charge_units"]
            _require(row["charge_units"] <= row["reserve_units"] and spent[k] <= units,
                     "Arm exceeded its reservation or workload allowance")
        bridge.publish(prefix+".settled.json", rows[-len(keys):])
    _require(sum(spent.values()) == sum(r["booked_units"] for r in bridge.receipts)
             <= protocol["max_units"], "Cumulative charges do not reconcile")
    return rows


def _freeze(protocol, tasks, trial, bridge):
    receipts = bridge.receipts
    total = sum(r["booked_units"] for r in receipts)
    fees = [r["result"]["usd"] for r in receipts]
    return dict(protocol=_sha(_line(protocol)), assignments=_sha(_line(tasks)),
                trial=_sha(_line(trial)), receipts=_sha(_line(receipts)),
                trace_sha256=bridge.trace.hexdigest(), calls=len(receipts),
                unmetered=fees.count(None), metered=math.fsum(x for x in fees if x is not None),
                booked_units=total, booked_usd=total/SCALE, charge=total/SCALE,
                max_units=protocol["max_units"], remaining_units=protocol["available_units"]-total)


def verify(path):
    """Replay from masked assignments, protocol and sanitized receipts only."""
    base = Path(path)
    lock = json.loads((base/"frozen.json").read_bytes())

    def read(name):
        data = (base/(name+".json")).read_bytes()
        _require(_sha(data) == lock[name], f"Hash mismatch for {name}")
        return json.loads(data)

    p, tasks, receipts = read("protocol"), read("assignments"), read("receipts")
    settings = _settings(p["workloads"], p["units"], p["available_units"])
    _require(all(p[k] == v for k, v in settings.items()) and _hash(p["tasks_sha256"]),
             "Inconsistent protocol")
    bridge = _Bridge(receipts=receipts)
    trial = _simulate(tasks, p, bridge)
    _require(len(bridge.receipts) == len(receipts), "Unconsumed receipts")
    _require(_line(lock) == _line(_freeze(p, tasks, trial, bridge)), "Trial lock mismatch")
    if (base/"trial.json").exists():
        _require(_sha((base/"trial.json").read_bytes()) == lock["trial"], "Trajectory mismatch")
    return trial, receipts


def collect(tasks, workloads, units, out, *, tasks_sha256=None, resume=False,
            available_units=cap_orders.LIMIT):
    protocol = _settings(workloads, units, available_units)
    public = Path(tasks).read_bytes()
    if tasks_sha256 is not None:
        _require(_sha(public) == tasks_sha256, "Unexpected public assignment digest")
    masked = _mask(json.loads(public), workloads)
    protocol.update(tasks_sha256=_sha(public), source=os.environ.get("SIMIS_REVISION"),
                    python=platform.python_version(), numpy=np.__version__)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    bridge = _Bridge(out, resume)
    bridge.publish("protocol.json", protocol)
    bridge.publish("assignments.json", masked)
    bridge.trace = hashlib.sha256()  # Trace covers the deterministic round files only.
    trial = _simulate(masked, protocol, bridge)
    lock = _freeze(protocol, masked, trial, bridge)
    bridge.publish("trial.json", trial)
    bridge.publish("receipts.json", bridge.receipts)
    bridge.publish("frozen.json", lock)
    verify(out)
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--tasks-sha256")
    parser.add_argument("--workloads", "--W", type=int)
    parser.add_argument("--units", type=int)
    parser.add_argument("--available-units", type=int, default=cap_orders.LIMIT)
    parser.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    parser.add_argument("--out", type=Path, default=os.environ.get("SIMIS_RUN_DIR"))
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11) or not __debug__:
        parser.error("Use Python 3.11 without -O")
    if args.verify:
        trial, receipts = verify(args.verify)
        print("Verified", len(trial), "scheduled batches and", len(receipts), "attempts")
        return
    if not args.tasks or not args.out or args.workloads is None or args.units is None:
        parser.error("Provide --tasks, --workloads, --units and --out or SIMIS_RUN_DIR")
    lock = collect(args.tasks, args.workloads, args.units, args.out,
                   available_units=args.available_units, tasks_sha256=args.tasks_sha256,
                   resume=args.resume)
    print("Locked & verified before evaluation", json.dumps(lock, sort_keys=True))


if __name__ == "__main__":
    main()
