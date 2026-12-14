"""Verify the live trial and residual controls before loading evaluation keys.

Collect with --data LIVE_DIR --collect CONTROLS_LOG_ROOT --seed 42.
Evaluate with --data PACK --seed 42 and optionally --labels ORIGINAL_KEY_FILE.
Without --labels the supplement uses the masked keys in PACK.
"""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import platform
import sys

import numpy as np

from . import cap_audit, cap_orders, identity_analysis, live_identity
from .cap_analysis import _half
from .cap_audit import digest, encoded, save
from .live_identity import B, MAX_W, SCALE, SEED, T
from .profiles import write_csv


RUN = "20261213T052430Z-mini-a7f050"
TASK_SHA = "0e53f970714d1f5f44e9483341e53dbb9926d7c546f31e3dd156d7e0e39e41be"
FILES = ("protocol.json", "receipts.json", "assignments.json", "frozen.json")
# (name, ordered model indices, generation cap, native high flag)
SERIES = (("low", (1, 2), 512, 0), ("high", (1, 2), 3072, 1),
          ("extra", (1, 2), 8192, 1), ("glm", (0,), 512, 0), ("repeat", (1,), 512, 0))


def _read(path):
    return json.loads(path.read_bytes())


def _collect(root):
    """Drop transport metadata after checking IDs across all five series."""
    assert root.is_dir()
    ids, controls = set(), {}
    for name, *_ in SERIES:
        folder = root / name
        waves = list(cap_audit.extract(folder, None))
        for path, wave in zip(sorted(folder.glob("*.ids")), waves, strict=True):
            for token, row in zip(_read(path), wave["rows"], strict=True):
                if token is None:
                    assert row["status"] != "COMPLETED" and row["usd"] is None
                else:
                    assert isinstance(token, str) and token and token not in ids
                    ids.add(token)
        controls[name] = waves
    return controls


def _orders(series, tasks, i):
    name, models, cap, high = series
    return [cap_orders.order(i, mi, high, cap, tasks[i]["bytes"], name+str(mi), 0)
            for mi in models]


def _verify_controls(controls, tasks, budget):
    """Require a contiguous, maximally affordable prefix for each series."""
    assert set(controls) == {s[0] for s in SERIES}
    spent, bank = 0, {}
    for series in SERIES:
        name, models, _, _ = series
        items = bank[name] = []
        for wave in controls[name]:
            assert set(wave) == {"start", "end", "prior", "reserve", "rows"}
            assert wave["prior"] == spent
            assert wave["start"] == len(items) < wave["end"] <= len(tasks)
            jobs = [_orders(series, tasks, i) for i in range(len(items), wave["end"])]
            bound = sum(job["reserve"] for pair in jobs for job in pair)
            assert wave["reserve"] == bound <= budget - spent
            assert len(wave["rows"]) == len(jobs)*len(models)
            it = iter(wave["rows"])
            for pair in jobs:
                entries = []
                for job in pair:
                    raw = next(it)
                    assert set(raw) == set(live_identity.RESULT_FIELDS)
                    # _clean checks numeric meters and delegates pricing and
                    # parser invariants to cap_audit.validate for every job.
                    receipt, _ = live_identity._clean(job, raw, None)
                    spent += receipt["booked_units"]
                    entries.append(receipt)
                items.append(entries)
            assert spent <= budget
        if len(items) < len(tasks):
            next_jobs = _orders(series, tasks, len(items))
            assert sum(j["reserve"] for j in next_jobs) > budget - spent, name
    return bank, spent


def _freeze(base, manifest, controls):
    trial, receipts = live_identity.verify(base)
    tasks, p, frozen = (_read(base/name) for name in
                        ("assignments.json", "protocol.json", "frozen.json"))
    assert manifest["tasks_file_sha256"] == p["tasks_sha256"] == TASK_SHA
    assert manifest["dataset"] == p["dataset"] and manifest["seed"] == SEED
    assert (manifest["workloads"], manifest["rounds"], manifest["batch"],
            manifest["task_count"]) == (MAX_W, T, B, MAX_W*T*B)
    assert manifest["cap_tasks_sha256"] == cap_orders.TASK_SHA
    assert manifest["cap_overlap"] == manifest["december_overlap"] == 0
    available = p["available_units"]
    w = min(MAX_W, available // 80_000_000)
    assert 0 < w == p["workloads"] and p["units"] == available // (2*w)
    assert len(tasks) == w*T*B and available <= cap_orders.LIMIT
    budget = frozen["remaining_units"]
    bank, spent = _verify_controls(controls, tasks, budget)
    attempts = [e for items in bank.values() for pair in items for e in pair]
    metered = math.fsum(e["result"]["usd"] or 0 for e in attempts)
    total = frozen["booked_units"] + spent
    assert budget - spent == available - total >= 0
    lock = dict(seed=SEED, dataset=p["dataset"], tasks_sha256=TASK_SHA,
                manifest_sha256=digest(encoded(manifest)), frozen_sha256=digest(encoded(frozen)),
                controls_sha256=digest(encoded(controls)), workloads=w, assigned=len(tasks),
                scale=SCALE, available_units=available, units_per_arm_workload=p["units"],
                live_calls=len(receipts), live_unmetered=frozen["unmetered"],
                live_metered_usd=frozen["metered"], live_booked_units=frozen["booked_units"],
                live_booked_usd=frozen["booked_usd"], control_available_units=budget,
                control_items={k: len(v) for k, v in bank.items()}, control_calls=len(attempts),
                control_unmetered=sum(e["result"]["usd"] is None for e in attempts),
                control_metered_usd=metered, control_booked_units=spent,
                control_booked_usd=spent/SCALE, total_calls=len(receipts)+len(attempts),
                total_metered_usd=math.fsum([metered, frozen["metered"]]),
                total_booked_units=total, total_booked_usd=total/SCALE,
                unallocated_units=available-total, unallocated_usd=(available-total)/SCALE)
    return lock, trial, receipts, tasks, bank


def _answers(pair):
    return [e["result"]["answer"] for e in pair]


def _accuracy(items, keys):
    """One or two distinct voters per item. Missing and failed attempts stay in."""
    points = 0
    for i, entries in enumerate(items):
        x = _answers(entries)
        points += _half(x if len(x) == 2 else x + [-1], keys[i])
    return points/(2*len(items)) if items else None


def _summaries(bank, keys):
    """Express accuracy on the attempted prefix, with separate paired comparisons."""
    for name, models, cap, high in SERIES:
        items = bank[name]
        entries = [e for pair in items for e in pair]
        costs = identity_analysis._meters(entries)
        # Compare the repeat only to the same model at minimum. Never vote
        # across samples, and compute agreement only on paired valid outputs.
        n = min(len(bank["low"]), len(items))
        low = bank["low"][:n]
        both = agreed = None
        if name == "repeat":
            low = [pair[:1] for pair in low]
            pairs = [(_answers(a)[0], _answers(b)[0])
                     for a, b in zip(low, items[:n], strict=True)]
            both = sum(min(a, b) >= 0 for a, b in pairs)
            agreed = sum(a == b >= 0 for a, b in pairs)
        m = min(len(bank["high"]), len(items)) if name == "extra" else 0
        yield dict(series=name, models="+".join(cap_orders.MODELS[j] for j in models),
                   max_tokens=cap, high=high, assigned=len(keys), served=len(items),
                   attempts=len(entries), voted=sum(max(_answers(p)) >= 0 for p in items),
                   valid=sum(e["result"]["answer"] >= 0 for e in entries),
                   truncated=sum(e["result"]["finish"] == "length" for e in entries),
                   accuracy=_accuracy(items, keys), matched_n=n,
                   matched_accuracy=_accuracy(items[:n], keys), low_accuracy=_accuracy(low, keys),
                   matched_high_n=m, extra_matched_accuracy=_accuracy(items[:m], keys),
                   high_accuracy=_accuracy(bank["high"][:m], keys), repeat_both_valid=both,
                   repeat_agreed=agreed, repeat_agreement=agreed/both if both else None,
                   **costs)


def _keys(labels, base, out, manifest, tasks):
    hashes = [q["hash"] for q in tasks]
    if labels:
        raw = labels.read_bytes()
        assert digest(raw) == manifest["evaluation_file_sha256"]
        original = json.loads(raw)
        assert len(original) == manifest["task_count"]
        masked = {h: original[h] for h in hashes}
    else:
        masked = _read(base/"identity_keys.json")
    assert set(masked) == set(hashes)
    assert all(type(v) is int and 0 <= v < 10 for v in masked.values())
    if labels:
        save(out/"identity_keys.json", masked)
    return {i: masked[h] for i, h in enumerate(hashes)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=Path)
    mode.add_argument("--labels", type=Path)
    p.add_argument("--seed", type=int, required=True, choices=[SEED])
    p.add_argument("--out", type=Path, default=os.environ.get("SIMIS_RUN_DIR"))
    args = p.parse_args()
    base, out = args.data, args.out
    if sys.version_info[:2] != (3, 11) or not __debug__ or not out:
        p.error("Use Python 3.11 with assertions and provide --out or SIMIS_RUN_DIR")
    print("seed", SEED, platform.python_version(), np.__version__, TASK_SHA)
    out.mkdir(exist_ok=True, parents=True)
    if args.collect:
        root = Path(os.environ["SIMIS_DATA_DIR"]).parent/"runs"/"ai-swarms"/RUN
        manifest = _read(root/"selection_manifest.json")
        controls = _collect(args.collect)
        lock, _, _, tasks, _ = _freeze(base, manifest, controls)
        raw = (root/"tasks.json").read_bytes()
        assert digest(raw) == TASK_SHA
        assert live_identity._mask(json.loads(raw), lock["workloads"]) == tasks
        for name in FILES:
            with (out/name).open("xb") as f:
                f.write((base/name).read_bytes())
        with (out/"controls.json.gz").open("xb") as f:
            f.write(gzip.compress(encoded(controls), mtime=0))
        save(out/"identity_manifest.json", manifest)
        save(out/"control_lock.json", lock)
    else:
        manifest = _read(base/"identity_manifest.json")
        controls = json.loads(gzip.decompress((base/"controls.json.gz").read_bytes()))
        lock, trial, receipts, tasks, bank = _freeze(base, manifest, controls)
        assert encoded(lock) == encoded(_read(base/"control_lock.json"))
        # Nothing above this line reads an answer key.
        keys = _keys(args.labels, base, out, manifest, tasks)
        identity_analysis.run(trial, receipts, keys, out)
        write_csv(out, "identity_controls", list(_summaries(bank, keys)))
    print(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
