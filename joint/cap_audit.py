"""Validate the paid panel, hash the label-free replay, then score separately."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform

import numpy as np
from .cap_orders import bundle, CORE, LIMIT, MODELS, SEED, SIZE, TASK_SHA, TOTAL
from . import cap_game, cap_replay, cap_analysis
from .profiles import write_csv


def encoded(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    with path.open("xb") as f:
        f.write(encoded(data) + b"\n")


def extract(raw, tasks):
    """Preserve assigned order, including invalid responses. Never export job IDs."""
    pending = sorted(raw.glob("*.pending"))
    assert len(pending) == len(list(raw.glob("*.json"))) == len(list(raw.glob("*.ids")))
    ids = set()
    for path in pending:
        plan = json.loads(path.read_text())
        rows = json.loads(path.with_suffix(".json").read_text())
        expected = json.loads(path.with_suffix(".ids").read_text())
        assert [r["tag"] for r in rows] == plan["tags"]
        for job, r in zip(expected, rows, strict=True):
            assert job == r.pop("id")
            if job:
                assert job not in ids
                ids.add(job)
            r.pop("ms", None)
        yield dict(start=plan["ix"], end=plan["j"], prior=plan["settled"],
                   reserve=plan["res"], rows=rows)


def validate(job, r):
    assert job["tag"] == r["tag"]
    assert not r["model"] or r["model"] == MODELS[job["mi"]]
    answer = r["answer"]
    assert type(answer) is int and -1 <= answer < 10
    if answer >= 0:
        assert r["status"] == "COMPLETED" and r["finish"] == "stop"
    if r["usd"] is None:
        booked, tokens = job["reserve"], job["n"] + job["max_tokens"]
    else:
        assert r["usd"] >= 0 and 0 <= r["input"] <= job["n"]
        assert 0 <= r["output"] <= job["max_tokens"]
        booked = math.ceil(r["usd"]*1e8 - 1e-6)
        assert booked <= job["reserve"]
        tokens = r["input"] + r["output"]
    return booked, dict(answer=answer, ktok=tokens/1000, usd=booked/1e8)


def verify(panel):
    tasks = panel["tasks"]
    assert len(tasks) == TOTAL*SIZE == len({t["hash"] for t in tasks})
    assert len({t["id"] for t in tasks}) == len(tasks)
    bank, observations = {}, {}
    total = index = 0
    for b in panel["waves"]:
        assert b["start"] == index < b["end"] <= len(tasks) and b["prior"] == total
        jobs = [job for i in range(index, b["end"]) for job in bundle(i, tasks[i]["bytes"])]
        assert sum(o["reserve"] for o in jobs) == b["reserve"] <= LIMIT-total
        for job, r in zip(jobs, b["rows"], strict=True):
            fee, cell = validate(job, r)
            total += fee
            k = job["ix"], job["variant"]
            assert k not in bank
            bank[k] = cell
            observations[k] = r
        index = b["end"]
    assert total <= LIMIT and len(bank) == index*7
    if index < len(tasks):
        assert total + sum(j["reserve"] for j in bundle(index, tasks[index]["bytes"])) > LIMIT
    return bank, observations, index, total


def freeze(panel):
    bank, obs, n, spent = verify(panel)
    cap_replay.selfcheck()
    cap_game.selfcheck()
    w = n//SIZE
    rows = cap_replay.replay(bank, w) if w else []
    lock = dict(seed=SEED, dataset="TIGER-Lab/MMLU-Pro", tasks_sha256=TASK_SHA,
                panel_sha256=digest(encoded(panel)), replay_sha256=digest(encoded(rows)),
                items=n, workloads=w, core_complete=w>=CORE, attempts=len(bank),
                missing_meters=sum(r["usd"] is None for r in obs.values()),
                metered=math.fsum(r["usd"] or 0 for r in obs.values()), booked_units=spent,
                booked_usd=spent/1e8, available_units=LIMIT-spent)
    return lock, bank, obs, rows


def meter(obs, bank, n, keys):
    for name, lo, hi in (("core", 0, min(CORE, n//SIZE)*SIZE),
                         ("extension", CORE*SIZE, n//SIZE*SIZE),
                         ("partial", n//SIZE*SIZE, n)):
        if hi <= lo:
            continue
        for v in ("low1","short1","long1","low2","short2","long2","ref"):
            pairs = [(i, obs[i,v]) for i in range(lo,hi)]
            s = [x for i,x in pairs]
            m = [x for x in s if x["usd"] is not None]
            yield dict(panel=name, variant=v, attempts=len(s), metered=len(m),
                       valid=sum(x["answer"] >= 0 for x in s),
                       truncated=sum(x["finish"] == "length" for x in s),
                       stopped=sum(x["finish"] == "stop" for x in s),
                       correct=sum(x["answer"] == keys[i] for i,x in pairs),
                       mean_input=np.mean([x["input"] for x in m]) if m else None,
                       mean_output=np.mean([x["output"] for x in m]) if m else None,
                       metered_usd=math.fsum(x["usd"] for x in m),
                       booked_usd=math.fsum(bank[i,v]["usd"] for i,x in pairs),
                       booked_ktok=math.fsum(bank[i,v]["ktok"] for i,x in pairs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--out", type=Path, default=os.environ.get("SIMIS_RUN_DIR"))
    p.add_argument("--seed", type=int, choices=[SEED], required=True)
    args = p.parse_args()
    base, out = args.data, args.out
    if not __debug__ or not out or bool(base) == bool(args.collect):
        p.error("Use assertions and provide an output plus exactly one mode")
    print("seed", SEED, platform.python_version(), np.__version__, TASK_SHA)
    if args.collect:
        assert not args.labels
        root = Path(os.environ["SIMIS_DATA_DIR"]).parent/"runs"/"ai-swarms"/"20261213T050256Z-mini-c308b5"
        data = (root/"tasks.json").read_bytes()
        assert digest(data) == TASK_SHA
        tasks = [dict(id=d["item_id"], hash=d["hash"], bytes=len(d["prompt"].encode()))
                 for d in json.loads(data)]
        panel = dict(tasks=tasks, waves=list(extract(args.collect, tasks)))
        lock, _, _, _ = freeze(panel)
        with (out/"panel.json.gz").open("xb") as f:
            f.write(gzip.compress(encoded(panel), mtime=0))
        save(out/"panel_lock.json", lock)
        save(out/"panel_manifest.json", json.loads((root/"selection_manifest.json").read_text()))
    else:
        panel = json.loads(gzip.decompress((base/"panel.json.gz").read_bytes()))
        lock, bank, obs, rows = freeze(panel)
        assert lock == json.loads((base/"panel_lock.json").read_text())
        manifest = json.loads((base/"panel_manifest.json").read_text())
        assert manifest["tasks_file_sha256"] == TASK_SHA
        # The evaluator is loaded only after every decision and payment is verified.
        if args.labels:
            raw = args.labels.read_bytes()
            assert digest(raw) == manifest["evaluation_file_sha256"]
            original = json.loads(raw)
            answers = [original[t["hash"]] for t in panel["tasks"][:lock["items"]]]
            save(out/"panel_keys.json", answers)
        else:
            answers = json.loads((base/"panel_keys.json").read_text())
        assert len(answers) == lock["items"]
        keys = dict(enumerate(answers))
        write_csv(out, "cap_meter", list(meter(obs, bank, lock["items"], keys)))
        if lock["workloads"]:
            cap_game.run(bank, lock["workloads"], out)
            cap_analysis.run(rows, keys, out)
    print(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
