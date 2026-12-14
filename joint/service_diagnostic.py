"""Exploratory service diagnostic after inspecting the live trial outcomes.

Keep the actual live requests fixed. On the separate matched bank, run either
an absorbing stop or a switch to minimum direct forwarding from that point.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import platform

import numpy as np

from . import cap_audit, live_identity
from .cap_analysis import _half
from .cap_orders import CORE, SIZE, SEED, order
from .cap_replay import _initial, _decide
from .controller import check, settle
from .profiles import write_csv


def actual(trial, receipts, w, allowance):
    for k in range(w):
        for arm in ("private","ordinary"):
            rows = [x for x in trial if x["workload"] == k and x["arm"] == arm]
            n = sum(r["served"] for r in rows)
            slot = rows[0]["slot"]
            paid = sum(r["charge_units"] for r in rows)
            unknown = sum(x["booked_units"] for x in receipts if
                          x["order"]["ix"]//64 == k and x["order"]["slot"] == slot
                          and x["result"]["usd"] is None)
            stop = n < 16
            cost = rows[n]["reserve_units"] if stop else None
            yield dict(workload=k, arm=arm, batches=n, stopped=int(stop), booked=paid/1e8,
                       room=(allowance-paid)/1e8, unknown_bound=unknown/1e8,
                       next_required=cost/1e8 if stop else None,
                       high_k3=rows[n]["decision"]["actions"][1] if stop else None,
                       still_unaffordable=int(cost+paid-unknown>allowance) if stop else None)


def rollout(tasks, bank, w, arm, allowance):
    first, initial = _initial(w, "identity")
    past = [[],[]]
    switch = arm == "minimum"
    spent, log = 0, []
    for t in range(12):
        indices = list(range(w*SIZE+4*t, w*SIZE+4*t+4))
        def reserve(actions, reference):
            return sum(order(i,m,a,3072 if a else 512,tasks[i]["bytes"],"",0)["reserve"]
                       for i in indices for m,a in enumerate(actions,1)) + (
                       sum(order(i,0,0,512,tasks[i]["bytes"],"",0)["reserve"]
                           for i in indices) if reference else 0)
        if not switch:
            d = _decide(w, arm, t, first, initial, past)
            switch = spent + reserve(d["actions"], True) > allowance
        if switch:
            d = _decide(w, "minimum", t, first, initial, past)
        bound = reserve(d["actions"], not switch)
        if spent + bound > allowance:
            break
        voters = [[bank[i, ("long" if a else "low")+str(j)] for i in indices]
                  for j,a in enumerate(d["actions"],1)]
        answers = [[x["answer"] for x in agent] for agent in voters]
        costs = [[x["ktok"] for x in agent] for agent in voters]
        refs = [bank[i,"ref"] for i in indices] if not switch and check(w,t) else []
        r = settle(w, "minimum" if switch else arm, t, d, answers, costs,
                   [x["answer"] for x in refs] if refs else None)
        if not switch:
            for j in range(2):
                past[j].append(r["feedback"][j])
        fee = sum(round(x["usd"]*1e8) for call in [*voters,refs] for x in call)
        spent += fee
        assert fee <= bound and spent <= allowance
        log.append((switch, indices, r["reports"], fee))
    return log


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cap", type=Path, required=True)
    p.add_argument("--live", type=Path, required=True)
    p.add_argument("--out", type=Path, default=os.getenv("SIMIS_RUN_DIR"))
    p.add_argument("--seed", type=int, choices=[SEED], required=True)
    a = p.parse_args()
    print("MMLU-Pro", SEED, platform.python_version(), np.__version__)
    trial, receipts = live_identity.verify(a.live)
    protocol = json.loads((a.live/"protocol.json").read_bytes())
    allowance = protocol["units"]
    write_csv(a.out, "identity_reservations",
              list(actual(trial, receipts, protocol["workloads"], allowance)))
    panel = json.loads(gzip.decompress((a.cap/"panel.json.gz").read_bytes()))
    lock, bank, _, _ = cap_audit.freeze(panel)
    assert lock == json.loads((a.cap/"panel_lock.json").read_bytes()) and lock["core_complete"]
    logs = {(w,arm):rollout(panel["tasks"],bank,w,arm,allowance)
            for w in range(CORE) for arm in ("private","ordinary","minimum")}
    keys = json.loads((a.cap/"panel_keys.json").read_bytes())
    rows = []
    for (w,arm), history in logs.items():
        modes = ["direct"] if arm == "minimum" else ["stop","fallback"]
        for mode in modes:
            use = [x for x in history if not x[0] or mode!="stop"]
            credit = sum(_half(pair,keys[i]) for _,indices,answers,_ in use
                         for i,pair in zip(indices,zip(*answers),strict=True))
            rows.append(dict(workload=w, arm=arm, mode=mode, assigned=SIZE, served=4*len(use),
                             direct_items=4*sum(r[0] for r in use), half_points=credit,
                             accuracy=credit/(2*SIZE), usd=sum(r[3] for r in use)/1e8))
    write_csv(a.out, "cap_fallback", rows)


if __name__ == "__main__":
    main()
