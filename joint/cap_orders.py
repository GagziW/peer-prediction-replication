"""Create a deterministic, label-free Runpod request manifest."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

SEED, SIZE, CORE, TOTAL = 42, 48, 12, 16
TASK_SHA = "1cf469982740523730bd3e53bd28de729b9eb12a5970ea05c8098617bca6e8ea"
MODELS = ("zai-org/GLM-5.3", "kimi-k2.6", "kimi-k3")
# Integer hundred-millionths of a dollar per token.
RATES = ((77, 242), (95, 400), (300, 1500))
LIMIT = 2_000_000_000 - 195_625_099 - 26_000_000


def order(index, mi, high, cap, length, variant, slot):
    n = length + 1024
    pi, po = RATES[mi]
    return dict(tag=f"{index}_{variant}", ix=index, mi=mi, a=int(high), max_tokens=cap,
                n=n, reserve=pi*n + po*cap, slot=slot, variant=variant)


def bundle(index, length):
    w = index // SIZE
    swap = int(np.random.default_rng([SEED, 612, w]).integers(2))
    seq = np.random.default_rng([SEED, 613, index]).permutation(7)
    out = []
    for pos in seq.tolist():
        if pos == 0:
            out.append(order(index, 0, False, 512, length, "ref", pos))
            continue
        mi, level = 1 + (pos-1) % 2, (pos-1)//2
        long = level > 0 and ((level-1) ^ swap)
        variant = ("low" if not level else "long" if long else "short") + str(mi)
        out.append(order(index, mi, level > 0, 3072 if long else 512, length, variant, pos))
    return out


if __name__ == "__main__":
    path = Path(os.environ["SIMIS_DATA_DIR"]).parent/"runs"/"ai-swarms"/"20261213T050256Z-mini-c308b5"/"tasks.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TASK_SHA
    tasks = json.loads(path.read_text())
    assert len(tasks) == SIZE * TOTAL
    with (Path(os.environ["SIMIS_RUN_DIR"])/"orders.jsonl").open("x") as stream:
        for i, t in enumerate(tasks):
            assert (i, i//SIZE, i%SIZE//4, i%4) == (t["index"], t["workload"], t["round"], t["slot"])
            print(json.dumps(bundle(i, len(t["prompt"].encode()))), file=stream)
    print("seed", SEED, "MMLU-Pro", TASK_SHA, "numpy", np.__version__, "items", len(tasks))
