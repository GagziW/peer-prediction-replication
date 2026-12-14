"""Freeze eight disjoint workloads of 16 batches, each three math and one economics."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import re
import sys
import unicodedata

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

from . import select_new as base
from .cap_orders import TASK_SHA
from .fresh5 import PILOT_RUN, PILOT_SHA, save


CAP_RUN = "20261213T050256Z-mini-c308b5"
WORKLOADS, ROUNDS = 8, 16
SLOTS = ("math", "math", "math", "economics")
QUOTAS = Counter(SLOTS)


def arguments():
    root = Path(os.environ.get("SIMIS_DATA_DIR", Path.home()/"SIMIS"/"datasets"))
    source = root/"swarm-prospective-20261212"
    project = Path(os.environ.get("SIMIS_PROJECT_DIR", root.parent/"projects"/"ai-swarms"))
    runs = root.parent/"runs"/"ai-swarms"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=source/"mmlu-pro-test.arrow")
    p.add_argument("--previous", type=Path, default=source/"tasks.json")
    p.add_argument("--archive", type=Path,
                   default=project/"submissions"/"AAAI-2027"/"AAAI27_code_data_supplement.zip")
    p.add_argument("--pilot", type=Path, default=runs/PILOT_RUN/"tasks.json")
    p.add_argument("--cap", type=Path, default=runs/CAP_RUN/"tasks.json")
    p.add_argument("--cache", type=Path, default=root/"swarm-cache")
    p.add_argument("--extra", nargs="*", type=Path, default=[])
    p.add_argument("--exclude-id", nargs="+", default=[])
    p.add_argument("--seed", type=int, choices=[base.SEED], default=base.SEED)
    p.add_argument("--out", type=Path, default=os.getenv("SIMIS_RUN_DIR"))
    args = p.parse_args()
    if sys.version_info[:2] != (3, 11) or not args.out:
        p.error("Use Python 3.11 and supply SIMIS_RUN_DIR or --out")
    return args


def choose(args, rows):
    """Keep the original screen and prompt, changing only the subjects and quotas."""
    if base.sha(args.pilot) != PILOT_SHA or base.sha(args.cap) != TASK_SHA:
        raise ValueError("Expected the frozen 256-item pilot and 768-item cap panel")
    cfg = argparse.Namespace(**vars(args))
    cfg.extra = [args.cache, args.pilot, args.cap, *args.extra]
    blocked, seen, coarse, meta = base.exclusions(cfg, rows)
    for path, digest, count in ((args.pilot, PILOT_SHA, 256), (args.cap, TASK_SHA, 768)):
        prior = json.loads(path.read_text())
        if (len(prior) != count or meta["extra_sources_sha256"].get(digest) != count
                or any(t["item_id"] not in blocked or base.loose(t["question"]) not in coarse
                       for t in prior)):
            raise ValueError(f"Incomplete exclusion of {path}")

    pools = {subject: [] for subject in QUOTAS}
    skipped = Counter()
    for row in sorted(rows, key=lambda x: x["question_id"]):
        s, q, choices = row["category"], row["question"], row["options"]
        if s not in pools:
            continue
        if base.item(row) in blocked or base.norm(q) in seen or base.loose(q) in coarse:
            skipped["previous_or_duplicate"] += 1
            continue
        if not q.strip() or len(choices) != 10 or any(not x or not x.strip() for x in choices):
            skipped["format"] += 1
            continue
        if base.BLOCK.search(unicodedata.normalize("NFKC", "\n".join([q] + choices))):
            skipped["screen"] += 1
            continue
        seen.add(base.norm(q))
        coarse.add(base.loose(q))
        pools[s].append(row)

    counts = {s: len(pool) for s, pool in pools.items()}
    capacity = min(counts[s] // n for s, n in QUOTAS.items())
    if capacity < WORKLOADS * ROUNDS:
        raise ValueError(f"Too few eligible questions. Available by category {counts}")
    rng = np.random.default_rng(args.seed)
    for pool in pools.values():
        rng.shuffle(pool)
    # Secondary screen after review of the unlabelled candidate list.
    # Filtering after the shuffle keeps the relative order of unaffected items.
    rejected = []
    for pool in pools.values():
        for r in pool:
            words = " ".join([r["question"], *r["options"]])
            if (re.search(r"\b(?:projectile|cannon)\w*", words, re.I) or
                    len({base.norm(v) for v in r["options"]}) != 10):
                rejected.append(base.item(r))
        pool[:] = [r for r in pool if base.item(r) not in rejected]
    meta["additional_exclusions"] = sorted(rejected)
    capacity = min(len(pools[s]) // n for s, n in QUOTAS.items())
    assert capacity >= WORKLOADS * ROUNDS
    tasks = []
    for w in range(WORKLOADS):
        for t in range(ROUNDS):
            for slot, pos in enumerate(rng.permutation(len(SLOTS))):
                s = SLOTS[pos]
                row = pools[s].pop()
                q = row["question"]
                h = base.digest(base.norm(q))
                p = np.random.default_rng(int(h[:16], 16) ^ args.seed).permutation(10).tolist()
                opts = [row["options"][ix] for ix in p]
                prompt = ("Choose the correct option. Reply with just its uppercase letter, no explanation.\n"
                          + q + "\n" + "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(opts)))
                tasks.append(dict(hash=h, item_id=base.item(row), category=s, question=q,
                                  options=opts, original_option_indices=p, prompt=prompt,
                                  index=len(tasks), split="online", workload=w, round=t, slot=slot))
            if Counter(x["category"] for x in tasks[-len(SLOTS):]) != QUOTAS:
                raise ValueError("Invalid batch composition")
    if (len(tasks) != WORKLOADS * ROUNDS * len(SLOTS)
            or len({x["item_id"] for x in tasks}) != len(tasks)
            or len({base.loose(x["question"]) for x in tasks}) != len(tasks)):
        raise ValueError("Incomplete or duplicate assignment")
    meta.update(eligible=counts, exclusions_by_reason=dict(skipped),
                available_balanced_questions=capacity * len(SLOTS),
                december_run=PILOT_RUN, december_tasks=256, december_tasks_sha256=PILOT_SHA,
                december_overlap=0, cap_run=CAP_RUN, cap_tasks=768, cap_tasks_sha256=TASK_SHA,
                cap_overlap=0)
    return tasks, meta


def main():
    args = arguments()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any((out/v).exists() for v in ("tasks.json", "evaluation_labels.json", "selection_manifest.json")):
        raise FileExistsError("Use a fresh output directory")
    if base.sha(args.dataset) != base.TEST_SHA or base.sha(args.archive) != base.ARCHIVE_SHA:
        raise ValueError("Expected the pinned September Arrow dataset and historical archive")
    table = ipc.open_stream(str(args.dataset)).read_all()
    public = table.select(["question_id", "question", "options", "category"]).to_pylist()
    tasks, details = choose(args, public)
    save(out/"tasks.json", tasks)
    # Prepare the isolated evaluation file only after freezing every prompt.
    idx = {base.item(row): k for k, row in enumerate(public)}
    gold = table.column("answer_index")
    keys = {t["hash"]: t["original_option_indices"].index(gold[idx[t["item_id"]]].as_py())
            for t in tasks}
    with os.fdopen(os.open(out/"evaluation_labels.json",
                          os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        json.dump(keys, file, indent=2)
        file.write("\n")
    meta = dict(dataset="TIGER-Lab/MMLU-Pro", dataset_revision=base.REVISION,
                dataset_arrow_sha256=base.TEST_SHA, archive_sha256=base.ARCHIVE_SHA,
                prior_assignment_hash=base.PRIOR_HASH, split="test", seed=args.seed,
                workloads=WORKLOADS, rounds=ROUNDS, subjects=list(QUOTAS), per_batch=dict(QUOTAS),
                batch=len(SLOTS), task_count=len(tasks), source_revision=os.getenv("SIMIS_REVISION"),
                script_sha256=base.sha(Path(__file__)), selector_sha256=base.sha(Path(base.__file__)),
                python=platform.python_version(), numpy=np.__version__, pyarrow=pa.__version__,
                task_assignment_hash=base.digest(tasks), tasks_file_sha256=base.sha(out/"tasks.json"),
                evaluation_file_sha256=base.sha(out/"evaluation_labels.json"),
                screening="Math and economics, December ten-option and lexical filters",
                normalize="Casefolded collapsed whitespace plus NFKC alphanumeric deduplication",
                selection="Full-pool subject shuffles then shuffled 3:1 slots per round. "
                          "Fixed per-item option permutations. No label balancing.",
                api_calls=0, **details)
    save(out/"selection_manifest.json", meta)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
