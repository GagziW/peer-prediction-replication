"""Freeze disjoint four-subject workloads, excluding the complete December pilot."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

if __package__:
    from . import select_new as base
else:
    from swarm_pp.joint import select_new as base


PILOT_RUN = "20261212T105230Z-mini-009c60"
PILOT_SHA = "aa69cb13c8269dbb26210cbcf0e0d491e30675d106d1fade16408c7cb71a737f"
BATCH = len(base.SUBJECTS)


def arguments():
    root = Path(os.environ.get("SIMIS_DATA_DIR", Path.home()/"SIMIS"/"datasets"))
    source = root/"swarm-prospective-20261212"
    project = Path(os.environ.get("SIMIS_PROJECT_DIR", root.parent/"projects"/"ai-swarms"))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=source/"mmlu-pro-test.arrow")
    p.add_argument("--previous", type=Path, default=source/"tasks.json")
    p.add_argument("--archive", type=Path,
                   default=project/"submissions"/"AAAI-2027"/"AAAI27_code_data_supplement.zip")
    p.add_argument("--pilot", type=Path,
                   default=root.parent/"runs"/"ai-swarms"/PILOT_RUN/"tasks.json")
    p.add_argument("--cache", type=Path, default=root/"swarm-cache")
    p.add_argument("--extra", nargs="*", type=Path, default=[])
    p.add_argument("--exclude-id", nargs="+", default=[])
    p.add_argument("--workloads", "--blocks", type=int, required=True)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--seed", type=int, choices=[base.SEED], default=base.SEED)
    p.add_argument("--out", type=Path, default=os.getenv("SIMIS_RUN_DIR"))
    args = p.parse_args()
    if sys.version_info[:2] != (3, 11) or not args.out or min(args.workloads, args.rounds) < 1:
        p.error("Use Python 3.11, give an output directory and positive counts")
    return args


def choose(args, rows):
    """Only public task fields enter exclusion and randomization."""
    if base.sha(args.pilot) != PILOT_SHA:
        raise ValueError("Expected the frozen 256-item four-arm December pilot assignments")
    pilot = json.loads(args.pilot.read_text())
    old_ids = {t["item_id"] for t in pilot}
    old_hashes = {t["hash"] for t in pilot}
    old_text = {base.loose(t["question"]) for t in pilot}
    if not len(old_ids) == len(old_hashes) == len(old_text) == 256:
        raise ValueError("Incomplete pilot")
    # select_new.exclusions searches the historical archive, the complete
    # September assignment, result logs, cached IDs and normalized questions.
    # It also reserves an early prefix for historical runs without full ID logs.
    # The pilot is always included even when other exclusion files are supplied.
    cfg = argparse.Namespace(**vars(args))
    cfg.extra = [args.cache, args.pilot, *args.extra]
    tasks, permutations, details = base.select(cfg, rows)
    # base.select shuffles each full subject pool once, then consumes a stream
    # of four-item batches. Neither random order depends on requested size.
    if len(tasks) != BATCH*args.workloads*args.rounds:
        raise ValueError("Incomplete assignment")
    for start in range(0, len(tasks), BATCH):
        batch = tasks[start:start+BATCH]
        if {t["category"] for t in batch} != set(base.SUBJECTS):
            raise ValueError("Subject imbalance")
        for t in batch:
            if (t["item_id"] in old_ids or t["hash"] in old_hashes or
                    base.loose(t["question"]) in old_text):
                raise ValueError("December pilot overlap")
            if len(t["options"]) != 10 or sorted(t["original_option_indices"]) != list(range(10)):
                raise ValueError("Invalid option permutation")
    details.update(december_run=PILOT_RUN, december_tasks=len(pilot),
                   december_tasks_sha256=PILOT_SHA, december_overlap=0,
                   available_balanced_questions=BATCH*min(details["eligible"].values()))
    return tasks, permutations, details


def save(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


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
    tasks, permutations, details = choose(args, public)
    save(out/"tasks.json", tasks)
    # Only after the prompts have been frozen, read the key column for selected
    # rows and translate each key into its displayed option order. No resampling.
    idx = {base.item(row): k for k, row in enumerate(public)}
    gold = table.column("answer_index")
    keys = {t["hash"]: p.index(gold[idx[t["item_id"]]].as_py())
            for t, p in zip(tasks, permutations, strict=True)}
    with os.fdopen(os.open(out/"evaluation_labels.json",
                          os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        json.dump(keys, file, indent=2)
        file.write("\n")
    meta = dict(dataset="TIGER-Lab/MMLU-Pro", dataset_revision=base.REVISION,
                dataset_arrow_sha256=base.TEST_SHA, archive_sha256=base.ARCHIVE_SHA,
                prior_assignment_hash=base.PRIOR_HASH, split="test", seed=args.seed,
                workloads=args.workloads, rounds=args.rounds, subjects=base.SUBJECTS,
                batch=BATCH, task_count=len(tasks), source_revision=os.getenv("SIMIS_REVISION"),
                script_sha256=base.sha(Path(__file__)), selector_sha256=base.sha(Path(base.__file__)),
                python=platform.python_version(), numpy=np.__version__, pyarrow=pa.__version__,
                task_assignment_hash=base.digest(tasks), tasks_file_sha256=base.sha(out/"tasks.json"),
                evaluation_file_sha256=base.sha(out/"evaluation_labels.json"),
                screening="December subject, ten-option and lexical filters on questions and options",
                normalize="Casefolded collapsed whitespace plus NFKC alphanumeric deduplication",
                selection="Full-pool subject shuffles then random subject order per round. "
                          "Fixed per-item option permutations. No label balancing.",
                api_calls=0, **details)
    save(out/"selection_manifest.json", meta)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
