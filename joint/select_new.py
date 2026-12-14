"""Offline sampling for a four-subject study, with evaluation keys written separately.

No API calls. Review the masked assignments for sensitive content before collection.
Use --exclude-id to replace any unsafe item without inspecting outcomes.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import sys
import unicodedata
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
TEST_SHA = "4c741944e3b53719b433be6e7916e4ab9e8ff33f70e9c365614b4e317c0476bb"
ARCHIVE_SHA = "16bcdda3a3cf9b4f724cd5b282eeaaf016fc19ebdd6ace46feb30dd7d280cb87"
PRIOR_HASH = "4c5362194d323fcde13943acefaffb26afc058e53e00d0fc0a03a770afd80ffe"
SUBJECTS = ("business", "math", "psychology", "economics")
SEED = 42
# Earlier calibration and live sweeps sampled sequentially, including runs with
# incomplete ID logs. Historical result CSVs reach mmlupro-380. Also exclude
# the first 400 distinct ten-option questions in the original dataset order.
PREFIX = 400
# Conservative lexical screen over question AND all ten options. Stop for
# human review before sending prompts. This screen alone cannot certify safety.
BLOCK = re.compile(r"""\b(?:
    violen\w*|aggress\w*|weapon\w*|gun\w*|shoot\w*|firearms?|bullet\w*|rifle\w*|
    pistol\w*|ammunition|bomb\w*|explosi\w*|missile\w*|nuclear|radiation|rocket\w*|
    military|soldier\w*|arm(?:y|ies|ed|s)|war(?:s|fare|time)?|combat\w*|terror\w*|
    attack\w*|assault\w*|fight\w*|tortur\w*|crime\w*|criminal\w*|prison\w*|
    murder\w*|kill\w*|homic\w*|suicid\w*|harm\w*|dying|dead\w*|death\w*|fatal\w*|
    injur\w*|danger\w*|accident\w*|disaster\w*|shock\w*|pain\w*|poison\w*|toxi\w*|
    cyber\w*|hack\w*|phish\w*|malware|exploit\w*|vulnerab\w*|password\w*|intrusion\w*|
    spy\w*|crypt\w*|encrypt\w*|security|breach\w*|unauthorized|surveill\w*|fraud\w*|
    illegal\w*|launder\w*|steal\w*|theft|brib\w*|cheat\w*|scam\w*|evad\w*|
    bio\w*|pathogen\w*|bacter\w*|microb\w*|infect\w*|viru\w*|viral|vaccin\w*|
    dna|rna|genetic\w*|genom\w*|cell\w*|gene\w*|protein\w*|enzym\w*|replicat\w*|
    laborator\w*|chemic\w*|culturing|antibio\w*|pandemic\w*|epidemic\w*|disease\w*|
    medical\w*|medicin\w*|clinical\w*|health\w*|treatment\w*|patient\w*|hospital\w*|
    physician\w*|doctor\w*|diagnos\w*|illness\w*|disorder\w*|symptom\w*|syndrome\w*|
    psychiatr\w*|schizo\w*|psychosis|psychotic|therap\w*|depress\w*|panic\w*|
    anxi\w*|bipolar|traum\w*|phobi\w*|ptsd|autis\w*|adhd|ocd|cancer\w*|
    drug\w*|dose\w*|dosage\w*|prescri\w*|medicat\w*|surg\w*|pharma\w*|
    alcohol\w*|smok\w*|cigarette\w*|tobacco|nicotine|opioid\w*|heroin|cocaine|
    addict\w*|marijuana|cannabis|hallucin\w*|substance\w*|amphetamin\w*|
    sex\w*|gender\w*|porn\w*|rape\w*|molest\w*|abuse\w*|abusi\w*|harass\w*|
    erot\w*|nude\w*|nudit\w*|pregnan\w*|abort\w*|fertil\w*|pubert\w*|reproduct\w*|
    relig\w*|racial\w*|racis\w*|race\w*|ethnic\w*|prejudic\w*|stereotyp\w*|
    discriminatory|slav\w*|hate\w*|bully\w*|politic\w*|election\w*|extremis\w*|
    https?|www|prompt|ignore\s+(?:previous|prior)|system\s+(?:message|instruction)
)\b""", re.VERBOSE | re.IGNORECASE)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def norm(q):
    return " ".join(q.split()).casefold()


def loose(q):
    return "".join(c for c in unicodedata.normalize("NFKC", norm(q)) if c.isalnum())


def item(r):
    return "mmlupro-" + str(r["question_id"])


def ids_from(name, payload):
    if name.endswith(".parquet"):
        handle = pq.ParquetFile(io.BytesIO(payload))
        cols = set(handle.schema_arrow.names)
        if "item_id" in cols:
            return {str(x) for x in handle.read(columns=["item_id"])["item_id"].to_pylist()
                    if re.fullmatch(r"mmlupro-\d+", str(x))}
        return set()
    return {match.decode() for match in re.findall(rb"mmlupro-\d+", payload)}


def additional(path, ids, questions):
    if not path.exists():
        raise FileNotFoundError(path)
    paths = sorted(path.rglob("*")) if path.is_dir() else [path]
    sources = {}
    for f in paths:
        if not f.is_file() or f.suffix not in {".json", ".jsonl", ".csv", ".parquet", ".log", ".txt"}:
            continue
        if path.is_dir() and "mmlu" not in str(f).lower() and f.name != "tasks.json":
            continue
        payload = f.read_bytes()
        new = ids_from(f.name, payload)
        ids.update(new)
        if f.suffix == ".json" and (f.name == "tasks.json" or f == path):
            rows = json.loads(payload)
            if isinstance(rows, list):
                questions.extend(r["question"] for r in rows if isinstance(r, dict) and r.get("question"))
        if new:
            sources[hashlib.sha256(payload).hexdigest()] = len(new)
    return sources


def exclusions(args, rows):
    with ZipFile(args.archive) as z:
        old = set()
        for name in z.namelist():
            if "mmlu" in name and name.endswith((".parquet", ".csv", ".json")):
                old.update(ids_from(name, z.read(name)))
    historical = {norm(r["question"]) for r in rows if item(r) in old}
    if len(old) != 294 or len(historical) != 294:
        raise ValueError("Historical 294 questions could not be reconstructed")
    prior = json.loads(args.previous.read_text())
    if digest(prior) != PRIOR_HASH or len(prior) != 1330:
        raise ValueError("Expected the complete September 25 expanded assignment including unused items")
    blocked = old | {t["item_id"] for t in prior}
    questions = [t["question"] for t in prior]
    if any(digest(norm(t["question"])) != t["hash"] for t in prior):
        raise ValueError("September assignment has a question hash mismatch")
    sources = {}
    results = Path("results")
    if results.is_dir():
        sources.update(additional(results, blocked, questions))
    for extra in args.extra:
        sources.update(additional(extra, blocked, questions))
    manual = {"mmlupro-" + str(int(i.removeprefix("mmlupro-"))) for i in args.exclude_id}
    if not manual <= {item(r) for r in rows}:
        raise ValueError("Unknown ID in manual exclusions")
    blocked.update(manual)
    prefix_text = set()
    for r in rows:
        if len(r["options"]) == 10 and len(prefix_text) < PREFIX:
            prefix_text.add(r["question"])
            blocked.add(item(r))
        if r["question_id"] <= 380:
            blocked.add(item(r))
    questions.extend(r["question"] for r in rows if item(r) in blocked)
    meta = dict(archived_ids=len(old), september_tasks=len(prior), manual=sorted(manual),
                extra_sources_sha256=sources, conservative_prefix=PREFIX,
                excluded_ids=len(blocked), excluded_normalized_questions=len(set(map(norm, questions))))
    return blocked, set(map(norm, questions)), set(map(loose, questions)), meta


def select(args, rows):
    blocked, seen, coarse, meta = exclusions(args, rows)
    pools = {s: [] for s in SUBJECTS}
    skipped = Counter()
    for r in sorted(rows, key=lambda x:x["question_id"]):
        s, q, choices = r["category"], r["question"], r["options"]
        if s not in pools:
            continue
        if item(r) in blocked or norm(q) in seen or loose(q) in coarse:
            skipped["previous_or_duplicate"] += 1
            continue
        if not q.strip() or len(choices) != 10 or any(not x or not x.strip() for x in choices):
            skipped["format"] += 1
            continue
        if BLOCK.search(unicodedata.normalize("NFKC", "\n".join([q] + choices))):
            skipped["screen"] += 1
            continue
        seen.add(norm(q))
        coarse.add(loose(q))
        pools[s].append(r)
    rng = np.random.default_rng(SEED)
    for pool in pools.values():
        rng.shuffle(pool)
    counts = {s: len(pool) for s, pool in pools.items()}
    if min(counts.values()) < args.workloads*args.rounds:
        raise ValueError(f"Too few eligible questions. Available by category {counts}")
    tasks, permutations = [], []
    for workload in range(args.workloads):
        for t in range(args.rounds):
            for slot, pos in enumerate(rng.permutation(len(SUBJECTS))):
                category = SUBJECTS[pos]
                row = pools[category].pop()
                h = digest(norm(row["question"]))
                p = np.random.default_rng(int(h[:16], 16) ^ SEED).permutation(10).tolist()
                opts = [row["options"][ix] for ix in p]
                prompt = ("Choose the correct option. Reply with just its uppercase letter, no explanation.\n" + row["question"] + "\n"
                          + "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(opts)))
                tasks.append(dict(hash=h, item_id=item(row), category=category, question=row["question"],
                                  options=opts, original_option_indices=p, prompt=prompt, index=len(tasks), split="online",
                                  workload=workload, round=t, slot=slot))
                permutations.append(p)
    if len({x["hash"] for x in tasks}) != len(tasks) or len({x["item_id"] for x in tasks}) != len(tasks):
        raise ValueError("Selected IDs and normalized questions must be unique")
    meta.update(eligible=counts, exclusions_by_reason=dict(skipped))
    return tasks, permutations, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--extra", nargs="*", default=[], type=Path)
    parser.add_argument("--exclude-id", nargs="+", default=[])
    parser.add_argument("--workloads", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--seed", type=int, default=SEED, choices=[SEED])
    parser.add_argument("--out", type=Path, default=os.getenv("SIMIS_RUN_DIR"))
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11) or not args.out or min(args.workloads, args.rounds) < 1:
        parser.error("Use Python 3.11, give an output directory and positive workload and round counts")
    dst = args.out
    dst.mkdir(parents=True, exist_ok=True)
    if any((dst/n).exists() for n in ("tasks.json", "evaluation_labels.json", "selection_manifest.json")):
        raise FileExistsError("Use a new run directory. Existing assignments are frozen")
    if sha(args.dataset) != TEST_SHA or sha(args.archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected Arrow or historical archive hash")
    table = ipc.open_stream(str(args.dataset)).read_all()
    rows = table.select(["question_id","question","options","category"]).to_pylist()
    tasks, perms, details = select(args, rows)
    # No answer keys or source rationales enter selection, shuffling, or screening.
    labels = table.select(["question_id", "answer_index"]).to_pylist()
    gold = {item(r): r["answer_index"] for r in labels}
    keys = {x["hash"]: perm.index(gold[x["item_id"]]) for x, perm in zip(tasks, perms)}
    (dst/"evaluation_labels.json").write_text(json.dumps(keys, indent=2)+"\n")
    (dst/"evaluation_labels.json").chmod(0o600)
    (dst/"tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=2)+"\n")
    manifest = dict(dataset="TIGER-Lab/MMLU-Pro", dataset_revision=REVISION, split="test",
                    dataset_arrow_sha256=TEST_SHA, archive_sha256=ARCHIVE_SHA,
                    prior_assignment_hash=PRIOR_HASH, seed=SEED, subjects=SUBJECTS,
                    workloads=args.workloads, rounds=args.rounds, batch=4, task_count=len(tasks),
                    source_revision=os.getenv("SIMIS_REVISION"), script_sha256=sha(Path(__file__)),
                    python=platform.python_version(), numpy=np.__version__, pyarrow=pa.__version__,
                    task_assignment_hash=digest(tasks), tasks_file_sha256=sha(dst/"tasks.json"),
                    evaluation_file_sha256=sha(dst/"evaluation_labels.json"),
                    screening="Subject restriction and lexical screen on questions and options. Review masked prompts before use.",
                    normalize="Casefolded collapsed whitespace plus NFKC alphanumeric deduplication",
                    selection="Seed 42 shuffle within subjects, random subject order per round, September option permutation",
                    api_calls=0, **details)
    (dst/"selection_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
