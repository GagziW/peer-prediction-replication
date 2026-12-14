"""Export only the 959 analyzed MMLU-Pro assignments and the reviewed roster."""
import argparse
import hashlib
import json
import re
from pathlib import Path

SIZES = {"calibration": 252, "confirmation": 182, "online": 525}
FIELDS = ("split", "index", "item_id", "hash", "category", "original_option_indices")
CATEGORIES = {
    "biology", "business", "chemistry", "computer science", "economics",
    "engineering", "health", "history", "law", "math", "other",
    "philosophy", "physics", "psychology",
}
ROSTER_HASH = "d965ebeb07f551b65bdd734fa901b63ef4b5363c4b1e257d5b639b701f7889f4"
TASKS_HASH = "4c5362194d323fcde13943acefaffb26afc058e53e00d0fc0a03a770afd80ffe"


def digest(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def question_hash(question):
    return digest(" ".join(str(question).split()).casefold())


def validate(rows):
    expected = [(s, i) for s, n in SIZES.items() for i in range(n)]
    if [(r["split"], r["index"]) for r in rows] != expected:
        raise ValueError("Wrong assignment order or size")
    for r in rows:
        perm = r["original_option_indices"]
        if not (set(r) == set(FIELDS) and type(r["index"]) is int
                and re.fullmatch(r"mmlupro-[0-9]+", r["item_id"])
                and re.fullmatch(r"[0-9a-f]{64}", r["hash"])
                and r["category"] in CATEGORIES
                and all(type(i) is int for i in perm)
                and sorted(perm) == list(range(10))):
            raise ValueError("Invalid assignment metadata")
    for key in ("item_id", "hash"):
        if len(set(r[key] for r in rows)) != len(rows):
            raise ValueError("Duplicate assignment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    tasks = json.loads((args.study / "tasks.json").read_text())
    roster = json.loads((args.study / "roster.json").read_text())
    if digest(tasks) != TASKS_HASH or digest(roster) != ROSTER_HASH:
        raise ValueError("Input differs from the reviewed snapshot")
    rows = []
    for split, size in SIZES.items():
        for task in [t for t in tasks if t["split"] == split][:size]:
            if question_hash(task["question"]) != task["hash"]:
                raise ValueError("Question digest mismatch")
            rows.append({k: task[k] for k in FIELDS})
    validate(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    (args.out / "assignments.jsonl").write_text(payload, encoding="utf-8")
    (args.out / "roster.json").write_text(json.dumps(roster, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
