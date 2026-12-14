"""Check MMLU-Pro assignment metadata against the public response panels."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from export_assignments import ROSTER_HASH, SIZES, digest, validate

HERE = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=HERE.parent)
    root = parser.parse_args().root
    rows = [json.loads(line) for line in (HERE / "assignments.jsonl").read_text().splitlines()]
    validate(rows)
    splits = {s: [r for r in rows if r["split"] == s] for s in SIZES}
    roster = json.loads((HERE / "roster.json").read_text())
    check(digest(roster) == ROSTER_HASH, "Roster digest")
    bank = json.loads(gzip.decompress((root / "data/bank.json.gz").read_bytes()))
    check(bank["models"] == [m["name"] for m in roster], "Model order")
    check(bank["settings"] == [[a["name"] for a in m["actions"]] for m in roster], "Action order")
    for split in ("calibration", "confirmation"):
        subjects = [r["category"] for r in splits[split]]
        check(bank[split]["subject"] == subjects, "Bank subject order")
        counts = Counter(call[3] for call in bank[split]["calls"])
        check(counts == {i: 40 for i in range(SIZES[split])}, "Bank call counts")

    ref = json.loads((root / "data/glm_reference.json").read_text())
    check(len(ref) == SIZES["confirmation"], "GLM response count")
    for r, x in zip(splits["confirmation"], ref):
        for src, dst in (("item_id", "item"), ("hash", "task_hash"),
                         ("category", "topic"), ("index", "i"),
                         ("original_option_indices", "original_option_indices")):
            check(r[src] == x[dst], f"GLM {src} mismatch")

    protocol = json.loads((root / "live/online_protocol.json").read_text())
    models = {m["name"]: m for m in roster}
    selected = [models[name] for name in protocol["models"]]
    check(digest(selected) == protocol["roster_hash"], "Online model roster")
    hashes = [r["hash"] for r in splits["online"]]
    check(hashes == protocol["task_hashes"], "Online protocol order")
    expected = Counter((h, method, model) for h in hashes
                       for method in protocol["methods"] for model in protocol["models"])
    with (root / "live/verification/audited_assignments.csv").open(newline="") as f:
        observed = Counter((r["task_hash"], r["method"], r["model"]) for r in csv.DictReader(f))
    check(observed == expected, "Online panel")
    print(f"Verified {len(rows)} assignments, {len(roster)} models, "
          f"{len(ref)} GLM rows and {observed.total()} online calls.")


if __name__ == "__main__":
    main()
