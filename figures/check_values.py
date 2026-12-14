"""Verify the numbers in the overview and full-forwarding TikZ figures offline."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
import re


def check(actual, expected, name):
    if actual != expected:
        raise ValueError(f"{name}: found {actual}, expected {expected}")


def table(folder, name):
    with (folder / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def overview(folder, source):
    k, labels = 16, 10
    ratios = [Fraction(k, k + 1), Fraction(1, k),
              Fraction(2 * (labels - 1), 3 * labels - 2), Fraction(1, labels)]
    bars = re.findall(r"4\.02\+6\.11(?:\*(\d+))?/(\d+)", source)
    check([Fraction(int(n or 1), int(d)) for n, d in bars], ratios, "Theory bars")
    text = re.findall(r"\\bfseries ([0-9.]+)\\%", source)
    check(text, [f"{float(x * 100):.{p}f}" for x, p in zip(ratios, [1, 2, 1, 1])],
          "Theory percentages")

    deltas = []
    for name, size, batches in [("live", 32, 8), ("identity", 64, 5)]:
        rows = table(folder, name + "_workloads")
        scores = []
        for arm in ("private", "ordinary"):
            selected = [r for r in rows if r["arm"] == arm and r.get("period", "all") == "all"]
            check(sorted(int(r["workload"]) for r in selected), list(range(batches)), name)
            for r in selected:
                check(int(r.get("assigned", size)), size, "Assigned per workload")
                check(float(r["accuracy"]), int(r["half_points"]) / (2 * size), "Accuracy")
            scores.append(sum(int(r["half_points"]) for r in selected))
        deltas.append((Fraction(scores[0] - scores[1], 2), batches * size))

    bars = re.findall(r"7\.075([+-])\.25\*100\*([\d.]+)/(\d+)", source)
    check([(Fraction(sign + value), int(n)) for sign, value, n in bars], deltas, "Trial bars")
    check(re.findall(r"n=(\d+)", source), [str(n) for _, n in deltas], "Trial sizes")
    signed = [f"{float(100 * x / n):+.2f}" for x, n in deltas]
    check(re.findall(r"\\mathbf\{([+-][\d.]+)\}", source), signed, "Trial labels")
    print("Theory scores (%)", *text)
    print("Private minus ordinary (percentage points)", *signed)


def outcomes(folder, source):
    plotted = re.findall(r"/(\d+)/\w+/\{(\d+,\d+,\d+,\d+)\}", source)
    starts = ("near_truth", "near_pairs", "permutations", "iid")
    expected = []
    for name, designs, size in [("coded", ["ordinary", "centered", "shared", "private"], 16),
                                ("anchor", ["centered", "private"], 96)]:
        rows = table(folder, name + "_endpoints")
        for design in designs:
            counts = []
            for start in starts:
                group = [r for r in rows if r["design"] == design and r["start"] == start]
                check(len(group), size, f"{name}/{design}/{start}")
                check(len({(r.get("anchor"), r["stream"]) for r in group}), size, "Distinct profiles")
                count = 0
                for r in group:
                    forwards = r["maps"].split("|") == ["0123456789"] * 6
                    check(int(r["identity"]), int(forwards), "Full forwarding flag")
                    count += forwards
                counts.append(str(count))
            expected.append((str(size), ",".join(counts)))
    check(plotted, expected, "Full forwarding counts and denominators")
    print("Verified 24 full forwarding counts and denominators.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", nargs="?", type=Path, help="Replay output directory (default: expected)")
    parser.add_argument("--figures", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    folder = args.tables or args.figures.parent / "expected"
    overview(folder, (args.figures / "overview.tex").read_text(encoding="utf-8"))
    outcomes(folder, (args.figures / "outcomes.tex").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
