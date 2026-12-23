"""Summarize two independent pilot reviews without changing labels or state."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from ops.recheck_data import require


def compare(rows, first, second):
    names = [f["reviewer"].strip().casefold() for f in (first, second)]
    require(all(names) and len(set(names)) == 2, "Two independent reviewers required")
    require(first["panel"] and first["panel"] == second["panel"], "Different panels")
    keyed = {}
    for row in rows:
        k = row["blind_pilot_key"]
        if k:
            require(k not in keyed, "Duplicate pilot key")
            keyed[k] = row
    require(
        keyed and keyed.keys() == first["answers"].keys() == second["answers"].keys(),
        "Different or incomplete pilot",
    )
    counts = Counter()
    for k, row in keyed.items():
        votes = {form["answers"][k] for form in (first, second)}
        require(votes <= {"OK", "WRONG", "UNSURE"}, "Unknown vote")
        label = "unresolved"
        if votes == {"OK"}:
            label = "both_ok"
        elif votes == {"WRONG"}:
            label = "both_wrong"
        counts[
            (row["group"], row["s35_status"], row["s36_diagnostic_if_review"], label)
        ] += 1
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audit", type=Path)
    p.add_argument("votes", type=Path, nargs=2)
    args = p.parse_args()
    with args.audit.open(encoding="utf-8-sig", newline="") as f:
        result = compare(
            csv.DictReader(f),
            *(json.loads(v.read_text(encoding="utf-8")) for v in args.votes),
        )
    print("group old_status diagnostic human_agreement count")
    for key, n in sorted(result.items()):
        print(*key, n)


if __name__ == "__main__":
    main()
