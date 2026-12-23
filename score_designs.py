"""Score independent evaluations of inverse-design candidates, with at most five per target.

The inputs must come from the evaluator. Never treat a generator's self-reported
geometry checks, band edges or transmission reductions as independent evidence.
"""

import argparse
import csv
import json
import math
from pathlib import Path


def number(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("All numeric fields must be finite")
    return x


def interval(row):
    lo, hi = number(row["low_hz"]), number(row["high_hz"])
    if not 0 < lo < hi:
        raise ValueError("Expected 0 < low_hz < high_hz")
    return lo, hi


def score(target_rows, reviews):
    targets = {}
    for row in target_rows:
        name = row["target_id"].strip()
        if not name or name in targets:
            raise ValueError("Blank or duplicate target ID")
        targets[name] = interval(row)
    if not targets:
        raise ValueError("No targets")
    seen = set()
    solved = set()
    invalid = 0
    errors = []
    for row in reviews:
        name = row["target_id"].strip()
        slot = int(row["slot"])
        key = name, slot
        if name not in targets or key in seen or not 1 <= slot <= 5:
            raise ValueError(
                "Unknown target, duplicate design or slot outside 1 through 5"
            )
        seen.add(key)
        status = row["status"].strip()
        if status in {"invalid", "timeout", "solver_error"}:
            invalid += 1
            continue
        if status != "verified":
            raise ValueError(
                "Status must be verified, invalid, timeout or solver_error"
            )
        low, high = interval(row)
        a, b = targets[name]
        worst = max(abs(low - a) / a, abs(high - b) / b)
        errors.append(worst)
        # Account only for floating-point roundoff at the inclusive 2% boundary.
        reduction = number(row["min_reduction_db"])
        if worst <= 0.02 + 1e-12 and reduction >= 10:
            solved.add(name)
    return {
        "targets": len(targets),
        "attempted_slots": len(seen),
        "invalid_or_failed_slots": invalid,
        "targets_passed": len(solved),
        "targets_failed": len(targets) - len(solved),
        "fraction_passing_within_five": len(solved) / len(targets),
        "mean_worst_relative_edge_error_on_verified": sum(errors) / len(errors)
        if errors
        else None,
        "unsolved_ids": sorted(set(targets) - solved),
    }


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("targets")
    cli.add_argument("reviews")
    args = cli.parse_args()
    print(
        json.dumps(
            score(read_csv(args.targets), read_csv(args.reviews)),
            indent=2,
            allow_nan=False,
        )
    )
