"""Regenerate reference predictions from the original physical models and seeds."""

import argparse
import csv
import json
import math
import os
from collections import Counter
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy
from models import acoustic, periodic
from verify import ROOT, describe, require, EXPECTED

SEED = 612404
FIXED_SITE = (
    9  # Zero-based position in the candidate list, selected on development data.
)
CUTOFFS = {
    "eight": 9.043354212372988,
    "fixed": 10.228080090906387,
    "adaptive": 9.295894885660514,
}
POLICIES = {"eight": "eight", "fixed": "fixed", "adaptive": "ordinary"}


def regenerate(n=1):
    """Check every retained row in the first n original replication profiles."""
    require(1 <= n <= 96, "Choose 1 to 96 profiles")
    with (ROOT / "outcomes.csv").open(encoding="utf-8-sig", newline="") as f:
        reference = {}
        for row in csv.DictReader(f):
            key = row["policy"], int(row["profile"]), int(row["case"])
            require(key not in reference, "Duplicate archived row")
            reference[key] = row
    require(len(reference) == 6912, "Unexpected number of archived rows")
    profiles = acoustic.draw(96, SEED, acoustic.COLD)
    counts = {p: Counter() for p in POLICIES}
    checked = 0
    for i, x in enumerate(profiles[:n]):
        obs, hidden, _, level, rnd, main, weak = acoustic.simulate(x, [SEED, 784, i])
        bank = acoustic.bank(acoustic.direct4, x)
        estimates = acoustic.trial(bank, obs, hidden, rnd, FIXED_SITE, smoke=(i == 0))
        for name, original in POLICIES.items():
            pred = estimates[original]
            for j in range(24):
                key = name, i, j
                r = reference[key]
                require(level[j] == (0 if j < 12 else -24), "Unexpected source level")
                for col, val in (
                    ("main", main[j]),
                    ("weak", "" if j < 12 else weak[j]),
                    ("single_id", pred["a"][j]),
                    ("pair_id", pred["b"][j]),
                ):
                    require(str(val) == r[col], f"{key} {col} mismatch")
                current = r.copy()
                for col, val in (
                    ("score", pred["score"][j]),
                    ("cutoff", CUTOFFS[name]),
                    ("nmse_single_db", pred["db1"][j]),
                    ("nmse_pair_db", pred["db2"][j]),
                ):
                    require(
                        math.isclose(float(r[col]), val, abs_tol=1e-6, rel_tol=1e-8),
                        f"{key} {col} mismatch, expected {r[col]}, observed {val}",
                    )
                    current[col] = val
                actual = describe(current)
                require(actual[3:] == describe(r)[3:], f"{key} classification mismatch")
                counts[name][actual[4]] += 1
                counts[name]["map_pass"] += int(j >= 12 and actual[3])
                checked += 1
        if (i + 1) % 16 == 0:
            print(f"Reproduced {i + 1}/{n} acoustic profiles", flush=True)
    require(checked == 72 * n, "Missing regenerated rows")
    if n == 96:
        for name, c in counts.items():
            score = tuple(
                c[v]
                for v in (
                    "map_pass",
                    "joint_pass",
                    "second_missed",
                    "wrong_pair",
                    "false_addition",
                )
            )
            require(score == EXPECTED[name], f"Unexpected full results for {name}")
    return {"profiles": n, "decisions_checked": checked, "counts": counts}


def scan():
    """Check 81 transfer-matrix and finite-element band-edge pairs independently."""
    with (ROOT / "periodic_scan.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    require(
        [int(r["temperature_C"]) for r in table] == list(range(-40, 41)),
        "Temperature grid changed",
    )
    errors = []
    inside = []
    for row in table:
        t = int(row["temperature_C"])
        observed = periodic.edges(t)
        fields = (
            "gap_lower_Hz",
            "gap_upper_Hz",
            "bare_mode_Hz",
            "fe_lower_Hz",
            "fe_upper_Hz",
        )
        expected = [float(row[k]) for k in fields]
        np.testing.assert_allclose(
            observed, expected, rtol=0, atol=1e-5, err_msg=f"{t} C"
        )
        lo, hi, mode, a, b = observed
        require(lo < hi and a < b, "Inverted band edges")
        require((lo <= mode <= hi) == (a <= mode <= b), "Disagreement about coverage")
        if lo <= mode <= hi:
            inside.append(t)
        errors.extend((abs(lo - a), abs(hi - b)))
    require(inside == list(range(20, 29)), "Coverage window changed")
    require(max(errors) < 1e-4, "Transfer and finite-element solvers disagree")
    return {
        "temperatures": len(table),
        "outside": len(table) - len(inside),
        "covered_C": inside,
        "max_edge_difference_Hz": max(errors),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="run all 96 acoustic profiles"
    )
    parser.add_argument("--json", type=Path, help="write results to a new JSON file")
    args = parser.parse_args()
    report = {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "seed": SEED,
        "periodic": scan(),
        "acoustics": regenerate(96 if args.full else 1),
    }
    output = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            f.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
