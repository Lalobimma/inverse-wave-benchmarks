"""Score archived synthetic acoustic outcomes with the Python standard library."""

import csv
import itertools
import math
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
PAIRS = list(itertools.combinations(range(12), 2))
N = 1152
EXPECTED = {
    "eight": (1148, 433, 474, 244, 62),
    "fixed": (1150, 493, 492, 167, 60),
    "adaptive": (1152, 625, 386, 141, 63),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def describe(row):
    # A score exactly on the threshold is a single-source decision.
    declare_two = float(row["score"]) > float(row["cutoff"])
    db = float(row["nmse_pair_db"] if declare_two else row["nmse_single_db"])
    pass_map = db <= -10
    active = tuple(sorted(int(row[k]) for k in ("main", "weak") if row[k] != ""))
    pred = PAIRS[int(row["pair_id"])] if declare_two else (int(row["single_id"]),)
    if len(active) == 1:
        kind = "false_addition" if declare_two else "single_call"
    elif not declare_two:
        kind = "second_missed"
    elif pred != active:
        kind = "wrong_pair"
    else:
        kind = "joint_pass" if pass_map else "map_only_failure"
    return active, pred, db, pass_map, kind


def run(path=ROOT / "outcomes.csv"):
    data = {k: {} for k in EXPECTED}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p = row["policy"]
            require(p in data, "Unexpected placement policy")
            key = int(row["profile"]), int(row["case"])
            require(key not in data[p], "Duplicate case")
            require(0 <= key[0] < 96 and 0 <= key[1] < 24, "Unexpected case index")
            require((key[1] < 12) == (row["weak"] == ""), "Truth stratum mismatch")
            for col in ["score", "cutoff", "nmse_pair_db", "nmse_single_db"]:
                require(math.isfinite(float(row[col])), "Non-finite " + col)
            require(
                int(row["single_id"]) in range(12) and int(row["pair_id"]) in range(66),
                "Prediction outside grid",
            )
            require(
                int(row["main"]) in range(12)
                and (
                    not row["weak"]
                    or (int(row["weak"]) in range(12) and row["weak"] != row["main"])
                ),
                "Invalid source ID",
            )
            data[p][key] = describe(row)
    require(all(len(b) == 2 * N for b in data.values()), "Missing trial")
    for key in data["eight"]:
        require(
            len({b[key][0] for b in data.values()}) == 1,
            "Different truth across policies",
        )
    print("Each policy uses 1,152 weak pairs at -24 dB and 1,152 separate singles.")
    print(
        "policy      map pass  joint pass  joint failure   missed  wrong pair   false additions"
    )
    for p, b in data.items():
        counts = Counter(t[4] for t in b.values())
        maps = sum(t[3] and len(t[0]) == 2 for t in b.values())
        joint = counts["joint_pass"]
        fn = counts["second_missed"]
        wp = counts["wrong_pair"]
        fp = counts["false_addition"]
        require(
            (maps, joint, fn, wp, fp) == EXPECTED[p],
            "Stored reference mismatch for " + p,
        )
        require(joint + fn + wp + counts["map_only_failure"] == N, "Partition mismatch")
        print(
            f"{p:10}  {maps:8}  {joint:10}  {1 - joint / N:13.2%}   {fn:6}  {wp:10}  {fp:6} ({fp / N:.2%})"
        )
    wins, losses = 0, 0
    for key, x in data["adaptive"].items():
        a = x[4] == "joint_pass"
        f = data["fixed"][key][4] == "joint_pass"
        wins += a and not f
        losses += f and not a
    require((wins, losses) == (199, 67), "Paired comparison mismatch")
    print(
        f"Adaptive vs fixed: {wins} gained, {losses} lost, net +{100 * (wins - losses) / N:.2f} percentage points."
    )
    print("Examples (zero-based IDs)")
    for key in [(0, 15), (0, 22)]:
        act, pred, db, _, kind = data["adaptive"][key]
        print(f"profile {key[0]}, case {key[1]}: {act} -> {pred}, {db:.2f} dB, {kind}")
    print("Verified against archived totals. No model was run.")


def materials():
    def read(name):
        with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    grid = read("periodic_scan.csv")
    require(
        [int(r["temperature_C"]) for r in grid] == list(range(-40, 41)),
        "Temperature grid changed",
    )
    inside = []
    for r in grid:
        f = float(r["bare_mode_Hz"])
        a = float(r["gap_lower_Hz"]) <= f <= float(r["gap_upper_Hz"])
        b = float(r["fe_lower_Hz"]) <= f <= float(r["fe_upper_Hz"])
        require(a == b, "Methods disagree about edge coverage")
        if a:
            inside.append(int(r["temperature_C"]))
    require(inside == list(range(20, 29)), "Unexpected gap coverage")
    print("Periodic model: mode outside gap at 72/81 temperatures (88.89%).")
    searches = read("search_stops.csv")
    require(
        len(searches) == 28
        and all(r["converged_count"] in {"0", "1", "2"} for r in searches),
        "Unexpected row in search log",
    )
    n = 2 * len(searches)
    stopped = n - sum(int(r["converged_count"]) for r in searches)
    require(stopped == 22, "Different search totals")
    print(
        f"Differential evolution: stopping tolerance missed in {stopped}/{n} starts ({stopped / n:.2%})."
    )
    peaks = read("layout_peaks.csv")
    vals = {(r["cap_applies"], r["layout"]): float(r["peak_a"]) for r in peaks}
    require(len(vals) == 4, "Wrong number of 16% scenarios")
    gain = 100 * (1 - vals["year_round", "graded"] / vals["year_round", "single"])
    other = 100 * (1 - vals["nominal", "single"] / vals["nominal", "graded"])
    require(
        round(gain, 1) == 23.5 and round(other, 1) == 14.4, "Unexpected design margins"
    )
    print(
        f"16% across the range: graded peak {gain:.1f}% lower. At 20 C only: single peak {other:.1f}% lower."
    )
    print(
        "These are screen and optimization diagnostics, not a generator success rate."
    )


if __name__ == "__main__":
    run()
    materials()
