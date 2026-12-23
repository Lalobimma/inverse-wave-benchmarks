"""Generate and score fresh, fixed-cost microphone tasks without revealing the target field."""

import argparse
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from models import acoustic as a
from models.basis import SITES

SOURCE_POSITIONS = np.column_stack((SITES, np.full(12, 2.0)))
from reproduce import CUTOFFS, FIXED_SITE
from verify import require


def write(path, **arrays):
    with Path(path).open("xb") as f:
        np.savez_compressed(f, **arrays)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def generate(folder, seed, profiles):
    """Write a visible input, a private key and a direct numerical reference."""
    require(1 <= profiles <= 192 and seed >= 0, "Invalid profile count or seed")
    require(
        seed not in range(612401, 612405), "Use a new seed, not the archived splits"
    )
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    visible = []
    temperatures = []
    truth = []
    hidden = []
    for i, x in enumerate(a.draw(profiles, seed, a.COLD)):
        obs, field, _, level, _, first, other = a.simulate(x, [seed, 784, i])
        # The fixed ninth position is common to all contestants in this benchmark.
        visible.append(obs[:24, :, np.r_[np.arange(8), 8 + FIXED_SITE]])
        temperatures.append(np.tile(x[:2], (24, 1)))
        truth.append(np.c_[first[:24], np.where(level[:24] == 0, -1, other[:24])])
        hidden.append(field[:24])
    order = np.random.default_rng([seed, 81]).permutation(profiles * 24)
    inputs = np.concatenate(visible)[order]
    temps = np.concatenate(temperatures)[order]
    write(
        folder / "inputs.npz",
        pressure=inputs,
        temperatures=temps,
        microphones=a.ALL[np.r_[np.arange(8), 8 + FIXED_SITE]],
        query_positions=a.TEST,
        source_positions=SOURCE_POSITIONS,
        frequencies_hz=np.array([170.0, 260.0, 340.0]),
    )
    write(
        folder / "private.npz",
        sites=np.concatenate(truth)[order],
        field=np.concatenate(hidden)[order],
        profile=order // 24,
        seed=np.array(seed),
    )
    predict(folder / "inputs.npz", folder / "reference.npz")
    return compare(folder / "private.npz", folder / "reference.npz")


def predict(inputs_path, output_path):
    inp = load(inputs_path)
    pressure, temps = inp["pressure"], inp["temperatures"]
    n = len(pressure)
    sites = np.full((n, 2), -1, dtype=int)
    field = np.zeros((n, 3, 24), dtype=complex)
    for condition in np.unique(temps, axis=0):
        ids = np.flatnonzero(np.all(temps == condition, axis=1))
        ix = np.r_[np.arange(8), 8 + FIXED_SITE]
        obs = np.zeros((len(ids), 3, 20), dtype=complex)
        obs[:, :, ix] = pressure[ids]
        d = a.score(a.bank(a.direct4, condition), obs, ix)
        pair = d["score"] > CUTOFFS["fixed"]
        sites[ids, 0] = d["a"]
        sites[ids[pair]] = a.PAIRS[d["b"][pair]]
        field[ids] = np.where(pair[:, None, None], d["map2"], d["map1"])
    write(output_path, sites=sites, field=field)


def scores(key, result):
    sites = result["sites"]
    field = result["field"]
    truth = key["sites"]
    target = key["field"]
    require(
        sites.shape == truth.shape and np.issubdtype(sites.dtype, np.signedinteger),
        "Supply an integer source pair for every row",
    )
    require(
        field.shape == target.shape
        and np.issubdtype(field.dtype, np.number)
        and np.all(np.isfinite(field)),
        "Wrong field shape or non-finite prediction",
    )
    require(np.all((sites >= -1) & (sites < 12)), "Invalid source ID")
    require(
        np.all((sites[:, 0] != -1) | (sites[:, 1] == -1)),
        "Use (site,-1) for one source",
    )
    require(
        np.all((sites[:, 1] == -1) | (sites[:, 1] != sites[:, 0])), "Duplicate source"
    )
    pair = truth[:, 1] >= 0
    reject = sites[:, 0] == -1
    exact = np.all(np.sort(truth, axis=1) == np.sort(sites, axis=1), axis=1)
    numerator = np.sum(np.abs(field.astype(np.complex128) - target) ** 2, axis=(1, 2))
    denominator = np.sum(np.abs(target) ** 2, axis=(1, 2))
    require(
        np.all(np.isfinite(numerator)) and np.all(denominator > 0),
        "Invalid field energy",
    )
    passed = (numerator <= 0.10 * denominator) & ~reject
    hit = passed & pair & exact
    fp = ~pair & (sites[:, 1] >= 0)
    counts = dict(
        weak_pairs=int(pair.sum()),
        singles=int((~pair).sum()),
        correct_pairs=int((pair & exact).sum()),
        field_passes=int((passed & pair).sum()),
        joint_passes=int(hit.sum()),
        false_additions=int(fp.sum()),
        deferred_singles=int((reject & ~pair).sum()),
        deferred_pairs=int((reject & pair).sum()),
    )
    return counts, hit, fp


def compare(key_path, candidate_path, reference_path=None):
    key = load(key_path)
    stats, hit, fp = scores(key, load(candidate_path))
    out = {"candidate": stats}
    if reference_path is not None:
        ref, h, f = scores(key, load(reference_path))
        out.update(
            reference=ref,
            gains=int((hit & ~h).sum()),
            losses=int((~hit & h).sum()),
            joint_delta_points=float((hit.sum() - h.sum()) * 100 / stats["weak_pairs"]),
            false_addition_delta_points=float(
                (fp.sum() - f.sum()) * 100 / stats["singles"]
            ),
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    new = sub.add_parser("generate")
    new.add_argument("folder")
    new.add_argument("--profiles", type=int, default=3)
    new.add_argument("--seed", type=int, required=True)
    run = sub.add_parser("predict")
    run.add_argument("inputs")
    run.add_argument("output")
    check = sub.add_parser("score")
    check.add_argument("key")
    check.add_argument("candidate")
    check.add_argument("--reference")
    args = parser.parse_args()
    if args.cmd == "generate":
        print(json.dumps(generate(args.folder, args.seed, args.profiles), indent=2))
    elif args.cmd == "predict":
        predict(args.inputs, args.output)
    else:
        print(json.dumps(compare(args.key, args.candidate, args.reference), indent=2))
