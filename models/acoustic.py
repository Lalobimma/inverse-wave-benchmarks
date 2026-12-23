"""Direct acoustic baseline distilled from the temperature-profile study.

Keep the primary and secondary gains independent at each tone. Sensors use
internal coordinates (length, height, depth). Decisions never use map labels.
"""

import numpy as np
from scipy.stats import qmc
from itertools import product, combinations
from .basis import LOW, MXYZ, RX3, Volume, cn

PAIRS = np.array(list(combinations(range(12), 2)))
TEST = MXYZ.reshape(4, 6, 13, 3)[:, [1, 4]][:, :, [1, 6, 11]].reshape(-1, 3)
COLD = ([5.0, 8.0, -2.5, 18.0], [10.0, 10.0, 2.5, 30.0])
BANK = np.array(list(product(np.arange(-3, 4), np.arange(18, 32, 2))), float)
OPTIONS = np.array(
    [(x, z, 1.46) for z in [0.68, 2.32] for x in np.linspace(0.55, 5.45, 6)]
)
ALL = np.vstack([RX3, OPTIONS, TEST])
assert len(np.unique(ALL, axis=0)) == 44


def full(v):
    return LOW.dictionary(v, ALL)


refvol = Volume(37, 27, 25)
SNR = 0.1


def direct4(x):
    return full(source(x))


def norm(a):
    return np.linalg.norm(a.reshape(len(a), -1), axis=1)


def rel(y, t):
    return norm(y - t) / norm(t)


def db(y, t):
    return 20 * np.log10(np.maximum(1.0e-15, rel(y, t)))


def chunk(fn, x, sz=4):
    return np.concatenate([fn(x[j : j + sz]) for j in range(0, len(x), sz)])


def draw(n, seed, box):
    return qmc.scale(qmc.LatinHypercube(4, seed=seed).random(n), *box)


def source(x, v=LOW):
    m, g, b, q = x.T
    return v.solve(m + 2 * b / 3, g, curv=-2 * b / 3, q=q)


def simulate(x, seed):
    rng = np.random.default_rng(seed)
    D = refvol.dictionary(source(x[None], refvol), ALL)[0]
    n = 36
    first = np.hstack([rng.permutation(12) for _ in range(3)])
    other = (first + rng.integers(1, 12, n)) % 12
    levels = np.repeat([0, -24, -18], 12)
    gains = np.exp(2j * np.pi * rng.random((n, 3, 2, 1)))
    scale = np.sqrt((abs(D[:, :, :8]) ** 2).mean((0, 2)))
    amps = np.where(levels == 0, 0, 10.0 ** (levels / 20))
    clean = (
        D[:, first].transpose(1, 0, 2) * gains[:, :, 0] / scale[first, None, None]
        + D[:, other].transpose(1, 0, 2)
        * gains[:, :, 1]
        * amps[:, None, None]
        / scale[other, None, None]
    )
    Y = clean[:, :, :20] + SNR * cn(rng, (n, 3, 20))
    a = np.minimum(first, other)
    b = np.maximum(first, other)
    pairidx = np.array(
        [np.flatnonzero((PAIRS == [aa, bb]).all(-1))[0] for aa, bb in zip(a, b)]
    )
    return (
        Y,
        clean[:, :, 20:],
        np.where(levels == 0, first, pairidx),
        levels,
        rng.integers(12, size=n),
        first,
        other,
    )


def bank(fn, x):
    coords2 = np.c_[np.tile(x[:2], (len(BANK), 1)), BANK]
    return chunk(fn, coords2, 24)


def score(G, Y, ix):
    # return full optimum over the nuisance grid and over every support using only inspected channels
    D = G[..., ix]
    y = Y[..., ix]
    n = len(y)
    z = np.arange(n)
    H = D / np.linalg.norm(D, axis=-1, keepdims=True)
    c = np.einsum("kfjm,nfm->nkfj", H.conj(), y, optimize=True)
    E = (abs(c) ** 2).sum(2)
    j, i = PAIRS.T
    gram = H.conj() @ H.swapaxes(-1, -2)
    rho = gram[:, :, i, j]
    s2 = 1 - abs(rho) ** 2
    assert s2.min() > 1.0e-8
    E2 = E[:, :, j] + (
        abs(c[:, :, :, i] - c[:, :, :, j] * rho[None]) ** 2 / s2[None]
    ).sum(2)
    h1, e = map(np.asarray, np.unravel_index(E.reshape(n, -1).argmax(1), E.shape[1:]))
    h2, p = map(np.asarray, np.unravel_index(E2.reshape(n, -1).argmax(1), E2.shape[1:]))
    c1 = E[z, h1, e]
    c2 = E2[z, h2, p]
    delta = (c2 - c1) / SNR**2
    pow0 = np.sum(abs(y) ** 2, (1, 2))
    res1 = (pow0 - c1) / SNR**2
    res2 = (pow0 - c2) / SNR**2
    assert delta.min() > -1.0e-7 and res2.min() >= -1.0e-7

    def fit1(h, l):
        A = G[h[:, None, None], np.arange(3)[None, :, None], l[:, None, :], :].swapaxes(
            -1, -2
        )
        gain = np.linalg.pinv(A[:, :, ix]) @ y[..., None]
        err = ((abs((A[:, :, ix] @ gain)[..., 0] - y) ** 2).sum(-1)) / SNR**2
        return gain[..., 0], (A[:, :, 20:] @ gain)[..., 0], err

    amp1, map1, r1 = fit1(h1, e[:, None])
    amp2, map2, r2 = fit1(h2, PAIRS[p])
    assert np.allclose(r2.sum(1), res2, atol=2.0e-8) and np.allclose(
        r1.sum(1), res1, atol=2.0e-8
    )
    every = E2.max(1)
    # best pair containing the fitted primary, one score per possible secondary.
    votes = np.full((n, 12), -np.inf)
    for l in range(12):
        mask = e == l
        if not mask.any():
            continue
        idx = np.flatnonzero((j == l) | (i == l))
        others = PAIRS[idx].sum(1) - l
        votes[np.ix_(mask, others)] = (
            every[np.ix_(mask, idx)] - c1[mask, None]
        ) / SNR**2
    v = np.exp(0.5 * (votes - votes.max(1)[:, None]))
    weights = v / v.sum(1)[:, None]
    # Features for the optional count head are measurements or fitted quantities only.
    concentration = weights.max(1)
    gap = (np.sort(every, 1)[:, -1] - np.sort(every, 1)[:, -2]) / SNR**2
    sx1 = (np.sort(E.max(1), 1)[:, -1] - np.sort(E.max(1), 1)[:, -2]) / SNR**2
    fixed = (E2[z, h1].max(1) - c1) / SNR**2
    features = np.c_[
        delta,
        res1,
        res2,
        concentration,
        gap,
        sx1,
        fixed,
        np.abs(BANK[h1] - BANK[h2]),
        r1,
        r2,
    ]
    return dict(
        score=delta,
        a=e,
        b=p,
        null=h1,
        alt=h2,
        coef=amp1[..., 0],
        map1=map1,
        map2=map2,
        w=weights,
        features=features,
    )


def design(G, d, smoke=False):
    # Local tangent matrix, one column per real source strength component plus 2 common room parameters.
    n = len(d["a"])
    f = 3
    y = 20
    p = d["a"]
    q = d["null"]
    z = np.arange(n)

    def signs(q, a):
        return G[q[:, None], np.arange(f)[None], p[:, None], :y] * a[:, :, None]

    I = np.eye(3)
    main = signs(q, np.ones_like(d["coef"]))
    c = main[:, :, :, None] * I[None, :, None, :]
    drv = np.concatenate([c, 1j * c], axis=-1)

    def diff(step, size):
        lo = q - np.where((q // step) % 7 == 0, 0, step)
        hi = q + np.where((q // step) % 7 == 6, 0, step)
        return (signs(hi, d["coef"]) - signs(lo, d["coef"])) / (
            (hi - lo) * size / step
        )[:, None, None]

    W = np.concatenate([drv, diff(7, 1)[..., None], diff(1, 2)[..., None]], -1)

    def realify(M):
        return (
            np.stack([M.real, M.imag], 2).transpose(0, 3, 1, 2, 4).reshape(n, y, 6, -1)
        )

    Jacob = realify(W)
    H = G[q, :, :, :y]
    sc = np.sqrt(np.mean(abs(H[..., :8]) ** 2, axis=(1, 3)))
    B = (
        H.transpose(0, 1, 3, 2)[:, :, :, :, None]
        * I[None, :, None, None, :]
        / sc[:, None, None, :, None]
    )
    T = realify(np.concatenate([B, 1j * B], -1).reshape(n, 3, y, -1))
    V = T[:, :8].reshape(n, 48, -1)
    klist = {}
    info = {}
    for k, tag in ((6, "ordinary"), (8, "tangent")):
        A = Jacob[:, :8, :, :k].reshape(n, 48, k)
        C = Jacob[:, 8:, :, :k]
        Ac = np.linalg.pinv(A, rcond=1.0e-10)
        assert np.allclose(Ac @ A, np.eye(k)[None], atol=2e-6)
        P = Ac @ V
        U = T[:, 8:] - C @ P[:, None]
        Bc = C @ Ac[:, None]
        COV = np.eye(6) + Bc @ Bc.swapaxes(-1, -2)
        val = np.linalg.solve(COV, U)
        single = (U * val).sum(2).reshape(n, 12, 12, 6).sum(-1) / 6.0
        if smoke:
            for a, b in [(0, 3), (1, 5), (12, 0), (22, 9), (29, 11)]:
                test = np.r_[A[a], C[a, b]]
                values = np.r_[V[a], T[a, 8 + b]]
                residual = values - test @ np.linalg.lstsq(test, values, rcond=None)[0]
                prev = V[a] - A[a] @ P[a]
                check = ((residual**2).sum(0) - (prev**2).sum(0)).reshape(12, 6).mean(1)
                assert np.allclose(check, single[a, b], atol=2e-9)
        merit = np.sum(single * d["w"][:, None, :], -1)
        klist[tag] = merit.argmax(1)
        info[tag] = merit
        if tag == "tangent":
            a = single.copy()
            a[z, :, p] = np.inf
            klist["worst"] = a.min(-1).argmax(-1)
    return klist, info


def output(result, hid, index):
    keep = {k: result[k] for k in ["score", "a", "b", "null", "alt", "features"]}
    for j in (1, 2):
        keep[f"db{j}"] = db(result[f"map{j}"], hid[index])
    return keep


def trial(G, Y, hid, random, extra, dev=False, smoke=False):
    first = score(G, Y, np.arange(8))
    choices, info = design(G, first, smoke)
    N = len(Y)
    choices["random"] = random
    if dev:
        choices.update({"c" + str(i): np.full(N, i) for i in range(12)})
    else:
        choices["fixed"] = np.full(N, extra)
    base = output(first, hid, np.arange(N))
    base["site"] = np.full(N, -1)
    results = {"eight": base}
    for name, sites in choices.items():
        results[name] = {k: np.empty_like(v) for k, v in base.items()}
        results[name]["site"] = sites
    for site in range(12):
        mask = np.logical_or.reduce([v == site for v in choices.values()])
        if not mask.any():
            continue
        idx = np.flatnonzero(mask)
        d = score(G, Y[idx], np.r_[np.arange(8), 8 + site])
        fields = output(d, hid, idx)
        for name, sel in choices.items():
            ok = sel[idx] == site
            for k, v in fields.items():
                results[name][k][idx[ok]] = v[ok]
    return results
