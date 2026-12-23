"""A stationary dry-air thermal gradient and a sparse inverse acoustic problem.
The state is a complex acoustic pressure with exp(-i omega t) convention.
All lengths in m. Temperature inputs are the mean in Celsius and a difference in K.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss

L = 6.0
H = 3.0
T0 = 293.15
C = 343.2
F = np.array([170.0, 260.0, 340.0])
K = 2 * np.pi * F / C
Q = 24.0
WIDTH = 0.095
SOURCE_HEIGHT = 0.65
XS = np.linspace(0.6, 5.4, 6)
ZS = np.array([SOURCE_HEIGHT, H - SOURCE_HEIGHT])
SITES = np.array([(x, z) for z in ZS for x in XS])
MICS = np.c_[
    np.array([0.32, 1.00, 1.78, 2.50, 3.28, 4.14, 4.95, 5.64]), np.full(8, H / 2)
]
MOVED = MICS.copy()
MOVED[4, 1] += 0.25
GX = np.linspace(0.105, L - 0.105, 25)
GZ = np.linspace(0.090, H - 0.090, 14)
MP = np.array([(x, z) for z in GZ for x in GX])
SEEDS = [27, 41, 83]


def phi(x, n, w):
    j = np.arange(n)
    return np.cos(np.expand_dims(x, -1) * (np.pi / w) * j) * np.sqrt(
        (1 + (j > 0).astype(float)) / w
    )


def gaussian(x, n, w, width=WIDTH):
    return phi(x, n, w) * np.exp(-0.5 * (np.arange(n) * np.pi / w * width) ** 2)


def cn(r, shape):
    return (r.standard_normal(shape) + 1j * r.standard_normal(shape)) / np.sqrt(2)


class Model:
    def __init__(self, m=19, n=13, quality=Q):
        self.m = m
        self.n = n
        self.quality = quality
        self.kx = np.arange(m) * np.pi / L
        self.kz = np.arange(n) * np.pi / H
        self.wave = self.kx[:, None] ** 2 + self.kz[None, :] ** 2
        self.sx = gaussian(XS, m, L)
        self.sz = gaussian(ZS, n, H)
        self.zx = phi(GX, m, L)
        self.zz = phi(GZ, n, H)
        self.parity = (-1.0) ** np.arange(n)
        # Weak form of -div((T/T0) grad p) - k^2 (1+i/Q) p = q.
        r, w = leggauss(96)
        z = (1 + r) * H / 2
        w = w * H / 2
        u = phi(z, n, H)
        du = -np.sin(z[:, None] * self.kz) * self.kz * np.sqrt(2 / H)

        def mat(a):
            v = (a * w)[:, None]
            d = (
                self.kx[:, None, None] ** 2 * (u.T @ (v * u))[None, :, :]
                + (du.T @ (v * du))[None, :, :]
            )
            return np.where(np.abs(d) < 1e-12, 0, d)

        self.grad = mat(r / 2)
        self.curve = mat(0.5 * (3 * r**2 - 1))
        self.force = np.exp(-0.5 * (self.kx * WIDTH) ** 2)
        assert (
            np.max(abs(mat(np.ones_like(r)) - np.eye(n)[None] * self.wave[:, :, None]))
            < 1e-9
        )
        assert (
            np.max(
                abs(
                    self.grad * self.parity[None, :, None] * self.parity[None, None, :]
                    + self.grad
                )
            )
            < 1e-9
        )

    def diag(self, mean, q=None):
        if q is None:
            q = self.quality
        return (np.asarray(mean).reshape(-1, 1, 1, 1) + 273.15) / T0 * self.wave[
            None, None
        ] - (1 + 1j / np.asarray(q).reshape(-1, 1, 1, 1)) * K[None, :, None, None] ** 2

    def solve(self, mean, g, curv=0.0, q=None, src_z=None):
        mean, g, curv = np.broadcast_arrays(
            np.atleast_1d(mean), np.atleast_1d(g), np.atleast_1d(curv)
        )
        d = self.diag(mean, q)
        rhs = (
            self.sz[None, None, None].transpose(0, 1, 2, 4, 3)
            if src_z is None
            else gaussian(src_z, self.n, H).swapaxes(-1, -2)[:, None, None]
        )
        if not np.any(g) and not np.any(curv):
            result = rhs / d[..., None]
        else:
            V = (
                g[:, None, None, None] * self.grad
                + curv[:, None, None, None] * self.curve
            ) / T0
            op = d[..., None] * np.eye(self.n) + V[:, None]
            result = np.linalg.solve(
                op, np.broadcast_to(rhs, op.shape[:-1] + (rhs.shape[-1],))
            )
        # Batch, frequency, x-mode, z-mode, height hypothesis. Horizontal forcing applied later.
        return result

    def dictionary(self, coef, mics=MICS):
        # Outputs batch, frequency, site (6 low, 6 high), receiver.
        x = phi(mics[:, 0], self.m, L)
        z = phi(mics[:, 1], self.n, H)
        a = np.einsum("bfmnz,in->bfmzi", coef, z, optimize=True)
        b = np.einsum("bfmzi,im,jm->bfzji", a, x, self.sx, optimize=True)
        return b.reshape(len(coef), len(F), 12, len(mics))

    def select(self, coef, j, src_x=None):
        # For each member of the batch, form the field for one active source.
        pick = coef.transpose(0, 4, 1, 2, 3)[np.arange(len(coef)), np.array(j) // 6]
        x = self.sx[np.array(j) % 6] if src_x is None else gaussian(src_x, self.m, L)
        return pick * x[:, None, :, None]

    def values(self, c, mics=MICS):
        # One active source. Mic geometry can differ by scene.
        if mics.ndim == 2:
            x = phi(mics[:, 0], self.m, L)
            z = phi(mics[:, 1], self.n, H)
            return np.einsum("bfmn,im,in->bfi", c, x, z, optimize=True)
        x = phi(mics[:, :, 0], self.m, L)
        z = phi(mics[:, :, 1], self.n, H)
        return np.einsum("bfmn,bim,bin->bfi", c, x, z, optimize=True)

    def grid(self, c):
        return ((self.zz @ c.swapaxes(-1, -2)) @ self.zx.T).reshape(len(c), len(F), -1)


"""3D extension with unknown source on a prescribed vertical plane."""
DEPTH = 4.0
RX3 = np.c_[MOVED, np.full(8, 2.0)]  # Internal coordinate order x,z,y
RX3F = np.c_[MICS, np.full(8, 2.0)]
MXYZ = np.array(
    [
        (x, z, y)
        for y in (0.63, 1.55, 2.45, 3.37)
        for z in np.linspace(0.19, 2.81, 6)
        for x in np.linspace(0.17, 5.83, 13)
    ]
)


class Volume(Model):
    def __init__(self, mx=17, my=11, n=12, center=True):
        # Group all horizontal modes by pairs of indices.
        super().__init__(mx, n)
        ids = np.arange(0, my, 2 if center else 1)
        self.mx = mx
        self.my = my
        self.ids = ids
        self.m = mx * len(ids)
        self.horiz = (
            self.kx[:, None] ** 2 + (ids[None, :] * np.pi / DEPTH) ** 2
        ).ravel()
        self.wave = self.horiz[:, None] + self.kz[None, :] ** 2
        r, w = leggauss(96)
        z = (1 + r) * H / 2
        w = w * H / 2
        u = phi(z, n, H)
        du = -np.sin(z[:, None] * self.kz) * self.kz * np.sqrt(2 / H)

        def mat(a):
            v = (a * w)[:, None]
            d = (
                self.horiz[:, None, None] * (u.T @ (v * u))[None, :, :]
                + (du.T @ (v * du))[None, :, :]
            )
            return np.where(np.abs(d) < 1.0e-10, 0, d)

        self.grad = mat(r / 2)
        self.curve = mat(0.5 * (3 * r * r - 1))
        self.sx = self.xy(XS, np.full(6, 2.0), True)
        assert (
            np.max(
                abs(
                    self.grad * self.parity[None, :, None] * self.parity[None, None, :]
                    + self.grad
                )
            )
            < 1.0e-8
        )

    def xy(self, x, y, force=False):
        f = gaussian if force else phi
        xx = f(np.asarray(x), self.mx, L)
        yy = f(np.asarray(y), self.my, DEPTH)[..., self.ids]
        return (xx[..., None] * yy[..., None, :]).reshape(xx.shape[:-1] + (self.m,))

    def dictionary(self, coef, mics=RX3):
        xx = self.xy(mics[:, 0], mics[:, 2])
        zz = phi(mics[:, 1], self.n, H)
        a = np.einsum("bfmnz,in->bfmzi", coef, zz, optimize=True)
        b = np.einsum("bfmzi,im,jm->bfzji", a, xx, self.sx, optimize=True)
        return b.reshape(len(coef), 3, 12, len(mics))

    def values(self, c, mics=RX3):
        x = self.xy(mics[..., 0], mics[..., 2])
        z = phi(mics[..., 1], self.n, H)
        return (
            np.einsum("bfmn,im,in->bfi", c, x, z, optimize=True)
            if mics.ndim == 2
            else np.einsum("bfmn,bim,bin->bfi", c, x, z, optimize=True)
        )

    def select(self, coef, j, src_x=None, src_y=None):
        pick = coef.transpose(0, 4, 1, 2, 3)[np.arange(len(coef)), np.array(j) // 6]
        x = self.sx[np.array(j) % 6] if src_x is None else self.xy(src_x, src_y, True)
        return pick * x[:, None, :, None]

    def grid(self, c):
        x = self.xy(MXYZ[:, 0], MXYZ[:, 2])
        z = phi(MXYZ[:, 1], self.n, H)
        # Sum first in height, then over the sparse horizontal grid.
        dx = MXYZ[:13, 0]
        dy = MXYZ[::78, 2]
        x = self.xy(np.tile(dx, 4), np.repeat(dy, 13))
        z = phi(MXYZ[:78:13, 1], self.n, H)
        mat = x @ c @ z.T
        return mat.reshape(len(c), 3, 4, 13, 6).swapaxes(3, 4).reshape(len(c), 3, -1)


LOW = Volume()
