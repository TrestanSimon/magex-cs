import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import binary_dilation

__all__ = ["curl", "curl_error", "divergence_error", "field_energy", "near_sheet_mask", "shell_flux"]


def _derivatives(b, grid):
    r = np.exp(grid.rg)[None, None, :]
    s = grid.sg[None, :, None]
    return r, s, np.sqrt(np.clip(1 - s**2, 1e-12, None)), b[..., 0], b[..., 1], b[..., 2]


def divergence_error(b, grid, extra_mask=None, s_max=0.9, r_min=None):
    r, s, sin, bp, bt, br = _derivatives(b, grid)
    dphi = grid.pg[1] - grid.pg[0]
    div = (
        np.gradient(r**2 * br, grid.rg, axis=2) / r**3
        - np.gradient(sin * bt, grid.sg, axis=1) / r
        + np.gradient(bp, dphi, axis=0) / (r * sin)
    )
    err = np.abs(div) * r / np.linalg.norm(b, axis=-1)
    keep = np.broadcast_to(np.abs(s) < s_max, err.shape).copy()
    keep[[0, -1]] = False
    keep[..., [0, -1]] = False
    if r_min is not None:
        keep &= np.exp(grid.rg) >= r_min
    if extra_mask is not None:
        keep &= extra_mask
    return err, keep


def curl(b, grid):
    r, s, sin, bp, bt, br = _derivatives(b, grid)
    dphi = grid.pg[1] - grid.pg[0]
    d_theta = lambda f: -sin * np.gradient(f, grid.sg, axis=1)  # noqa: E731
    d_r = lambda f: np.gradient(f, grid.rg, axis=2) / r  # noqa: E731
    d_phi = lambda f: np.gradient(f, dphi, axis=0)  # noqa: E731
    c_r = (d_theta(sin * bp) - d_phi(bt)) / (r * sin)
    c_t = (d_phi(br) / sin - d_r(r * bp)) / r
    c_p = (d_r(r * bt) - d_theta(br)) / r
    return c_r, c_t, c_p


def curl_error(b, grid, skip_layers=0, r_min=None):
    r = np.exp(grid.rg)[None, None, :]
    mag = np.linalg.norm(b, axis=-1) / r
    keep = np.broadcast_to(np.abs(grid.sg[None, :, None]) < 0.9, mag.shape).copy()
    keep[[0, -1]] = False
    keep[..., :1 + skip_layers] = False
    keep[..., -1] = False
    if r_min is not None:
        keep &= r >= r_min
    return [np.abs(c) / mag for c in curl(b, grid)], keep


def shell_flux(b, grid):
    r = np.exp(grid.rg)
    br = b[:-1, :, :, 2]
    dphi = grid.pg[1] - grid.pg[0]
    return r**2 * trapezoid(br.sum(axis=0) * dphi, grid.sg, axis=0)


def field_energy(b, grid):
    r = np.exp(grid.rg)
    dphi = grid.pg[1] - grid.pg[0]
    b2 = np.sum(b[:-1] ** 2, axis=-1).sum(axis=0) * dphi
    return trapezoid(trapezoid(b2, grid.sg, axis=0) * r**3, grid.rg)


def near_sheet_mask(b_signed, cells=2):
    sign = np.sign(b_signed[..., 2])
    near = np.zeros(sign.shape, dtype=bool)
    inner = (slice(1, -1),) * 3
    for axis in range(3):
        lo = [slice(1, -1)] * 3
        hi = [slice(1, -1)] * 3
        lo[axis], hi[axis] = slice(None, -2), slice(2, None)
        near[inner] |= sign[tuple(hi)] != sign[tuple(lo)]
    return binary_dilation(near, iterations=cells)
