import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import binary_dilation, label

from magex_cs.diagnostics import _derivatives

__all__ = ["curl", "curl_error", "field_energy", "near_sheet_mask", "polarity_fluxes", "polarity_regions"]


def curl(b, grid):
    r"""
    :math:`\nabla\times\mathbf{B}` at the grid points. Poles are singular.
    """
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
    r"""
    :math:`|\nabla\times\mathbf{B}|\,r/|\mathbf{B}|`.
    """
    r = np.exp(grid.rg)[None, None, :]
    mag = np.linalg.norm(b, axis=-1) / r
    keep = np.broadcast_to(np.abs(grid.sg[None, :, None]) < 0.9, mag.shape).copy()
    keep[[0, -1]] = False
    keep[..., :1 + skip_layers] = False
    keep[..., -1] = False
    if r_min is not None:
        keep &= r >= r_min
    with np.errstate(divide='ignore', invalid='ignore'):
        return [np.abs(c) / mag for c in curl(b, grid)], keep


def field_energy(b, grid):
    r"""
    :math:`\int B^2 dV` over the region.
    """
    r = np.exp(grid.rg)
    dphi = grid.pg[1] - grid.pg[0]
    b2 = np.sum(b[:-1] ** 2, axis=-1).sum(axis=0) * dphi
    return trapezoid(trapezoid(b2, grid.sg, axis=0) * r**3, grid.rg)


def near_sheet_mask(b_signed, cells=2):
    """
    Boolean mask of the grid points within ``cells`` cells of a sign change of
    :math:`B_r` (the current sheet), where the signed field jumps.
    """
    sign = np.sign(b_signed[..., 2])
    near = np.zeros(sign.shape, dtype=bool)
    inner = (slice(1, -1),) * 3
    for axis in range(3):
        lo = [slice(1, -1)] * 3
        hi = [slice(1, -1)] * 3
        lo[axis], hi[axis] = slice(None, -2), slice(2, None)
        near[inner] |= sign[tuple(hi)] != sign[tuple(lo)]
    return binary_dilation(near, iterations=cells)


def polarity_regions(br):
    """
    Domains separated by current sheets; i.e., the connected regions of one
    sign of a map of :math:`B_r`.

    Parameters
    ----------
    br : numpy.ndarray
        Shape ``(ns, nphi)``, as the data of a full-Sun CEA map.

    Returns
    -------
    labels : numpy.ndarray
        Integer array of the shape of ``br``: 1, 2, ... for regions where
        :math:`B_r > 0` and -1, -2, ... where :math:`B_r < 0`.
    """
    labels = np.zeros(br.shape, dtype=int)
    for sign in (1, -1):
        lab, n = label(sign * br > 0)
        parent = list(range(n + 1))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b in zip(lab[:, 0], lab[:, -1]):
            if a and b:
                parent[find(a)] = find(b)
        roots = {}
        for i in range(1, n + 1):
            roots.setdefault(find(i), len(roots) + 1)
        for i in range(1, n + 1):
            labels[lab == i] = sign * roots[find(i)]
    return labels


def polarity_fluxes(br, radius=1.0):
    r"""
    Signed flux through each region of `polarity_regions`, in units of the
    field times :math:`R_\odot^2`: :math:`r^2 \sum B_r\,\Delta s\,\Delta\phi`.

    Parameters
    ----------
    br : numpy.ndarray
        Shape ``(ns, nphi)``.
    radius : float
        In solar radii.

    Returns
    -------
    dict
        Region label (see `polarity_regions`) to flux.
    """
    labels = polarity_regions(br)
    cell = 2.0 / br.shape[0] * 2 * np.pi / br.shape[1]
    return {int(k): float(radius**2 * cell * br[labels == k].sum()) for k in np.unique(labels)}
