"""
Potential field that decays to infinity, as a variant of `sunkit_magex.pfss.pfss`.

Only the radial profile differs from `sunkit_magex.pfss.pfss`.
"""
import numpy as np
import sunkit_magex.pfss
from sunkit_magex.pfss.pfss import _A_diag, _als_alp, _eigh

__all__ = ["decaying_pfss"]


def decaying_pfss(input):
    """
    Like `sunkit_magex.pfss.pfss`, but the field decays to infinity.

    Returns
    -------
    ~sunkit_magex.pfss.Output
    """
    grid = input.grid
    nr, ns, nphi = grid.nr, grid.ns, grid.nphi
    ds, dp, dr = grid.ds, grid.dp, grid.dr
    grid.rg, grid.rc
    sg, sc = grid.sg, grid.sc

    k = np.arange(nr + 1)
    Fp = sg * 0
    Fp[1:-1] = np.sqrt(1 - sg[1:-1]**2) / (np.arcsin(sc[1:]) - np.arcsin(sc[:-1])) * dp
    Vg = Fp / ds / dp
    Fs = (np.arcsin(sg[1:]) - np.arcsin(sg[:-1])) / np.sqrt(1 - sc**2) / dp
    Uc = Fs / ds / dp

    brt = np.fft.rfft(input.br, axis=1).astype(np.complex128)

    A = np.zeros((ns, ns))
    for j in range(ns - 1):
        A[j, j + 1] = -Vg[j + 1]
        A[j + 1, j] = A[j, j + 1]
    mu = 4 * np.sin(np.pi * np.fft.fftfreq(nphi))**2
    psi = np.zeros((nr + 1, ns, nphi), dtype='complex')
    e1 = np.exp(dr)
    fact = np.sinh(dr) * (e1 - 1)

    for m in range(nphi // 2 + 1):
        A = _A_diag(A, ns, Vg, Uc, mu, m)
        lam, Q = _eigh(A)
        Q = Q.astype(np.complex128)
        Flm = 0.5 * (1 + e1 + lam * fact)
        ffm = e1 / (Flm + np.sqrt(Flm**2 - e1))
        with np.errstate(divide='ignore', invalid='ignore'):
            cd = (Q.T @ brt[:, m]) / lam
        if m == 0:
            cd[0] = 0  # l = 0, m = 0: dropped
        psir = cd[None, :] * ffm[None, :] ** k[:, None]
        psi[:, :, m] = psir @ Q.T
        if m > 0:
            psi[:, :, nphi - m] = np.conj(psi[:, :, m])

    psi = np.real(np.fft.ifft(psi, axis=2))
    alr = np.zeros((nphi + 1, ns + 1, nr))
    also = np.zeros((nphi + 1, ns, nr + 1))
    alp = np.zeros((nphi, ns + 1, nr + 1))
    also, alp = _als_alp(nr, nphi, Fs, psi, Fp, also, alp)
    return sunkit_magex.pfss.Output(alr, also, alp, grid, input.map)
