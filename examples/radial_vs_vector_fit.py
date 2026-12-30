"""
Radial and vector fits on the cusp surface
==========================================
"""
import matplotlib.pyplot as plt
import numpy as np
from sunkit_magex import pfss
from sunkit_magex.pfss.sample_data import get_gong_map

from astropy.time import Time

import sunpy.map

from magex_cs import scs

R_CUSP, R_OUTER, NMAX = 2.5, 15.0, 60

nphi, ns = 180, 90
tilt = np.deg2rad(30)
phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
s = -1 + (np.arange(ns) + 0.5) * 2 / ns
S, P = np.meshgrid(s, phi, indexing='ij')
dipole = np.sqrt(1 - S**2) * np.cos(P) * np.sin(tilt) + S * np.cos(tilt)
quadrupole = 1.5 * S**2 - 0.5 + 0.8 * np.sqrt(1 - S**2) * S * np.cos(P - 1.0)
header = pfss.utils.carr_cea_wcs_header(Time('2020-1-1'), (nphi, ns))
photosphere = sunpy.map.Map(get_gong_map())


def build(cusp_fit):
    return scs.scs(scs.Input.from_schatten(
        photosphere, nr=60, r_cusp=R_CUSP, r_outer=R_OUTER,
        cusp_fit=cusp_fit, nmax_cusp=NMAX
    ))


outs = {'radial': build('radial'), 'vector': build('vector')}

below = outs['radial'].region1.bg.value[:, :, -1]
flip = np.where(below[..., 2] < 0, -1.0, 1.0)[..., None]
target = flip * below
above = {name: out.region2.bg_unsigned.value[:, :, 0] for name, out in outs.items()}

b0 = np.linalg.norm(target, axis=-1).max()
below, target = below / b0, target / b0
above = {name: field / b0 for name, field in above.items()}

assert np.allclose(outs['vector'].region1.bg.value[:, :, -1] / b0, below)

grid = outs['radial'].region2.grid
lon = np.degrees(grid.pg)
lat = np.degrees(np.arcsin(grid.sg))
sheet = below[..., 2]

b_r_scale = np.abs(target[..., 2]).max()
b_t_scale = np.hypot(target[..., 0], target[..., 1]).max()


def mismatch(name):
    """Fractions of the largest B_r and tangential field of the target."""
    d = above[name] - target
    return d[..., 2] / b_r_scale, np.hypot(d[..., 0], d[..., 1]) / b_t_scale

labels = [r'$B_\phi / B_0$', r'$B_\theta / B_0$', r'$B_r / B_0$']
fig, axs = plt.subplots(3, 3, figsize=(13, 8), sharex=True, sharey=True, constrained_layout=True)
fields = [below, flip * above['radial'], flip * above['vector']]
for k in range(3):
    vmax = np.abs(below[..., k]).max()
    for j, (field, title) in enumerate(zip(fields, ('target', 'radial fit', 'vector fit'))):
        im = axs[k, j].pcolormesh(lon, lat, field[..., k].T, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        axs[k, j].contour(lon, lat, sheet.T, levels=[0], colors='k', linewidths=1)
        if k == 0:
            axs[k, j].set_title(title)
    axs[k, 0].set_ylabel('latitude (deg)')
    axs[k, 0].set_ylim(-90, 90)
    fig.colorbar(im, ax=axs[k], label=labels[k])
for ax in axs[-1]:
    ax.set_xlabel('Longitude [$\\degree$]')
fig.suptitle(f'Field components on the cusp surface (r = {R_CUSP} $R_\\odot$, N = {NMAX})')

fig, axs = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True, constrained_layout=True)
for j, name in enumerate(('radial', 'vector')):
    err_r, err_t = mismatch(name)
    im_r = axs[0, j].pcolormesh(lon, lat, err_r.T, cmap='RdBu_r', vmin=-0.3, vmax=0.3)
    im_t = axs[1, j].pcolormesh(lon, lat, err_t.T, cmap='magma', vmin=0, vmax=0.6)
    axs[0, j].set_title(f"{name} fit")
    for ax in axs[:, j]:
        ax.contour(lon, lat, sheet.T, levels=[0], colors='k', linewidths=1)
    for ax in axs[:, 0]:
        ax.set_ylabel('Latitude [$\\degree$]')
        ax.set_ylim(-90, 90)
    axs[1, j].set_xlabel('Longitude [$\\degree$]')
fig.colorbar(im_r, ax=axs[0], label=r'$(B_r^{\rm fit} - B_r^{\rm target}) / \max B_r$')
fig.colorbar(im_t, ax=axs[1], label=r'$|\Delta B_t| / \max |B_t|$')
fig.suptitle(f'Mismatch on the cusp surface (r = {R_CUSP} $R_\\odot$, N = {NMAX})')


i = int(np.argmin(np.abs(lon - 45)))
fig, axs = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True, constrained_layout=True)
crossings = lat[:-1][np.diff(np.sign(sheet[i])) != 0]
for k, ax in enumerate(axs):
    ax.plot(lat, below[i, :, k], 'k', lw=2, label='Target (field below)')
    ax.plot(lat, (flip * above['radial'])[i, :, k], 'C0--', label='Radial fit')
    ax.plot(lat, (flip * above['vector'])[i, :, k], 'C3', label='Vector fit')
    for c in crossings:
        ax.axvline(c, color='0.6', ls=':', label='Current sheet')
    ax.axhline(0, color='0.8', lw=0.5)
    ax.set_ylabel(labels[k])
    ax.set_xlim(-90, 90)
axs[0].legend(loc='best', fontsize=8)
axs[-1].set_xlabel('Latitude [$\\degree$]')
fig.suptitle(f'Cut along {lon[i]:.0f}$\\degree$ longitude')


plt.show()
