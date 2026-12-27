"""
The McGregor et al. (2008) correction
=====================================================
"""
import matplotlib.pyplot as plt
import numpy as np
from sunkit_magex import pfss

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

import sunpy.map

from magex_cs import scs
from magex_cs.tracing import SCSTracer

R_OUTER = 10.0
MODELS = {
    '$r_i = r_{ss} = 2.5~R_\\odot$': (2.5, 2.5),
    '$r_i = 2.3~R_\\odot$, $r_{ss} = 2.6~R_\\odot$': (2.3, 2.6),
}

nphi, ns = 180, 90
s = -1 + (np.arange(ns) + 0.5) * 2 / ns
dipole = np.tile(s[:, None], (1, nphi))
quadrupole = np.tile((1.5 * s**2 - 0.5)[:, None], (1, nphi))
header = pfss.utils.carr_cea_wcs_header(Time('2020-1-1'), (nphi, ns))
photosphere = sunpy.map.Map((dipole + 1.5 * quadrupole, header))

outs = {
    name: scs.scs(scs.Input.from_wsa_interface(
        photosphere, nr=80, r_interface=ri, r_source_surface=rb, r_outer=R_OUTER
    )) for name, (ri, rb) in MODELS.items()
}


lat = np.linspace(-89, 89, 60) * u.deg
lines = {}
for name, out in outs.items():
    seeds = SkyCoord(np.zeros(len(lat)) * u.deg, lat, 1.01 * u.R_sun, frame=out.coordinate_frame)
    phi0 = seeds[0].lon.to_value(u.rad)
    lines[name] = []
    for fl in SCSTracer().trace(seeds, out):
        xyz = fl.coords.cartesian.xyz.to_value(u.R_sun)
        rho = np.hypot(xyz[0], xyz[1]) * np.sign(xyz[0] * np.cos(phi0) + xyz[1] * np.sin(phi0))
        lines[name].append((rho, xyz[2], int(fl.polarity)))


def draw_surfaces(ax, ri, rb, color='0.4'):
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=color))
    ax.add_patch(plt.Circle((0, 0), ri, fill=False, color=color, ls='--'))
    if rb != ri:
        ax.add_patch(plt.Circle((0, 0), rb, fill=False, color=color, ls=':'))


# %%
# Figure 1
fig, axs = plt.subplots(1, 2, figsize=(9, 6.5), sharey=True, constrained_layout=True)
for ax, (name, (ri, rb)) in zip(axs, MODELS.items()):
    for rho, z, polarity in lines[name]:
        ax.plot(rho, z, lw=0.8, color={1: 'tab:red', -1: 'tab:blue', 0: 'k'}[polarity])
    draw_surfaces(ax, ri, rb)
    ax.set_xlim(0, 5)
    ax.set_ylim(-4, 4)
    ax.set_aspect('equal')
    ax.set_title(name)
    ax.set_xlabel('$x$ [$R_\\odot$]')
axs[0].set_ylabel('$z$ [$R_\\odot$]')


# %%
# Figure 2
fig, ax = plt.subplots(figsize=(8, 7.5), constrained_layout=True)
colors = ['tab:blue', 'tab:orange']
for color, (name, (ri, rb)) in zip(colors, MODELS.items()):
    for k, (rho, z, _) in enumerate(lines[name]):
        ax.plot(rho, z, lw=1.0, color=color, label=name if k == 0 else None)
    draw_surfaces(ax, ri, rb, color=color)
ax.set_xlim(0, 4)
ax.set_ylim(-3, 3.5)
ax.set_aspect('equal')
ax.set_xlabel('$x$ [$R_\\odot$]')
ax.set_ylabel('$z$ [$R_\\odot$]')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=2)
ax.set_title('Field lines with and without the correction')


# %%
# Figure 3
angle, jump = {}, {}
for name, out in outs.items():
    below = out.region1.bg.value[0, :, -1]
    above = out.region2.bg.value[0, :, 0]
    cosine = np.sum(below * above, axis=-1) / (
        np.linalg.norm(below, axis=-1) *
        np.linalg.norm(above, axis=-1)
    )
    angle[name] = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    dbt = np.linalg.norm(above[:, :2] - below[:, :2], axis=-1)
    jump[name] = dbt / np.linalg.norm(0.5 * (above + below), axis=-1)
    grid_lat = np.degrees(np.arcsin(out.region2.grid.sg))
    sheets = grid_lat[:-1][np.diff(np.sign(below[:, 2])) != 0]

fig, axs = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True, constrained_layout=True)
for name in outs:
    axs[0].plot(grid_lat, angle[name], label=name)
    axs[1].plot(grid_lat, jump[name], label=name)
for ax in axs:
    for c in sheets:
        ax.axvline(c, color='0.6', ls=':')
axs[0].set_ylabel('Bend of the field [$\\degree$]')
axs[1].set_ylabel(r'$|\Delta B_t| / |B|$')
axs[1].set_xlabel('Latitude [$\\degree$]')
axs[0].legend()

# %%
# Statistics
print(f"{'':44s}{'mean bend':>11s}{'bend > 45°':>12s}{'mean |dB_t|':>13s}{'open flux':>11s}")
for name, out in outs.items():
    print(
        f"{name.replace('$', ''):44s}{angle[name].mean():10.1f}°{100 * np.mean(angle[name] > 45):11.1f}%"
        f"{out.interface_current().data.mean():13.4f}{out.diagnostics()['open_flux']:11.3f}"
    )


# %%
# Figure 4
fig, ax = plt.subplots(figsize=(8, 7.5), constrained_layout=True)
colors = ['tab:blue', 'tab:orange']
for color, (name, (ri, rb)) in zip(colors, MODELS.items()):
    for k, (rho, z, _) in enumerate(lines[name]):
        ax.plot(rho, z, lw=1.0, color=color, label=name if k == 0 else None)
    draw_surfaces(ax, ri, rb, color=color)
ax.set_xlim(0, 4)
ax.set_ylim(-3, 3.5)
ax.set_aspect('equal')
ax.set_xlabel('Distance from the axis [$R_\\odot$]')
ax.set_ylabel('$z$ [$R_\\odot$]')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=2)
ax.set_title('Field lines before and after')

phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
S, P = np.meshgrid(s, phi, indexing='ij')
tilt = np.deg2rad(30)
dipole = np.sqrt(1 - S**2) * np.cos(P) * np.sin(tilt) + S * np.cos(tilt)
quadrupole = 1.5 * S**2 - 0.5 + 0.8 * np.sqrt(1 - S**2) * S * np.cos(P - 1.0)
general = sunpy.map.Map((dipole + 0.4 * quadrupole, header))
general_outs = {
    name: scs.scs(scs.Input.from_photosphere(general, 60, ri, R_OUTER, r_ss1=rb, cusp_fit='radial'))
    for name, (ri, rb) in MODELS.items()
}


# %%
# Figure 5
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True, sharey=True, constrained_layout=True)
for ax, (name, out) in zip(axs, general_outs.items()):
    below = out.region1.bg.value[:, :, -1]
    above = out.region2.bg.value[:, :, 0]
    cosine = np.sum(below * above, axis=-1) / (
        np.linalg.norm(below, axis=-1) *
        np.linalg.norm(above, axis=-1)
    )
    bend = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    grid = out.region2.grid
    lon, lat_map = np.degrees(grid.pg), np.degrees(np.arcsin(grid.sg))
    image = ax.pcolormesh(lon, lat_map, bend.T, cmap='magma', vmin=0, vmax=90)
    ax.contour(lon, lat_map, below[..., 2].T, levels=[0], colors='c', linewidths=0.8)
    ax.set_title(f'{name}: bend > 45$^\\circ$ on {100 * np.mean(bend > 45):.1f}% of the surface')
    ax.set_xlabel('Longitude [$\\degree$]')
    ax.set_ylim(-90, 90)
axs[0].set_ylabel('Latitude [$\\degree$]')
fig.colorbar(image, ax=axs, label='Bend of the field at the cusp surface [$\\degree$]', extend='max')


plt.show()
