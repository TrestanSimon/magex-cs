import matplotlib.pyplot as plt
import numpy as np
from sunkit_magex import pfss

from magex_cs import scs
from magex_cs.utils import quadrupole_map

R_CUSP, R_OUTER, NMAX = 2.5, 15.0, 30

photosphere = quadrupole_map(30, 180, 90)


def schatten(cusp_fit):
    return scs.scs(scs.Input.from_schatten(
        photosphere, nr=60, r_cusp=R_CUSP, r_outer=R_OUTER,
        cusp_fit=cusp_fit, nmax_cusp=NMAX,
    ))

pfss_out = pfss.pfss(pfss.Input(photosphere, nr=50, rss=R_CUSP))

outs = {
    'PFSS with $r_{ss} \\to \\infty$,\nvector fit on $r_{cusp} = 2.5 R_\\odot$': schatten('vector'),
    'PFSS with $r_{ss} \\to \\infty$,\nradial fit on $r_{cusp} = 2.5 R_\\odot$': schatten('radial'),
    'PFSS with $r_{ss} = 2.5 R_{\\odot}$,\nradial fit on $r_{cusp} = 2.5 R_\\odot$': scs.scs(scs.Input.from_wsa(
        pfss_out, nr=60, r_outer=R_OUTER)),
    'PFSS with $r_{ss} = 2.6 R_{\\odot}$,\nradial fit on $r_{cusp} = 2.3 R_\\odot$': scs.scs(scs.Input.from_wsa_interface(
        photosphere, nr=60, r_interface=2.3, r_source_surface=2.6, r_outer=R_OUTER))
}
names = list(outs)


target, above, sheet = {}, {}, {}
for name, out in outs.items():
    below = out.region1.bg.value[:, :, -1]
    flip = np.where(below[..., 2] < 0, -1.0, 1.0)[..., None]
    target[name] = flip * below
    above[name] = out.region2.bg_unsigned.value[:, :, 0]
    sheet[name] = below[..., 2]

# The two Schatten fits have the same potential field below the cusp surface.
assert np.allclose(target[names[0]], target[names[1]])

grid = outs[names[0]].region2.grid
lon = np.degrees(grid.pg)
lat = np.degrees(np.arcsin(grid.sg))


def mismatch(name):
    d = above[name] - target[name]
    scale = np.abs(target[name][..., 2]).max()
    return d[..., 2] / scale, d[..., 1] / scale, d[..., 0] / scale, np.hypot(d[..., 0], d[..., 1]) / scale


rows = [r'r', '\\theta', '\\phi']
fig, axs = plt.subplots(4, 4, figsize=(16, 12), sharex=True, sharey=True, constrained_layout=True)
for j, name in enumerate(names):
    errs = mismatch(name)
    for k in range(3):
        im_c = axs[k, j].pcolormesh(lon, lat, errs[k].T, cmap='RdBu_r', vmin=-0.3, vmax=0.3)
    im_t = axs[3, j].pcolormesh(lon, lat, errs[3].T, cmap='magma', vmin=0, vmax=0.6)
    axs[0, j].set_title(name)
    for ax in axs[:, j]:
        ax.contour(lon, lat, sheet[name].T, levels=[0], colors='k', linewidths=1)
        ax.set_ylim(-90, 90)
    axs[3, j].set_xlabel('Longitude [$\\degree$]')
for k, ax in enumerate(axs[:3, 0]):
    ax.set_ylabel('Latitude [$\\degree$]')
axs[3, 0].set_ylabel('Latitude [$\\degree$]')
fig.colorbar(im_t, ax=axs[3], label=r'$|\Delta B_t| / \max |B_r|$')
for k, label in enumerate(rows):
    fig.colorbar(im_c, ax=axs[k], label=f'$\\Delta B_{label} / \\max |B_{label}|$')


i = int(np.argmin(np.abs(lon - 100)))
fig, axs = plt.subplots(4, 1, figsize=(8, 10), sharex=True, constrained_layout=True)
sch_r, sch_v = names[0], names[1]
labels = [r'$B_\phi$', r'$B_\theta$', r'$B_r$']
crossings = lat[:-1][np.diff(np.sign(sheet[sch_r][i])) != 0]
for k, ax in enumerate(axs[:3]):
    ax.plot(lat, target[sch_r][i, :, k], 'k', lw=2, label='Target (reversed field below)')
    ax.plot(lat, above[sch_r][i, :, k], 'C0--', label='Radial fit')
    ax.plot(lat, above[sch_v][i, :, k], 'C3', label='Vector fit')
    ax.set_ylabel(labels[k])
axs[0].legend(loc='best', fontsize=8)
for j, name in enumerate(names):
    label = name.replace('\n', ' ')
    axs[3].plot(lat, mismatch(name)[1][i], f'C{[0, 3, 2, 1][j]}', label=label)
axs[3].set_ylabel(r'$|\Delta B_t| / \max |B_r|$')
axs[3].legend(loc='best', fontsize=8)
axs[3].set_xlabel('Latitude [$\\degree$]')
for ax in axs:
    for c in crossings:
        ax.axvline(c, color='0.6', ls=':')
    ax.axhline(0, color='0.8', lw=0.5)
fig.suptitle(f'Cut along longitude {lon[i]:.0f}$\\degree$; dotted lines mark the current sheet')


plt.show()
