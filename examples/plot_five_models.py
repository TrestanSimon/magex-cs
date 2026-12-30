"""
Solar minimum and maximum fields in the five models
===================================================
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import RegularGridInterpolator, interp1d
from scipy.optimize import root
from sunkit_magex import pfss

import astropy.units as u
from astropy.coordinates import SkyCoord, UnitSphericalRepresentation
from astropy.time import Time

import sunpy.map

from magex_cs import scs
from magex_cs.tracing import RegionPerformanceTracer, SCSTracer, grid_frame_xyz

R_CUSP = 2.5
R_OUTER = 15.0
R_PLOT = 5.0
R_INTERFACE, R_SS_MCGREGOR = 2.3, 2.6
A, R_CUSP_CSSS, R_SS_CSSS = 0.2, 2.25, 5.0

OBSERVER = 180  # observer longitude in degrees
WEST, EAST = (OBSERVER + 90) % 360, (OBSERVER - 90) % 360  # limb longitudes
N_OPEN = 45  # number of open field lines in each panel

TITLES = {
    'PFSS': 'PFSS \n(Schatten et al. 1969, Altschuler & Newkirk 1969)',
    'WSA': 'WSA reconstruction \n(Wang & Sheeley 1988)',
    'WSAM': 'WSA reconstruction with interface surface \n(McGregor et al. 2008)',
    'PFCS': 'PFCS \n(Schatten 1971)',
    'CSSS': 'CSSS \n(Zhao & Hoeksema 1995)',
}

###############################################################################
# Synthetic magnetograms
# ----------------------
# **Solar minimum** is a dipole along the rotation axis. **Solar maximum** is a tilted dipole with unipolar patches
# used to simulate mid-latitude coronal holes. These patches are placed so that a pseudostreamer forms on the limb with
# field lines that stay roughly within the plane of the sky. Additionally, random noise is added to both maps.
nphi, ns = 180, 90
phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
s = -1 + (np.arange(ns) + 0.5) * 2 / ns
S, P = np.meshgrid(s, phi, indexing='ij')
header = pfss.utils.carr_cea_wcs_header(Time('2020-1-1'), (nphi, ns), map_center_longitude=180 * u.deg)


def cos_angle(lat, lon):
    """
    Cosine of the angle from the point at (lat, lon) in degrees.
    """
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    return np.sqrt(1 - S**2) * np.cos(lat) * np.cos(P - lon) + S * np.sin(lat)


def dipole(lat, lon):
    return cos_angle(lat, lon)


def patch(lat, lon, width):
    return np.exp((cos_angle(lat, lon) - 1) / np.deg2rad(width)**2)


def noise(seed, strength, scale=8, number=500):
    """
    Smooth random noise with the standard deviation ``strength`` everywhere on the Sun.
    """
    random = np.random.default_rng(seed)
    x, y, z = np.sqrt(1 - S**2) * np.cos(P), np.sqrt(1 - S**2) * np.sin(P), S
    waves = random.normal(0, 1 / np.deg2rad(scale), (number, 3))
    return strength * np.sqrt(2 / number) * sum(
        np.cos(kx * x + ky * y + kz * z + phase)
        for (kx, ky, kz), phase in zip(waves, random.uniform(0, 2 * np.pi, number))
    )


solar_minimum = dipole(90, 0) + noise(71, 0.25)
northern_hole = 4.5 * patch(60, 35, 12) + 3.5 * patch(60, 85, 12) + 3 * patch(40, 165, 16)
southern_hole = 2 * sum(patch(-25, lon, 20) for lon in (240, 270, 300))
solar_maximum = dipole(-65, WEST - 5) - northern_hole - southern_hole + noise(1880, 0.3)
maps = {
    'solar minimum': solar_minimum - solar_minimum.mean(),
    'solar maximum': solar_maximum - solar_maximum.mean(),
}

###############################################################################
# The five models
# ---------------
def build_models(br):
    photosphere = sunpy.map.Map((br, header))
    pfss_out = pfss.pfss(pfss.Input(photosphere, nr=50, rss=R_CUSP))
    grid = dict(nr=80, r_cusp=R_CUSP)
    return {
        'PFSS': pfss_out,
        'WSA': scs.scs(scs.Input.from_pfss(pfss_out, nr=80, r_outer=R_OUTER)),
        'WSAM': scs.scs(scs.Input.from_photosphere(
            photosphere, nr=80, r_cusp=R_INTERFACE, r_outer=R_OUTER, r_ss1=R_SS_MCGREGOR,
            cusp_fit='radial')),
        'PFCS': scs.scs(scs.Input.from_schatten(photosphere, **grid, r_outer=R_OUTER)),
        'CSSS': scs.scs(scs.Input.from_csss(photosphere, nr=80, r_cusp=R_CUSP_CSSS, r_ss2=R_SS_CSSS, a=A)),
    }


models = {period: build_models(br) for period, br in maps.items()}


def tracer_for(out):
    return (SCSTracer if isinstance(out, scs.Output) else RegionPerformanceTracer)(max_steps=2000)


def lower_region(out):
    """
    The field below the cusp surface, or below the source surface for PFSS.
    """
    return getattr(out, 'region1', out)


def trace(out, angle, radius):
    """
    Trace lines from points in the plane of the sky at radius ``radius`` and angle ``angle``
    in degrees from the west limb.
    """
    x, z = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    seeds = SkyCoord(np.where(x > 0, WEST, EAST) * u.deg, np.rad2deg(np.arcsin(z)) * u.deg, radius * u.R_sun, frame=out.coordinate_frame)
    return out.trace(tracer_for(out), seeds)


def on_the_sky(coords):
    """
    A line or a point as the observer sees it: distance to the west and to the north, in R_sun.
    """
    x, y, z = coords.cartesian.xyz.to_value(u.R_sun)
    lon = np.deg2rad(OBSERVER)
    west, north, towards_observer = y * np.cos(lon) - x * np.sin(lon), z, x * np.cos(lon) + y * np.sin(lon)
    hidden = (np.hypot(west, north) < 1) & (towards_observer < 0)
    return np.where(hidden, np.nan, west), np.where(hidden, np.nan, north)


###############################################################################
# Classifying field lines
# -----------------------
def closed_regions(polarity):
    first = np.flatnonzero(polarity)[0]
    order = np.roll(np.arange(len(polarity)), -first)
    around = np.append(polarity[order], polarity[first])
    is_open = np.flatnonzero(around)
    return [(
        'streamer' if around[before] != around[after] else
        'pseudostreamer', order[before + 1:after]
    ) for before, after in zip(is_open[:-1], is_open[1:]) if after > before + 1]


def halve(out, radius, first, second, stays, times):
    """
    Halve the intervals between the angles ``first`` and ``second`` this many times and
    return the angles and lines at the end next to ``first``.
    """
    lines = trace(out, first, radius)
    for _ in range(times):
        middle = (first + second) / 2
        new = trace(out, middle, radius)
        same = stays(middle, new)
        lines = [line if closer else before for line, closer, before in zip(new, same, lines)]
        first, second = np.where(same, middle, first), np.where(same, second, middle)
    return first, lines


def height(line):
    return np.linalg.norm(line.coords.cartesian.xyz.to_value(u.R_sun), axis=0).max()


def br_around(region, layer):
    west, east = region.bg.value[[WEST * nphi // 360, EAST * nphi // 360], :, layer, 2]
    latitude = np.rad2deg(np.arcsin(np.linspace(-1, 1, ns + 1)))
    return np.append(latitude, 180 - latitude[-2::-1]), np.append(west, east[-2::-1])


def other_foot(line, angle, first):
    """
    The angle around the limb (at least ``first``) of the end of a line that is not the one at ``angle``.
    """
    x, y, z = line.coords.cartesian.xyz.to_value(u.R_sun)[:, [0, -1]]
    west = y * np.cos(np.deg2rad(OBSERVER)) - x * np.sin(np.deg2rad(OBSERVER))
    feet = np.rad2deg(np.arctan2(z, west))
    distance = np.abs((feet - angle + 180) % 360 - 180)
    return first + (feet[np.argmax(distance)] - first) % 360


def foot(line):
    """
    The end of a line that is closer to the Sun, in R_sun.
    """
    ends = line.coords.cartesian.xyz.to_value(u.R_sun)[:, [0, -1]]
    return ends[:, np.argmin(np.linalg.norm(ends, axis=0))]


def null_point(out, loop):
    def point(xyz):
        return SkyCoord(*np.reshape(xyz, (3, -1)) * u.R_sun, frame=out.coordinate_frame, representation_type='cartesian')

    def field(xyz):
        return out.get_bvec(point(xyz), out_type='cartesian').value

    along = loop.coords.cartesian.xyz.to_value(u.R_sun)
    along = along[:, np.linalg.norm(along, axis=0) > 1.05]
    weakest = along[:, np.argmin(np.linalg.norm(field(along), axis=1))]
    return point(root(lambda xyz: field(xyz)[0], weakest).x)


def limb_loops(out):
    """
    The closed lines from the limb with the region type that they are in (streamer or pseudostreamer) and the highest
    loops in the region.

    The number of loops per degree is proportional to ``|B_r|`` at their feet.
    """
    out = lower_region(out)
    angles = np.arange(0.5, 360)
    lines = trace(out, angles, 1.01)
    regions = closed_regions(np.array([int(line.polarity) for line in lines]))
    edges = np.array([angles[index[[0, -1]]] for _, index in regions])
    edges, highest = halve(
        out, 1.01, edges.ravel(), (edges + [-1, 1]).ravel(),
        lambda _, new: np.array([line.polarity == 0 for line in new]), times=5
    )
    edges = edges.reshape(-1, 2)
    edges[:, 1] += 360 * (edges[:, 1] < edges[:, 0])

    fine = np.arange(-90, 630, 0.05)
    br = np.interp(fine, *br_around(out, 0), period=360)
    integral = cumulative_trapezoid(np.abs(br), fine, initial=0)
    closed = np.diff(np.interp(edges, fine, integral)).sum()
    step = (np.interp(270, fine, integral) - closed) / N_OPEN

    loops = []
    for (kind, _), edge, pair in zip(regions, edges, zip(highest[::2], highest[1::2])):
        inversion = fine[1:][(np.diff(np.sign(br)) != 0) & (fine[1:] > edge[0]) & (fine[1:] < edge[1])]
        ends = np.concatenate(([edge[0]], inversion, [edge[1]]))
        flux = np.interp(ends, fine, integral)
        done = []
        for k in sorted(range(len(ends) - 1), key=lambda k: (0 < k < len(ends) - 2, flux[k] - flux[k + 1])):
            feet = np.linspace(ends[k], ends[k + 1], int(ends[k + 1] - ends[k]) + 4)[1:-1]
            others = [other_foot(line, angle, edge[0]) for angle, line in zip(feet, trace(out, feet, 1.01))]
            near = np.abs(np.diff(np.interp(feet, fine, integral)))
            far = np.abs(np.diff(np.interp(others, fine, integral)))
            between = np.append(0, np.cumsum(np.where(far < 5 * near, (near + far) / 2, near)))
            number = max(1, round(between[-1] / step))
            start = np.interp(between[-1] * (np.arange(number) + 0.5) / number, between, feet)
            for angle, line in zip(start, trace(out, start, 1.01)):
                if not any(low < other_foot(line, angle, edge[0]) < high for low, high in done):
                    loops.append((kind, line.coords))
            done.append((ends[k], ends[k + 1]))
        pair = sorted(pair, key=height)
        loops += [('highest', line.coords) for line in (pair[1:] if kind == 'streamer' else pair)]
        if kind == 'pseudostreamer':
            loops.append(('null', null_point(out, pair[1])))
        print(f'    {kind:15s} from {edge[0]:5.1f} to {edge[1] % 360:5.1f} degrees, highest loops at',
              ' and '.join(f'{height(line):.2f}' for line in pair), 'R_sun')
    return loops


###############################################################################
# Plotting the two magnetograms and the current sheets
# ----------------------------------------------------
limits = {'solar minimum': 1.2, 'solar maximum': 4}
lat = np.rad2deg(np.arcsin(s))
fig, axs = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
for ax, (period, br) in zip(axs, maps.items()):
    image = ax.pcolormesh(np.rad2deg(phi), lat, br, cmap='RdBu_r', vmin=-limits[period], vmax=limits[period], shading='auto')
    fig.colorbar(image, ax=ax, label='photospheric $B_r$', extend='both')

    for data, style in (
            (models[period]['PFSS'].source_surface_br.data, '-'),
            (models[period]['CSSS'].region1.br_map(R_CUSP_CSSS * u.R_sun).data, ':')):
        ax.contour(np.rad2deg(phi), lat, data, levels=[0], colors='k', linewidths=1.5, linestyles=style)

    for lon in (EAST, WEST):
        ax.axvline(lon, color='0.4', lw=1, ls='--')

    ax.set_title(period)
    ax.set_xlabel('Longitude [$\\degree$]')
axs[0].set_ylabel('Latitude [$\\degree$]')

fig.legend(handles=[
    Line2D([], [], color='k', label=f'inversion line at {R_CUSP} $R_\\odot$, PFSS'),
    Line2D([], [], color='k', ls=':', label=f'at {R_CUSP_CSSS} $R_\\odot$, CSSS'),
    Line2D([], [], color='0.4', ls='--', label='limb')
], loc='lower center', ncol=3, frameon=False)

plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.show()


###############################################################################
# Field lines
# -----------
def signed_br_at_footpoints(out):
    lon_grid, sin_lat = np.linspace(0, 360, nphi + 1), np.linspace(-1, 1, ns + 1)
    fine = np.linspace(-1, 1, 20 * ns + 1)
    for column, side in ((WEST * nphi // 360, 1), (EAST * nphi // 360, -1)):
        r, feet = np.exp(out.region2.grid.rg), out.region2.footpoints[column]
        x, y, z = interp1d(sin_lat, feet.represent_as(UnitSphericalRepresentation).to_cartesian().xyz.value, axis=1)(fine)
        br_cusp = RegularGridInterpolator((lon_grid, sin_lat), out.region1.bg.value[:, :, -1, 2])
        br_foot = br_cusp((np.rad2deg(np.arctan2(y, x)) % 360, z / np.sqrt(x**2 + y**2 + z**2)))
        if r[-1] < 1.5 * R_PLOT:
            r, br_foot = np.append(r, 2 * R_PLOT), np.append(br_foot, br_foot[:, -1:], axis=1)
        yield side * np.outer(np.sqrt(1 - fine**2), r), np.outer(fine, r), br_foot


def outer_region(out):
    return out.region2 if isinstance(out, scs.Output) else out


def open_line_angles(out, radius):
    region = outer_region(out)
    layer = np.argmin(np.abs(np.exp(region.grid.rg) - radius))
    angle, br = br_around(region, layer)
    flux = cumulative_trapezoid(np.abs(br), angle, initial=0)
    angle, flux = np.append(angle, angle[1:] + 360), np.append(flux, flux[1:] + flux[-1])

    def outward(start, lines):
        return np.array([
            line.polarity > 0 if line.polarity else value > 0
            for line, value in zip(lines, np.interp(start, angle[:len(br)], br, period=360))
        ])

    first = np.arange(-89.5, 270, 3)
    around = trace(out, first, radius)
    sign = outward(first, around)
    change = np.flatnonzero(sign != np.roll(sign, -1))
    sheets, _ = halve(
        out, radius, first[change], first[change] + 3,
        lambda start, lines: outward(start, lines) == sign[change], times=11
    )

    feet = np.array([foot(line) for line in around])
    after = np.roll(feet, -1, axis=0)
    is_open = np.array([line.polarity != 0 for line in around])
    jump = np.flatnonzero((np.linalg.norm(after - feet, axis=1) > np.deg2rad(10)) & (sign == np.roll(sign, -1)) & is_open & np.roll(is_open, -1))

    def same_side(_, lines):
        new = np.array([foot(line) for line in lines]).reshape(-1, 3)
        return np.linalg.norm(new - feet[jump], axis=1) < np.linalg.norm(new - after[jump], axis=1)

    separatrices = halve(out, radius, first[jump], first[jump] + 3, same_side, times=16)[0] if len(jump) else []

    borders = np.sort(np.append(sheets, separatrices))
    ends = np.interp(np.append(borders, borders[0] + 360), angle, flux)
    starts = []
    for low, high in zip(ends[:-1], ends[1:]):
        number = max(1, round(N_OPEN * (high - low) / (ends[-1] - ends[0])))
        starts.append(np.interp(low + (high - low) * (np.arange(number) + 0.5) / number, flux, angle))
    return np.concatenate(starts), separatrices


def open_lines(out):
    radius = min(1.5 * R_PLOT, 0.999 * np.exp(outer_region(out).grid.rg[-1]))
    angles, separatrices = open_line_angles(out, radius)
    open_field = [
        (int(line.polarity), on_the_sky(line.coords))
        for line in trace(out, angles, radius) if line.polarity != 0
    ]
    between = [
        on_the_sky(line.coords)
        for line in trace(out, separatrices, radius)
    ] if len(separatrices) else []

    return open_field, between, radius


lines = {}
for period in maps:
    for name, out in models[period].items():
        print(f'{name}, {period}')
        loops = [(kind, on_the_sky(coords)) for kind, coords in limb_loops(out)]
        open_field, between, radius = open_lines(out)
        lines[period, name] = loops + [('highest', line) for line in between], open_field, radius

LABELS = {
    1:                  'open field, outward',
    -1:                 'open field, inward',
    'streamer':         'closed field, streamer',
    'pseudostreamer':   'closed field, pseudostreamer',
    'highest':          'separatrices',
    'null':             'null point',
    'sheet':            'current sheet',
}
STYLES = {
    1:                  dict(c='tab:red', lw=1.5, ls='-'),
    -1:                 dict(c='tab:blue', lw=1.5, ls='-'),
    'streamer':         dict(c='0.2', lw=1.5, ls='-'),
    'pseudostreamer':   dict(c='tab:green', lw=1.5, ls='-'),
    'highest':          dict(c='#5e0f8b', lw=1.5, ls='-'),
    'null':             dict(c='#5e0f8b', markerfacecolor='w', lw=0, ls='none', marker='o', markersize=5, markeredgewidth=1.4),
    'sheet':            dict(c='orange', lw=3),
    # Below have no corresponding entry in ``LABELS``
    'sheet contour':    dict(colors='orange', linewidths=3),
    'radial':           dict(ls='--'),  # radial open field
    ('surface', 1):     dict(color='#eda3a3'),  # color only
    ('surface', -1):    dict(color='#a0c5e3'),  # color only
    ('surface', 0):     dict(color='0.88'),  # color only
    'limb':             dict(color='0.4', lw=0.7),
    'cusp surface':     dict(color='0.5', lw=0.7, ls=':'),
    'pil':              dict(c='k', lw=1),
    'pil contour':      dict(colors='k', linewidths=1),
    # Text and frames
    'foreground':       dict(c='k'),
    'background':       dict(c='w'),
    'bracket':          dict(c='0.3', lw=1.5),
}
DARK_STYLE_OVERRIDES = {
    1:                  dict(c='#ff6b64'),
    -1:                 dict(c='#58a6e8'),
    'streamer':         dict(c='0.7'),
    'pseudostreamer':   dict(c='#86d086'),
    'highest':          dict(c='#b04dff'),
    'sheet':            dict(),
    # Below have no corresponding entry in ``LABELS``
    'sheet contour':    dict(),
    'radial':           dict(),  # radial open field
    ('surface', 1):     dict(color='#a34444'),  # color only
    ('surface', -1):    dict(color='#336fa3'),  # color only
    ('surface', 0):     dict(color='0.45'),  # color only
    'limb':             dict(color='0.6'),
    'cusp surface':     dict(color='0.75'),
    'pil':              dict(c='w', lw=1),
    'pil contour':      dict(colors='w', linewidths=1),
    'null':             dict(c='#b04dff', markerfacecolor='#0d1117'),
    # Text and frames
    'foreground':       dict(c='#e6edf3'),
    'background':       dict(c='#0d1117'),
    'bracket':          dict(c='0.7'),
}
DARK_STYLE = {key: STYLES[key] | override for key, override in DARK_STYLE_OVERRIDES.items()}


def draw_line(ax, x, z, radius, style_kind, style_radial):
    ax.plot(x, z, **style_kind)
    top = np.nanargmax(np.hypot(x, z))
    if radius < 1.5 * R_PLOT and top in (0, len(x) - 1):
        ax.plot([x[top], 4 * x[top]], [z[top], 4 * z[top]], **(style_kind | style_radial))


def draw_lines(ax, out, loops, open_field, radius, styles=STYLES):
    if isinstance(out, scs.Output):
        for x, z, br_foot in signed_br_at_footpoints(out):
            ax.contour(x, z, br_foot, levels=[0], **styles['sheet contour'])
    else:
        angle, br = br_around(out, -1)
        k = np.flatnonzero(br[:-1] * br[1:] < 0)
        zero = np.deg2rad(angle[k] + (angle[k + 1] - angle[k]) * br[k] / (br[k] - br[k + 1]))
        ends = np.outer([radius, 4 * radius], np.cos(zero)), np.outer([radius, 4 * radius], np.sin(zero))
        ax.plot(*ends, **(styles['highest'] | styles['radial']))

    for kind, line in loops:
        if kind == 'null':
            ax.plot(*line, zorder=3, **styles['null'])
        else:
            draw_line(ax, *line, radius, styles[kind], styles['radial'])

    for polarity, line in open_field:
        draw_line(ax, *line, radius, styles[polarity], styles['radial'])

    ax.add_patch(plt.Circle(
        (0, 0), 1,
        fill=False, **styles['limb']
    ))
    ax.add_patch(plt.Circle(
        (0, 0), getattr(out, 'r_cusp', R_CUSP),
        fill=False, **styles['cusp surface'], zorder=0.5
    ))

    ax.set_xlim(-R_PLOT, R_PLOT)
    ax.set_ylim(-R_PLOT, R_PLOT)
    ax.set_aspect('equal')


def draw_figure(draw_disk, more_handles=(), styles=STYLES):
    fig, axs = plt.subplots(2, 5, figsize=(20, 9.2), sharex=True, sharey=True)

    for row, period in zip(axs, maps):
        for ax, (name, out) in zip(row, models[period].items()):
            draw_disk(ax, period, name)
            draw_lines(ax, out, *lines[period, name])
        row[0].set_ylabel(f'{period}\nnorth [$R_\\odot$]')

    for ax, name in zip(axs[0], TITLES):
        ax.set_title(TITLES[name])

    for ax in axs[1]:
        ax.set_xlabel('west [$R_\\odot$]')

    handles = [Line2D(
        [], [], **styles[key], label=label
    ) for key, label in LABELS.items()]

    fig.legend(handles=handles, loc='lower center', ncol=7, frameon=False)

    if more_handles:
        fig.legend(handles=more_handles, loc='lower center', bbox_to_anchor=(0.5, 0.025), ncol=4, frameon=False)

    plt.tight_layout(rect=(0, 0.06 if more_handles else 0.035, 1, 1))
    plt.show()


west, north = np.meshgrid(np.linspace(-1, 1, 400), np.linspace(-1, 1, 400))
on_disk = west**2 + north**2 < 1
lon_seen = np.arctan2(west, np.sqrt(np.where(on_disk, 1 - west**2 - north**2, 0))) + np.deg2rad(OBSERVER)
DISK = dict(extent=(-1, 1, -1, 1), origin='lower')


def draw_map(ax, period, name):
    """Draw the magnetogram in orthographic projection."""
    column = (lon_seen / (2 * np.pi) * nphi).astype(int) % nphi
    row = np.clip(((north + 1) / 2 * ns).astype(int), 0, ns - 1)
    ax.imshow(
        np.where(on_disk, maps[period][row, column], np.nan),
        cmap='RdBu_r', vmin=-limits[period], vmax=limits[period], **DISK
    )


draw_figure(draw_map)

###############################################################################
# Open and closed regions
# -----------------------

def br_on_disk(period):
    return RegularGridInterpolator(
        (s, phi), maps[period], bounds_error=False, fill_value=None
    )((north, lon_seen))


def open_regions(period, out):
    def polarity_at(north, west):
        distance = np.maximum(np.hypot(west, north) / 0.9999, 1)
        west, north = west / distance, north / distance
        lon = OBSERVER + np.rad2deg(np.arctan2(west, np.sqrt(1 - west**2 - north**2)))
        seeds = SkyCoord(lon * u.deg, np.rad2deg(np.arcsin(north)) * u.deg, 1.01 * u.R_sun, frame=out.coordinate_frame)

        tracer, below = RegionPerformanceTracer(max_steps=2000), lower_region(out)
        lines = tracer.trace_xyz(grid_frame_xyz(seeds, out), below)
        rise = np.array([np.linalg.norm(line[-1]) - np.linalg.norm(line[0]) for line in lines])
        is_open = np.abs(rise) > 0.1

        if below is not out and is_open.any():
            tops = np.array([line[-1] if up > 0 else line[0] for line, up in zip(lines, rise)])[is_open]
            tops *= 1.001 * out.r_cusp / np.linalg.norm(tops, axis=1, keepdims=True)
            above = tracer.trace_xyz(tops, out.region2.unsigned())
            is_open[is_open] = [np.linalg.norm(line, axis=1).max() > 0.9 * out.r_outer for line in above]

        return np.where(is_open, np.sign(rise), 0)

    coarse, fine = np.linspace(-1, 1, 41), np.linspace(-1, 1, 161)

    y, x = np.meshgrid(coarse, coarse, indexing='ij')
    polarity = np.zeros(x.shape)
    needed = np.hypot(x, y) < 1.1
    polarity[needed] = polarity_at(y[needed], x[needed])
    polarity = RegularGridInterpolator((coarse, coarse), polarity)

    y, x = np.meshgrid(fine, fine, indexing='ij')
    polarity = polarity((y, x))
    boundary = (np.abs(polarity - np.round(polarity)) > 1e-9) & (np.hypot(x, y) < 1.02)
    polarity[boundary] = polarity_at(y[boundary], x[boundary])
    polarity = RegularGridInterpolator((fine, fine), polarity)((north, west))

    br = br_on_disk(period)

    return np.where(on_disk, np.where(polarity * np.sign(br) > 0.5, np.sign(br), 0), np.nan)


regions = {
    (period, name): open_regions(period, out)
    for period in maps for name, out in models[period].items()
}


def draw_regions(ax, period, name, styles=STYLES):
    br = br_on_disk(period)
    ax.imshow(
        regions[period, name],
        cmap=ListedColormap([styles[('surface', k)]['color'] for k in (-1, 0, 1)]),
        vmin=-1.5, vmax=1.5, interpolation='nearest', **DISK
    )
    ax.contour(west, north, np.where(on_disk, br, np.nan),  levels=[0], **styles['pil contour'])


draw_figure(draw_regions, [
    Patch(**STYLES[('surface', 1)], label='open region, outward'),
    Patch(**STYLES[('surface', -1)], label='open region, inward'),
    Patch(**STYLES[('surface', 0)], label='closed region'),
    Line2D([], [], **STYLES['pil'], label='polarity inversion line')
])

###############################################################################
# Compact figure
# --------------
SHORT_TITLES = ['PFSS', 'WSA', 'WSA + Interface', 'PFCS', 'CSSS']
PACKAGES = [('sunkit-magex', 0, 0), ('sunkit-magex + magex-cs', 1, 4)]
R_PLOT_SMALL = 4
# sphinx_gallery_thumbnail_number = 4


def compact_figure(styles=STYLES):
    text = {'font.size': 14.5, 'axes.titlesize': 16, 'axes.labelsize': 17}
    text |= {key: styles['foreground']['c'] for key in ('text.color', 'axes.labelcolor', 'axes.edgecolor')}
    text |= {key: styles['background']['c'] for key in ('figure.facecolor', 'axes.facecolor')}

    with plt.rc_context(text):
        fig, axs = plt.subplots(2, 5, figsize=(14, 7.6))

        for row, period in zip(axs, maps):
            for ax, (name, out) in zip(row, models[period].items()):
                draw_regions(ax, period, name, styles=styles)
                draw_lines(ax, out, *lines[period, name], styles=styles)
                ax.set(xlim=(-R_PLOT_SMALL, R_PLOT_SMALL), ylim=(-R_PLOT_SMALL, R_PLOT_SMALL), xticks=[], yticks=[])
            row[0].set_ylabel(period)

        for ax, title in zip(axs[0], SHORT_TITLES):
            ax.set_title(title)

        label_style = {label: styles[key] for key, label in LABELS.items()} | {
            'cusp or source surface': styles['cusp surface'],
        }
        handles = [
            Line2D([], [], **(style | {'lw': style['lw'] * 2}), label=label)
            for label, style in label_style.items()
        ]
        fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, columnspacing=1.6)

        fig.tight_layout(rect=(0, 0.1, 1, 0.945), w_pad=0.4, h_pad=0.4)
        fig.draw_without_rendering()

        for packages, first, last in PACKAGES:
            left, right = axs[0, first].get_position().x0, axs[0, last].get_position().x1
            fig.add_artist(Line2D([left, left, right, right], [0.925, 0.94, 0.94, 0.925], **styles['bracket']))
            fig.text((left + right) / 2, 0.95, packages, ha='center', va='bottom', fontsize=16)

        plt.show()

compact_figure(STYLES)
compact_figure(DARK_STYLE)
