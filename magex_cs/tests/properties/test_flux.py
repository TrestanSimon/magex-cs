import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

import astropy.units as u

from magex_cs.diagnostics import shell_flux
from magex_cs.tests.models import FLUX_LIMITS, R_OUTER


def test_unsigned_flux_above_the_cusp_surface_is_constant(model):
    for region in model.regions:
        if region.above_cusp:
            flux = shell_flux(region.b, region.grid)
            assert np.ptp(flux) / np.abs(flux).max() < model.spec.gauss_tolerance


def test_no_net_flux_through_any_shell(model):
    for region in model.regions:
        if region.above_cusp:
            continue
        flux = shell_flux(region.b, region.grid)
        scale = np.abs(region.b[..., 2]).mean() * 4 * np.pi
        assert np.abs(flux / scale).max() < max(model.spec.gauss_tolerance, 1e-9), region.label


@pytest.mark.applies_when('has_sheet')
def test_footpoint_map_conserves_flux(physics_model):
    region = physics_model.out.region2
    grid = region.grid
    b = region.bg_unsigned.value[..., 2]
    on_cusp = RegularGridInterpolator((grid.pg, grid.sg), b[:, :, 0])
    d_omega = (grid.pg[1] - grid.pg[0]) * (grid.sg[1] - grid.sg[0])
    cell = lambda v: 0.25 * (v[:-1, :-1] + v[1:, :-1] + v[:-1, 1:] + v[1:, 1:])  # noqa: E731
    for k in (5, 12, grid.nr):
        feet = region._footpoints[:, :, k]
        s_foot = feet[..., 2]
        phi_foot = np.mod(np.arctan2(feet[..., 1], feet[..., 0]), 2 * np.pi)
        area = np.linalg.norm(np.cross(
            feet[1:, :-1] - feet[:-1, :-1],
            feet[:-1, 1:] - feet[:-1, :-1]
        ), axis=-1)
        flux_out = cell(b[:, :, k]) * np.exp(2 * grid.rg[k]) * d_omega
        flux_in = cell(on_cusp(np.stack((phi_foot, s_foot), axis=-1))) * grid.r_inner**2 * area
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = (flux_out / flux_in)[:, np.abs(grid.sc) < 0.8]
        assert abs(np.median(ratio) - 1) < 0.02, k
        assert np.mean(np.abs(ratio - 1) < 0.2) > 0.9, k


def _open_flux(out):
    return np.abs(out.br_map(R_OUTER * u.R_sun).data).mean() * R_OUTER**2


def test_open_flux_is_stable_under_coarsening(model):
    m = model.map
    coarse = m.superpixel([2, 2] * u.pix, func=np.mean)
    assert abs(_open_flux(model.rebuild(coarse)) / _open_flux(model.out) - 1) < FLUX_LIMITS[model.case]
