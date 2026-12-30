"""
Field line tracers for shell domains.

`sunkit_magex.pfss.tracing.PythonTracer` works unchanged.
"""
import warnings
import weakref

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from streamtracer import VectorGrid
from sunkit_magex.pfss import coords, fieldline
from sunkit_magex.pfss.tracing import PerformanceTracer, PythonTracer, Tracer

from magex_cs.grid import RegionGrid

__all__ = ["RegionPerformanceTracer", "PythonTracer", "SCSTracer", "b_magnitude", "grid_frame_skycoord", "grid_frame_xyz"]


#: The vector grids of the outputs traced last, by the axis the grid is turned to (None: as it is). A line of
#: a two-region model needs three outputs: the inner region, and the outer one with and without its signs.
_VECTOR_GRIDS = weakref.WeakKeyDictionary()
_MAX_OUTPUTS = 3

_TURNED_AXES = np.array([
    [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]
], dtype=float)


class RegionPerformanceTracer(PerformanceTracer):
    r"""
    `~sunkit_magex.pfss.tracing.PerformanceTracer` for an output defined on a
    `~magex_cs.grid.RegionGrid`.

    Notes
    -----
    The compiled tracer steps in longitude and :math:`s = \sin(\mathrm{latitude})`.
    There, a line cannot cross a pole, and the field is badly interpolated in the last cells.
    So, a line that comes within ``POLAR_CELLS`` cells of a pole is traced again on a copy of
    the field whose grid has its poles on the equator, on the one of two perpendicular axes
    that the line stays farther away from.
    """
    POLAR_CELLS = 2

    @staticmethod
    def vector_grid(output):
        return _vector_grid(output.bg, output.grid)

    def trace(self, seeds, output):
        self.validate_seeds(seeds)
        lines = self.trace_xyz(grid_frame_xyz(seeds, output), output)
        return fieldline.FieldLines([fieldline.FieldLine(*line.T, output) for line in lines])

    def trace_xyz(self, seeds, output):
        if self.max_steps == 'auto':
            self.tracer.max_steps = int(4 * output.grid.nr / self.step_size)
        self.tracer.ds = self.step_size * output.grid._grid_spacing[2]

        lines, ran_out = self._trace_xyz(seeds, output)

        # The largest |x|, |y| and |z| of the directions along each line.
        reach = np.array([
            np.abs(points / np.linalg.norm(points, axis=1, keepdims=True)).max(axis=0)
            for points in (np.vstack((seed, line)) for seed, line in zip(seeds, lines))
        ])
        axis = np.argmin(reach[:, :2], axis=1)
        polar = reach[:, 2] > 1 - self.POLAR_CELLS * 2 / output.grid.ns
        polar &= reach[:, 2] > reach[np.arange(len(seeds)), axis]
        for turned_to in (0, 1):
            index = np.flatnonzero(polar & (axis == turned_to))
            if len(index):
                again, ran_out[index] = self._trace_xyz(seeds[index], output, turned_to)
                for i, line in zip(index, again):
                    lines[i] = line

        if np.any(ran_out):
            warnings.warn(
                'At least one field line ran out of steps during tracing.\n'
                'You should probably increase max_steps '
                f'(currently set to {self.max_steps}) and try again.'
            )
        return lines

    def _trace_xyz(self, xyz, output, axis=None):
        """
        The lines through ``xyz`` (N, 3), in the frame of the grid, as a list of xyz, and whether each ran out
        of steps. With ``axis`` (0 or 1) they are traced on the grid that has its poles on the x or y axis.
        """
        grids = _VECTOR_GRIDS.setdefault(output, {})
        if len(_VECTOR_GRIDS) > _MAX_OUTPUTS:
            del _VECTOR_GRIDS[next(iter(_VECTOR_GRIDS))]
        if axis not in grids:
            grids[axis] = (
                self.vector_grid(output) if axis is None else
                _vector_grid(_turned_field(output, axis), output.grid)
            )
        axes = np.eye(3) if axis is None else _TURNED_AXES[axis]
        rho, s, phi = coords.cart2strum(*(axes @ xyz.T))
        self.tracer.trace(np.stack((phi, s, rho), axis=-1), grids[axis])

        rho_in, rho_out = output.grid.rg[0], output.grid.rg[-1]
        lines = []
        for x in self.tracer.xs:
            x = x[(x[:, 2] <= rho_out) & (x[:, 2] >= rho_in) & (np.abs(x[:, 1]) < 1)]
            lines.append(np.stack(coords.strum2cart(x[:, 2], x[:, 1], x[:, 0]), axis=-1) @ axes)
        ran_out = np.asarray(self.tracer.ROT) == 1
        return lines, ran_out.reshape(len(lines), -1).any(axis=1)


def _vector_grid(b, grid):
    """
    The `streamtracer.VectorGrid` of a field on ``grid`` as in the parent, apart from the radial origin and
    two changes for streamtracer (2.7).

    * The grid goes around twice in longitude, starting from half a turn before the first longitude, which
      moves that end away from the lines. This is necessary because streamertracer (2.7) takes a step in the
      wrong direction when crossing the lower end of a cyclic axis. This occurs because the position is only
      wrapped after a full step, resulting in intermediate points below the axis getting incorrectly assigned
      to the last grid cell.
    * In radius there are two very thin cells on top. The last one has the direction of the field on the top
      layer, and its extrapolation down to the lowest layer is the field there. Without them, a line that comes
      down can hover above the lowest layer until it runs out of steps.
    """
    vectors = np.array(b, dtype=float)
    sqrtsg = grid._sqrtsg_correction
    with np.errstate(divide='ignore', invalid='ignore'):
        vectors[..., 0] /= sqrtsg
    vectors[:, 0, :, 0] = 0
    vectors[:, -1, :, 0] = 0
    vectors[..., 1] *= -sqrtsg

    before = grid.nphi // 2
    vectors = np.concatenate((vectors[-1 - before:-1], vectors[:-1], vectors[:grid.nphi - before + 1]))

    thin = 1e-4 * (grid.rg[1] - grid.rg[0])
    lowest, top = vectors[:, :, :1], vectors[:, :, -1:]
    strength = np.linalg.norm(top, axis=-1, keepdims=True)
    top = top * np.linalg.norm(lowest, axis=-1, keepdims=True) / np.where(strength > 0, strength, 1)
    slope = (top - lowest) / (grid.rg[-1] + thin - grid.rg[0])
    vectors = np.concatenate((vectors, top, top + thin * slope), axis=2)

    dphi, ds, _ = grid._grid_spacing
    grid_coords = [
        dphi * (np.arange(len(vectors)) - before),
        -1 + ds * np.arange(vectors.shape[1]),
        np.append(grid.rg, grid.rg[-1] + thin * np.array([1, 2]))
    ]

    return VectorGrid(vectors, cyclic=[True, False, False], grid_coords=grid_coords)


def _turned_field(output, axis):
    """
    The field of ``output``, (B_phi, B_theta, B_r), on a grid of the same size with its poles moved to the
    x or y axis (``axis`` 0 or 1). Its cartesian components are interpolated linearly in longitude and latitude.
    """
    grid = output.grid
    n, th_hat, ph_hat = (v[:, :, np.newaxis] for v in RegionGrid.unit_vectors(grid))
    b = np.asarray(output.bg)
    b_cartesian = b[..., :1] * ph_hat + b[..., 1:2] * th_hat + b[..., 2:] * n

    from_south = np.arccos(-np.clip(grid.sg, -1, 1))

    # points of the turned grid in the old frame
    old_n = n[:, :, 0] @ _TURNED_AXES[axis]
    phi = np.arctan2(old_n[..., 1], old_n[..., 0]) % (2 * np.pi)
    angle = np.arccos(-np.clip(old_n[..., 2], -1, 1))

    turned = RegularGridInterpolator((grid.pg, from_south), b_cartesian)(np.stack((phi, angle), axis=-1))
    turned = turned @ _TURNED_AXES[axis].T
    turned = np.stack([np.sum(turned * v, axis=-1) for v in (ph_hat, th_hat, n)], axis=-1)
    turned[-1] = turned[0]
    return turned


def grid_frame_xyz(coords_, output):
    x, y, z = Tracer.coords_to_xyz(coords_.copy(), output)
    return np.stack((np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(z)), axis=-1)


def _line_xyz(fline, output):
    if getattr(fline, '_output', None) is output:
        return np.stack((fline._x, fline._y, fline._z), axis=-1)
    return grid_frame_xyz(fline.coords, output)


def grid_frame_skycoord(xyz, output):
    fl = fieldline.FieldLine(xyz[:, 0], xyz[:, 1], xyz[:, 2], output)
    return fl.coords


class SCSTracer(Tracer):
    r"""
    Field line tracer for `magex_cs.scs.Output` that traces the *unsigned*
    field above the cusp surface and the signed field below it.

    The signed field above the cusp surface flips sign across the current
    sheet. Field lines converge on the sheet, and where one comes within a
    cell of it the interpolated :math:`B_r` is about zero, so the line can
    stagnate and turn back when the model should have no such line. The
    model assigns polarity from footpoints along the *unsigned* field, which is
    smooth and has :math:`B_r > 0`, so this tracer follows it above the cusp
    surface and carries the polarity through. Below the cusp surface the signed
    field is traced as usual, and the pieces are joined at the cusp surface.

    Care must be taken when tracing field lines through a field built using
    the cusp surface vector fit (``cusp_fit='vector'``). The vector fit cannot
    match all components at the cusp surface perfectly, and :math:`B_r` will
    have opposite signs just below and just above the cusp surface in a narrow
    band next to the current sheet. A line that rises beside the band can arch
    over and return to the cusp surface. SCSTracer warns if there are such
    lines, and follows them along the cusp surface to the other side of the
    inversion line. (See `_along_cusp`.)

    Parameters
    ----------
    max_steps, step_size
        As for `RegionPerformanceTracer`. The last step to the cusp surface
        is taken in ten smaller ones, so pieces are joined to within about a
        tenth of a step.
    """
    MAX_CROSSINGS = 20
    TOGETHER = 256  # Number of lines traced together

    def __init__(self, max_steps='auto', step_size=0.5):
        self.max_steps = max_steps
        self.step_size = step_size

    def _sub(self, refine=1):
        return RegionPerformanceTracer(max_steps=self.max_steps, step_size=self.step_size / refine)

    def trace(self, seeds, output):
        self.validate_seeds(seeds)
        if getattr(output, 'region1', None) is None or not hasattr(output, 'region2'):
            return self._sub().trace(seeds, output)
        xyz = grid_frame_xyz(seeds, output)
        traced = []
        for start in range(0, len(xyz), self.TOGETHER):
            traced += self._trace_together([self._line(seed, output) for seed in xyz[start:start + self.TOGETHER]], output)
        lines = [line for line, _ in traced]
        number = sum(along_cusp for _, along_cusp in traced)
        if number:
            warnings.warn(
                f'{number} of {len(lines)} field lines get to the cusp surface in the band next to the '
                'current sheet where B_r of the vector fit is inward, and the model has no way on for them there. '
                'SCSTracer follows them along the cusp surface to the other side of the sheet.'
            )
        lines = self._orient_along_b(lines, output.region1, output.r_cusp)
        return fieldline.FieldLines([fieldline.FieldLine(*line.T, output) for line in lines])

    def _trace_together(self, lines, output):
        """
        The results of the generators ``lines``. Each of them follows one line, and yields when it needs a piece
        (see `_piece`). The pieces that all of them wait for are traced in one call, which is much faster than one
        call for each piece.
        """
        results, waiting = [None] * len(lines), {}

        def go_on(i, piece):
            try:
                waiting[i] = lines[i].send(piece)
            except StopIteration as end:
                results[i] = end.value

        for i in range(len(lines)):
            go_on(i, None)
        while waiting:
            wanted, waiting = waiting, {}
            for kind in {(above, refine) for _, above, refine in wanted.values()}:
                index = [i for i, (_, *this) in wanted.items() if tuple(this) == kind]
                above, refine = kind
                region = output.region2.unsigned() if above else output.region1
                pieces = self._sub(refine).trace_xyz(np.array([wanted[i][0] for i in index]), region)
                for i, piece in zip(index, pieces):
                    go_on(i, piece)
        return results

    def _line(self, xyz, output):
        """
        The whole line through ``xyz`` and whether a part of it follows the cusp surface (`_along_cusp`).
        """
        above = bool(np.linalg.norm(xyz) > output.r_cusp * (1 + 1e-9))
        line = yield from self._piece(xyz, above)
        if not len(line):
            return line, False

        before, along_cusp_before = yield from self._continue(line[::-1], above, output)
        after, along_cusp_after = yield from self._continue(line, above, output)
        return np.vstack((before[::-1], line, after)), along_cusp_before or along_cusp_after

    @staticmethod
    def _piece(xyz, above, refine=1):
        """
        The line through ``xyz`` in one region (the unsigned field if ``above``), as xyz in path order.
        """
        return (yield xyz, above, refine)

    def _continue(self, line, above, output):
        """
        Continue following ``line``, a piece in one region in path order.
        """
        pieces = [np.empty((0, 3))]
        along_cusp = False
        for _ in range(self.MAX_CROSSINGS):
            if not self._at_cusp(line[-1], above, output):
                # The piece ended at the photosphere or outer boundary (or it ran out of steps)
                break

            # 1. The piece stops up to a step short of the cusp surface. Now go the rest of the way.
            landing = yield from self._landing(line, above, output)
            if len(landing):
                pieces.append(landing)
                line = np.vstack((line, landing))
                if not self._at_cusp(line[-1], above, output):
                    # With smaller steps the line only passes close to the cusp surface, without reaching it,
                    # and the landing already follows it to the other edge of the region.
                    break

            # 2. Look for the way on across the cusp surface. The line is trapped if there is none.
            # From above: the line has arched over and returned to the cusp surface on the side of the sheet
            # that it left from.
            trapped = above and self._ends_trapped(line, output)

            if not trapped:
                leg = yield from self._leg(line[-1], not above, output)
                # From below: the line has come up into the band. Above the cusp surface there is no leg, or
                # only the one along which an arch comes down to this point.
                trapped = not above and (len(leg) < 2 or self._ends_trapped(leg[::-1], output))

            if trapped:
                # Continue along the cusp surface to an inversion line
                along_cusp = True
                line, above, leg = yield from self._along_cusp(line[-1], above, output)
                pieces.append(line)
                leg = yield from self._leg(line[-1], above, output)
            else:
                above = not above

            if len(leg) < 2:
                # No leg leads away from the cusp surface, even with smaller steps.
                break

            line = leg
            pieces.append(line)

        return np.vstack(pieces), along_cusp

    def _landing(self, line, above, output):
        """
        The rest of the way to the cusp surface from the end of ``line``, less than a step from the surface,
        with smaller steps. A line that arches over just above the cusp surface can return to the cusp surface
        a few degrees away.
        """
        if len(line) < 2:
            return np.empty((0, 3))
        piece = yield from self._piece(line[-1], above, refine=10)
        if len(piece) < 2:
            return np.empty((0, 3))
        i = np.argmin(np.linalg.norm(piece - line[-1], axis=1))
        legs = [leg for leg in (piece[i:], piece[i::-1]) if len(leg) > 1]
        leg = max(legs, key=lambda leg: np.dot(leg[1] - leg[0], line[-1] - line[-2]))
        return leg[1:] if np.dot(leg[1] - leg[0], line[-1] - line[-2]) > 0 else np.empty((0, 3))

    def _leg(self, end, above, output):
        """
        The piece that continues from ``end`` on the other side of the cusp surface.
        """
        start = end * (output.r_cusp * (1 + (1e-6 if above else -1e-6)) / np.linalg.norm(end))
        piece = yield from self._piece(start, above)
        if len(piece) < 2:                                   # it is back at the cusp surface within a step
            piece = yield from self._piece(start, above, refine=10)
        if len(piece) < 2:
            return piece

        _, field_below, field_above, br_below, br_above = self._at_the_cusp_surface(end, output)
        inward = np.copysign(1, br_above) * field_above if above else -np.copysign(1, br_below) * field_below
        i = np.argmin(np.linalg.norm(piece - start, axis=1))
        legs = [leg for leg in (piece[i:], piece[i::-1]) if len(leg) > 1]
        return max(legs, key=lambda leg: np.dot(leg[1] - leg[0], inward))

    @staticmethod
    def _at_the_cusp_surface(xyz, output):
        """
        The field on both sides of the cusp surface at the point on the surface in the direction of ``xyz``.

        Returns the polarity, the reversed field below, the unsigned field above, and their B_r.
        """
        n = xyz / np.linalg.norm(xyz)
        below = output.region1.bvec_xyz(n * output.r_cusp * (1 - 1e-6)).value[0]
        above = output.region2.unsigned().bvec_xyz(n * output.r_cusp * (1 + 1e-6)).value[0]
        polarity = 1 if np.dot(below, n) >= 0 else -1
        return polarity, polarity * below, above, polarity * np.dot(below, n), np.dot(above, n)

    def _ends_trapped(self, line, output):
        """
        Whether ``line`` ends where the field on both sides points at the surface. This occurs in the band next
        to the current sheet where the unsigned B_r is negative on the side it left from.
        """
        if not (self._at_cusp(line[0], True, output) and self._at_cusp(line[-1], True, output)):
            return False
        polarity, _, _, _, br_above = self._at_the_cusp_surface(line[-1], output)
        return br_above < 0 and polarity == self._at_the_cusp_surface(line[0], output)[0]

    def _along_cusp(self, xyz, above, output):
        """
        The way forward from a point where the field on both sides points at the cusp surface is along the surface
        in the direction of the mixture of the two fields that has no radial component. This leads to the inversion
        line and across it. On the other side, both fields point away from the surface, so the line leaves into the
        region that it came from (``above`` the surface or not), where as much flux has left into that region as came
        in between the start and the inversion line. So lines keep their order. If the band ends before that, the line
        goes on there: upward on the side of the inversion line that it started on, and downward on the other.

        Returns the points, whether the line continues on above the cusp surface, and the leg along which it does.
        """
        position = xyz * (output.r_cusp / np.linalg.norm(xyz))
        path = [position]
        step_length = self.step_size * output.region1.grid.ds * output.r_cusp
        max_steps = int(2 * np.pi * output.r_cusp / step_length)  # once around the cusp surface

        starting_polarity, b_below, b_above, br_below, br_above = self._at_the_cusp_surface(position, output)
        on_starting_side = True  # of the inversion line
        inflow = abs(br_above) if above else br_below  # flux per area that comes in at the surface here
        net_flux = 0.0

        for _ in range(max_steps):
            # One step along the mixture of the two fields that has no radial component.
            b_along = br_below * b_above - br_above * b_below
            if not on_starting_side:
                b_along = -b_along
            next_position = position + step_length * b_along / np.linalg.norm(b_along)
            next_position = next_position * (output.r_cusp / np.linalg.norm(next_position))

            previous_br_below, previous_inflow, was_on_starting_side = br_below, inflow, on_starting_side
            polarity, b_below, b_above, br_below, br_above = self._at_the_cusp_surface(next_position, output)
            on_starting_side = polarity == starting_polarity

            inflow = abs(br_above) if above else br_below
            if not on_starting_side:
                inflow = -inflow

            if on_starting_side == was_on_starting_side:
                fraction_before = 0.5
            else:
                fraction_before = previous_br_below / (previous_br_below + br_below)
            step_flux = fraction_before * previous_inflow + (1 - fraction_before) * inflow

            if not on_starting_side and net_flux + step_flux <= 0:  # the line leaves within this step
                if net_flux > 0:
                    exit_position = position + (next_position - position) * (net_flux / -step_flux)
                else:
                    exit_position = next_position

                leg = yield from self._leg(exit_position, above, output)
                if above and len(leg) < 2:
                    path.append(exit_position)
                    break

                # The field above the surface divides close to the inversion line, but not exactly there. A line
                # that leaves between the two comes down on the side it started from, so go on until it does not.
                returns_to_starting_side = (
                    above and self._at_cusp(leg[-1], True, output)
                    and self._at_the_cusp_surface(leg[-1], output)[0] == starting_polarity
                )
                if not returns_to_starting_side:
                    return np.array([*path, exit_position]), above, leg

            net_flux = max(net_flux + step_flux, 0.0)
            position = next_position
            path.append(position)

            if br_above >= 0:  # the band ended
                break

        leg = yield from self._leg(path[-1], on_starting_side, output)
        return np.array(path), on_starting_side, leg

    def _at_cusp(self, xyz, above, output):
        grid = (output.region2 if above else output.region1).grid
        r, r_cusp = np.linalg.norm(xyz), output.r_cusp
        other = np.exp(grid.rg[-1 if above else 0])
        near = 4 * self.step_size * grid.dr * r_cusp
        return abs(r - r_cusp) <= min(near, abs(r - other))

    @staticmethod
    def _orient_along_b(lines, r1, r_cusp):
        """
        Order the points of each line along the signed field, as the pfss tracers do (the
        solar footpoint first for outward field), which sets
        `~sunkit_magex.pfss.fieldline.FieldLine.polarity`.
        """
        lines, middle = list(lines), {}
        for i, line in enumerate(lines):
            if len(line) < 3:
                continue
            r = np.linalg.norm(line, axis=1)
            if r[0] > r[-1]:
                lines[i], r = line[::-1], r[::-1]
            n_below = np.argmax(r >= 0.98 * r_cusp) if np.any(r >= 0.98 * r_cusp) else len(r)
            if n_below > 0:
                middle[i] = min(n_below // 2, len(line) - 2)
        if middle:
            field = r1.bvec_xyz(np.array([lines[i][k] for i, k in middle.items()])).value
            for (i, k), b in zip(middle.items(), field):
                if np.dot(lines[i][k + 1] - lines[i][k], b) <= 0:
                    lines[i] = lines[i][::-1]
        return lines


def b_magnitude(fline, output):
    xyz = _line_xyz(fline, output)
    r = np.linalg.norm(xyz, axis=1)
    unit = output.bunit
    above = r > output.r_cusp
    if np.any(~above) and output.region1 is None:
        raise ValueError('There is no field below the cusp surface in this model.')
    out = np.empty(len(r))
    for mask, region in (
        (~above, output.region1),
        (above, output.region2.unsigned())
    ):
        if np.any(mask) and region is not None:
            out[mask] = np.linalg.norm(region.bvec_xyz(xyz[mask]).value, axis=1)
    return out * unit
