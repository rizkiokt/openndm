"""Geometry construction (FR-GEO)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from . import _core
from .exceptions import InputError

if TYPE_CHECKING:
    import openmc

__all__ = ["INACTIVE", "Geometry", "default_labels"]

INACTIVE = -1
"""Marker for a lattice position that lies outside the core (FR-GEO-2)."""

_BC = {
    "zero_flux": _core.BoundaryType.zero_flux,
    "vacuum": _core.BoundaryType.vacuum,
    "reflective": _core.BoundaryType.reflective,
    "albedo": _core.BoundaryType.albedo,
}
_FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
_AXIS_NAMES = ("x", "y", "axial")
_AXIS_SLICES = ("column", "row", "plane")
_ROW_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def default_labels(n_rows: int, n_columns: int) -> np.ndarray:
    """Build the usual letter-number grid of position labels.

    Parameters
    ----------
    n_rows, n_columns : int
        Radial extent of the lattice, ``shape[1]`` and ``shape[2]`` of a
        :class:`Geometry`.

    Returns
    -------
    ndarray of str, shape (n_rows, n_columns)
        A new array. ``'A1'`` sits at row 0, column 0: rows carry letters
        from the low-y edge, columns numbers from one at the low-x edge.
        Rows past ``'Z'`` take two letters, ``'AA'`` onwards.
    """
    return np.array(
        [
            [f"{_row_letters(row)}{column + 1}" for column in range(n_columns)]
            for row in range(n_rows)
        ],
        dtype=str,
    )


def _row_letters(row: int) -> str:
    letters = ""
    ordinal = row + 1
    while ordinal > 0:
        ordinal, remainder = divmod(ordinal - 1, len(_ROW_LETTERS))
        letters = _ROW_LETTERS[remainder] + letters
    return letters


def _validate_labels(labels: ArrayLike, n_rows: int, n_columns: int) -> np.ndarray:
    grid = np.char.strip(np.asarray(labels, dtype=str))
    if grid.shape != (n_rows, n_columns):
        raise InputError(
            f"labels must have shape {(n_rows, n_columns)} to match the "
            f"radial lattice, got {grid.shape}"
        )
    if np.any(grid == ""):
        raise InputError("a position label cannot be blank")
    distinct, counts = np.unique(grid, return_counts=True)
    if distinct.size != grid.size:
        repeated = sorted(str(v) for v in distinct[counts > 1])
        raise InputError(f"position labels must be unique; {repeated} repeat")
    return grid


def _boundary(value: str | _core.BoundaryType) -> _core.BoundaryType:
    if isinstance(value, str):
        try:
            return _BC[value.lower()]
        except KeyError:
            raise InputError(
                f"unknown boundary condition {value!r}; "
                f"choose from {sorted(_BC)}"
            ) from None
    return value


class Geometry:
    """A 3D node/surface graph, built from a structured core map.

    The Python object is a thin wrapper: solver kernels see only the abstract
    node/surface connectivity, never ``(i, j, k)`` indices, which is what lets
    a hexagonal builder be added later without touching them (FR-GEO-6).

    Parameters
    ----------
    core : openndm._core.Geometry
        The node/surface graph to wrap.
    shape : tuple of int, optional
        Lattice shape ``(nz, ny, nx)``; read from ``core`` when omitted.
    dx, dy, dz : array_like of float, optional
        Node widths in cm along each axis, one per lattice slice after
        subdivision. Recovered from the graph on first access when omitted.
    labels : array_like of str, shape (ny, nx), optional
        Position label per radial lattice position. Built from
        :func:`default_labels` on first access when omitted.

    See Also
    --------
    Geometry.from_lattice : Build one from a composition map.
    """

    def __init__(
        self,
        core: _core.Geometry,
        *,
        shape: Sequence[int] | None = None,
        dx: ArrayLike | None = None,
        dy: ArrayLike | None = None,
        dz: ArrayLike | None = None,
        labels: Sequence[Sequence[str]] | np.ndarray | None = None,
    ) -> None:
        self._g = core
        self._shape = shape or core.lattice_shape
        self._widths = [
            None if w is None else np.asarray(w, dtype=float)
            for w in (dx, dy, dz)
        ]
        self._labels = None
        self._positions = None
        if labels is not None:
            self._labels = _validate_labels(
                labels, self._shape[1], self._shape[2]
            )

    @classmethod
    def from_lattice(
        cls,
        composition: np.ndarray,
        pitch: float | Sequence[float],
        *,
        dz: Sequence[float] | None = None,
        dx: Sequence[float] | None = None,
        dy: Sequence[float] | None = None,
        boundaries: Mapping[str, str] | None = None,
        albedo: Mapping[str, Sequence[float]] | None = None,
        outside: str = "vacuum",
        outside_albedo: Sequence[float] | None = None,
        subdivide: int | Sequence[int] = 1,
        rotation: np.ndarray | None = None,
        labels: Sequence[Sequence[str]] | np.ndarray | None = None,
    ) -> Geometry:
        r"""Build a Cartesian geometry from a ``(nz, ny, nx)`` composition map.

        Parameters
        ----------
        composition : array_like of int, shape (nz, ny, nx)
            Composition index per lattice position, with ``INACTIVE`` (-1)
            marking a position outside the core (FR-GEO-2). A 2D
            ``(ny, nx)`` array is promoted to a single axial plane.
        pitch : float or (dx, dy, dz)
            Uniform node size in cm. Ignored along an axis for which an
            explicit width array is given.
        dx, dy, dz : sequence of float, optional
            Explicit non-uniform node widths in cm (FR-GEO-1), one per *lattice*
            cell, before subdivision. ``subdivide`` splits each of them into
            equal parts, so the extent along the axis does not depend on how
            finely it is meshed.
        boundaries : mapping, optional
            Condition per outer face, keyed ``'x_min'``, ``'x_max'``,
            ``'y_min'``, ``'y_max'``, ``'z_min'``, ``'z_max'`` and valued
            ``'zero_flux'``, ``'vacuum'``, ``'reflective'`` or ``'albedo'``
            (FR-GEO-5). Anything unset defaults to ``'vacuum'``.
        albedo : mapping, optional
            Per-face albedo :math:`\beta_g = J^-/J^+`, one value per group.
            Required for a face set to ``'albedo'``.
        outside : str
            Condition applied where an *interior* face looks at an inactive
            position. This is deliberately separate from ``boundaries``: on a
            quarter-core map the mesh edges carry the symmetry conditions, and
            an out-of-core position must not inherit them.
        outside_albedo : sequence of float, optional
            Albedo :math:`\beta_g = J^-/J^+` applied at those interior faces,
            one value per group. Required when ``outside`` is ``'albedo'``.
        subdivide : int or (nx, ny, nz)
            Split each lattice cell into this many nodes per direction
            (FR-GEO-4). Discontinuity factors follow the composition, so a
            subdivided assembly keeps the ADFs of its parent.
        rotation : array_like of int, shape (nz, ny, nx), optional
            Quarter turns counter-clockwise about +z applied to the assembly
            at each lattice position, 0 to 3 (FR-OPT-7). Only the
            discontinuity factors turn with it; a rotation is meaningless
            without them and costs nothing when they are all one.

            Rotation belongs to the position and not to the composition,
            because one assembly type is loaded at many positions in
            different orientations. This follows KOMODO's ``%ADF`` ``ROT``
            convention, so a deck translates without re-deriving anything.
        labels : array_like of str, shape (ny, nx), optional
            Position label per radial position, defaulting to
            :func:`default_labels`. One per radial position of the lattice
            *after* subdivision, because that is what an index addresses.
            Labels name a whole axial column, which is what a loading
            pattern moves.

        Returns
        -------
        Geometry
            One node per active lattice position, after subdivision.

        Raises
        ------
        InputError
            On a composition map that is neither 2D nor 3D, a ``subdivide``
            below 1, a width array that does not cover its axis, a rotation
            map whose shape or turn count is wrong, a label grid that does
            not cover the radial lattice or repeats a label, or an unknown
            boundary face or condition.

        Examples
        --------
        >>> import numpy as np
        >>> core = np.zeros((4, 3, 3), dtype=int)
        >>> g = Geometry.from_lattice(core, pitch=20.0)
        >>> g.n_nodes
        36
        """
        comp = np.asarray(composition, dtype=np.int32)
        if comp.ndim == 2:
            comp = comp[np.newaxis, :, :]
        if comp.ndim != 3:
            raise InputError(
                f"composition map must be 2D or 3D, got {comp.ndim}D"
            )

        original_shape = comp.shape
        sub = np.broadcast_to(np.asarray(subdivide, dtype=int), (3,))
        if np.any(sub < 1):
            raise InputError("subdivide must be at least 1 in every direction")
        if np.any(sub > 1):
            comp = np.repeat(comp, sub[2], axis=0)
            comp = np.repeat(comp, sub[1], axis=1)
            comp = np.repeat(comp, sub[0], axis=2)

        nz, ny, nx = comp.shape
        p = np.broadcast_to(np.asarray(pitch, dtype=float), (3,))
        widths = []
        for axis, (n, explicit, sub_n) in enumerate(
            zip((nx, ny, nz), (dx, dy, dz), sub, strict=True)
        ):
            if explicit is None:
                widths.append(np.full(n, p[axis] / sub_n, dtype=float))
            else:
                shared_width = np.asarray(explicit, dtype=float) / sub_n
                w = np.repeat(shared_width, sub_n)
                if w.size != n:
                    raise InputError(
                        f"axis {axis}: {w.size} widths for {n} nodes"
                    )
                widths.append(w)

        spec = _core.CartesianSpec()
        spec.dx, spec.dy, spec.dz = (list(w) for w in widths)
        spec.composition = [int(v) for v in comp.ravel(order="C")]

        if rotation is not None:
            turns = np.asarray(rotation, dtype=np.int32)
            if turns.ndim == 2:
                turns = turns[np.newaxis, :, :]
            if turns.shape != original_shape:
                raise InputError(
                    f"rotation map must have shape {original_shape} to match "
                    f"the composition map, got {turns.shape}"
                )
            if np.any(turns < 0) | np.any(turns > 3):
                raise InputError(
                    "rotation must be 0, 1, 2 or 3 quarter turns "
                    "counter-clockwise"
                )
            if np.any(sub > 1):
                turns = np.repeat(turns, sub[2], axis=0)
                turns = np.repeat(turns, sub[1], axis=1)
                turns = np.repeat(turns, sub[0], axis=2)
            spec.rotation = [int(v) for v in turns.ravel(order="C")]

        bc = dict.fromkeys(_FACES, "vacuum")
        bc.update({k.lower(): v for k, v in (boundaries or {}).items()})
        unknown = set(bc) - set(_FACES)
        if unknown:
            raise InputError(
                f"unknown boundary face(s) {sorted(unknown)}; "
                f"expected {list(_FACES)}"
            )
        spec.bc = [_boundary(bc[f]) for f in _FACES]

        alb = {k.lower(): list(map(float, v)) for k, v in (albedo or {}).items()}
        spec.albedo = [alb.get(f, []) for f in _FACES]
        spec.inactive_bc = _boundary(outside)
        spec.inactive_albedo = list(map(float, outside_albedo or []))

        return cls(
            _core.Geometry.from_cartesian(spec),
            shape=(nz, ny, nx),
            dx=widths[0],
            dy=widths[1],
            dz=widths[2],
            labels=labels,
        )

    @classmethod
    def from_openmc(
        cls,
        lattice: openmc.RectLattice,
        *,
        domains: Sequence | None = None,
        dz: Sequence[float] | None = None,
        **options: object,
    ) -> Geometry:
        """Build a Cartesian geometry from an ``openmc.RectLattice`` (FR-GEO-7).

        Parameters
        ----------
        lattice : openmc.RectLattice
            Core lattice, one position per node before ``subdivide``. Its
            pitch sets the node widths in cm. Positions holding its ``outer``
            universe become ``INACTIVE``.
        domains : sequence of openmc.Universe or int, optional
            Universes, or their ids, in composition order. Pass the sequence
            the MGXS library was built on; defaults to
            :func:`openndm.gc.lattice_universes`.
        dz : sequence of float, optional
            Axial node widths in cm. Required for a two-dimensional lattice,
            which is extruded through one plane per width, and refused for a
            three-dimensional one, whose z pitch already sets them.
        **options
            Passed to :meth:`from_lattice`: ``boundaries``, ``albedo``,
            ``outside``, ``outside_albedo``, ``subdivide``, ``rotation``
            and ``labels``.

        Returns
        -------
        Geometry
            One node per lattice position, after ``subdivide``.

        Raises
        ------
        InputError
            On a missing or redundant ``dz``, on ``pitch``, ``dx`` or ``dy`` in
            ``options``, or on a universe the domains do not cover.
        """
        from .gc.lattice import composition_map

        fixed_by_lattice = sorted({"pitch", "dx", "dy"} & options.keys())
        if fixed_by_lattice:
            raise InputError(
                f"{fixed_by_lattice} come from the lattice's pitch and "
                "cannot be overridden"
            )

        composition = composition_map(lattice, domains)
        x_pitch, y_pitch, *z_pitch = lattice.pitch
        if lattice.ndim == 3:
            if dz is not None:
                raise InputError(
                    "a three-dimensional lattice sets dz from its z pitch"
                )
            dz = np.full(composition.shape[0], z_pitch[0])
        else:
            if dz is None:
                raise InputError(
                    "a two-dimensional lattice needs dz, the axial node widths"
                )
            composition = np.repeat(composition, len(dz), axis=0)

        ny, nx = composition.shape[1:]
        return cls.from_lattice(
            composition,
            pitch=x_pitch,
            dx=np.full(nx, x_pitch),
            dy=np.full(ny, y_pitch),
            dz=dz,
            **options,
        )

    @property
    def n_nodes(self) -> int:
        """Number of active nodes in the graph."""
        return self._g.n_nodes

    @property
    def n_surfaces(self) -> int:
        """Number of surfaces in the graph, boundary surfaces included."""
        return self._g.n_surfaces

    @property
    def n_compositions(self) -> int:
        """Number of distinct composition indices the nodes refer to."""
        return self._g.n_compositions

    @property
    def shape(self) -> tuple[int, int, int]:
        """Shape ``(nz, ny, nx)`` of the originating lattice."""
        return tuple(self._shape)

    @property
    def volumes(self) -> np.ndarray:
        """Node volumes in cm^3, shape ``(n_nodes,)``.

        A copy, gathered from the node graph on every access.
        """
        return self._g.volumes

    @property
    def total_volume(self) -> float:
        """Summed volume of the active nodes, in cm^3."""
        return self._g.total_volume

    @property
    def compositions(self) -> np.ndarray:
        """Composition index per node, shape ``(n_nodes,)``.

        A copy, gathered from the node graph on every access.
        """
        return self._g.compositions

    @property
    def rotations(self) -> np.ndarray:
        """Quarter turns counter-clockwise per node, shape ``(n_nodes,)``.

        A copy, gathered from the node graph on every access.
        """
        return self._g.rotations

    @property
    def dx(self) -> np.ndarray:
        """Node widths along x in cm, one per column of ``shape[2]``.

        The array this Geometry holds, not a copy.
        """
        return self._width(0)

    @property
    def dy(self) -> np.ndarray:
        """Node widths along y in cm, one per row of ``shape[1]``.

        The array this Geometry holds, not a copy.
        """
        return self._width(1)

    @property
    def dz(self) -> np.ndarray:
        """Axial node widths in cm, one per plane of ``shape[0]``.

        The array this Geometry holds, not a copy. A control rod bank at a
        continuous position needs the plane boundaries, and a caller
        reconstructing them from its own input gets them wrong as soon as
        ``subdivide`` is used: the widths here are the post-subdivision ones.
        """
        return self._width(2)

    @property
    def labels(self) -> np.ndarray:
        """Position label per radial lattice position, shape ``(ny, nx)``.

        A copy. Defaults to :func:`default_labels` over the radial lattice,
        which is the one ``subdivide`` produced.
        """
        return self._label_grid().copy()

    def position(self, where: int | str) -> int:
        """Resolve a radial position to its flat index.

        Parameters
        ----------
        where : int or str
            Flat index into the ``(ny, nx)`` radial lattice, or a label from
            :attr:`labels`. Labels are matched exactly, ignoring only
            surrounding whitespace.

        Returns
        -------
        int
            Flat radial index, ``row * shape[2] + column``.

        Raises
        ------
        InputError
            On an unknown label, or an index outside the radial lattice.
        """
        if isinstance(where, str):
            try:
                return self._label_positions()[where.strip()]
            except KeyError:
                grid = self._label_grid()
                raise InputError(
                    f"unknown position label {where!r}; the "
                    f"{grid.shape[0]}x{grid.shape[1]} grid runs "
                    f"{str(grid[0, 0])!r} to {str(grid[-1, -1])!r}"
                ) from None
        index = int(where)
        n_positions = self.shape[1] * self.shape[2]
        if not 0 <= index < n_positions:
            raise InputError(
                f"radial position {index} is outside the "
                f"{self.shape[1]}x{self.shape[2]} lattice"
            )
        return index

    def _label_grid(self) -> np.ndarray:
        if self._labels is None:
            self._labels = default_labels(self.shape[1], self.shape[2])
        return self._labels

    def _label_positions(self) -> dict[str, int]:
        if self._positions is None:
            self._positions = {
                str(label): index
                for index, label in enumerate(self._label_grid().ravel())
            }
        return self._positions

    @property
    def lattice_to_node(self) -> np.ndarray:
        """Node index per flat lattice position, -1 where inactive.

        Shape ``(nz * ny * nx,)``. A copy of the C++ mapping.
        """
        return self._g.lattice_to_node

    def expand(self, node_values: np.ndarray, fill: float = np.nan) -> np.ndarray:
        """Scatter a per-node array back onto the ``(nz, ny, nx)`` lattice.

        Parameters
        ----------
        node_values : array_like, shape (n_nodes, ...)
            One value, or one trailing row, per active node. Trailing
            dimensions are carried through.
        fill : float, optional
            Value given to the inactive positions.

        Returns
        -------
        ndarray, shape (nz, ny, nx, ...)
            A new array, in the units of ``node_values``.

        Raises
        ------
        InputError
            If ``node_values`` does not hold one entry per node.
        """
        values = np.asarray(node_values, dtype=float)
        if values.shape[0] != self.n_nodes:
            raise InputError(
                f"expected {self.n_nodes} node values, got {values.shape[0]}"
            )
        mapping = self.lattice_to_node
        out = np.full(mapping.shape + values.shape[1:], fill, dtype=float)
        active = mapping >= 0
        out[active] = values[mapping[active]]
        return out.reshape(self.shape + values.shape[1:])

    def _width(self, axis: int) -> np.ndarray:
        if self._widths[axis] is None:
            self._widths[axis] = self._derive_widths(axis)
        return self._widths[axis]

    def _derive_widths(self, axis: int) -> np.ndarray:
        """Recover one axis's node widths from the node graph.

        Only reached for a Geometry built straight from a ``_core.Geometry``
        rather than through :meth:`from_lattice`, which records them.
        """
        widths = np.zeros(self.shape[2 - axis], dtype=float)
        for node in self._g.nodes:
            widths[node.ijk[axis]] = node.width[axis]
        if np.any(widths <= 0.0):
            raise InputError(
                f"could not recover the {_AXIS_NAMES[axis]} mesh: "
                f"{_AXIS_SLICES[axis]}(s) "
                f"{np.flatnonzero(widths <= 0.0).tolist()} have no active node"
            )
        return widths

    def set_composition(self, node: int, composition: int) -> None:
        """Reassign one node's composition in place (FR-OPT-7).

        Parameters
        ----------
        node : int
            Node index, as :attr:`lattice_to_node` numbers them.
        composition : int
            Composition index into the library.
        """
        self._g.set_composition(int(node), int(composition))

    def set_rotation(self, node: int, quarter_turns: int) -> None:
        """Rotate one node's assembly in place, counter-clockwise (FR-OPT-7).

        Parameters
        ----------
        node : int
            Node index, as :attr:`lattice_to_node` numbers them.
        quarter_turns : int
            0 to 3. Only the discontinuity factors turn with it.
        """
        self._g.set_rotation(int(node), int(quarter_turns))

    def __repr__(self) -> str:
        nz, ny, nx = self.shape
        return (
            f"<Geometry {nx}x{ny}x{nz} lattice, {self.n_nodes} nodes, "
            f"{self.n_surfaces} surfaces>"
        )
