"""HDF5 statepoint output and reader (FR-OUT-1, FR-OUT-2).

The layout follows OpenMC's conventions so that a user fluent in
``openmc.StatePoint`` can read an OpenNDM statepoint without new habits:
a ``filetype`` attribute identifying the file, an integer
``format_version``, scalars as root attributes and results as datasets.
"""

from __future__ import annotations

import datetime as _dt
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .exceptions import InputError

if TYPE_CHECKING:
    from .model import Model, Result

__all__ = ["STATEPOINT_FORMAT_VERSION", "StatePoint", "write_statepoint"]

STATEPOINT_FORMAT_VERSION = 1
"""Layout version of the statepoint file."""

_FILETYPE = "openndm_statepoint"


def write_statepoint(
    path: os.PathLike | str,
    result: Result,
    model: Model,
    *,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write a solve result to ``statepoint.h5``.

    Parameters
    ----------
    path : path-like
        Destination file.
    result : Result
        The object returned by :meth:`openndm.Model.solve`.
    model : Model
        Provides the geometry and library metadata written alongside.
    extra : mapping of str to scalar, optional
        Additional scalar metadata stored as root attributes, a string going
        in as bytes like every other string in the file. A key that repeats
        one of the attributes below replaces it. Use it to record conventions
        that a downstream comparison needs, such as which leakage correction
        produced the group constants.

    Returns
    -------
    pathlib.Path
        The file written, which is ``path`` as a :class:`pathlib.Path`.

    Notes
    -----
    Root attributes are ``filetype``, ``format_version``, ``version``,
    ``date_and_time``, ``kernel``, ``mode``, ``k_eff``, ``converged``,
    ``outer_iterations`` and ``runtime_seconds``, the last in seconds.

    The ``geometry`` group holds node volumes in cm^3, the composition index
    per node and the flat ``lattice_to_node`` mapping. The ``results`` group
    holds ``flux`` of shape ``(n_nodes, n_groups)``, ``power`` of shape
    ``(n_nodes,)``, ``radial_power`` of shape ``(ny, nx)`` and ``axial_power``
    of shape ``(nz,)``, all relative rather than in absolute units.
    :class:`StatePoint` reads the layout back.
    """
    import h5py

    from . import __version__

    path = Path(path)
    with h5py.File(path, "w") as f:
        f.attrs["filetype"] = np.bytes_(_FILETYPE)
        f.attrs["format_version"] = STATEPOINT_FORMAT_VERSION
        f.attrs["version"] = np.bytes_(__version__)
        f.attrs["date_and_time"] = np.bytes_(
            _dt.datetime.now(_dt.timezone.utc).isoformat()
        )
        f.attrs["kernel"] = np.bytes_(result.kernel)
        f.attrs["mode"] = np.bytes_(model.settings.mode)
        f.attrs["k_eff"] = float(result.k_eff)
        f.attrs["converged"] = bool(result.converged)
        f.attrs["outer_iterations"] = int(result.outer_iterations)
        f.attrs["runtime_seconds"] = float(result.runtime)
        for key, value in (extra or {}).items():
            f.attrs[key] = (
                np.bytes_(value) if isinstance(value, str) else value
            )

        geom = f.create_group("geometry")
        geom.attrs["n_nodes"] = model.geometry.n_nodes
        geom.attrs["n_surfaces"] = model.geometry.n_surfaces
        geom.attrs["lattice_shape"] = np.asarray(model.geometry.shape)
        geom.create_dataset("volume", data=model.geometry.volumes)
        geom.create_dataset("composition", data=model.geometry.compositions)
        geom.create_dataset("lattice_to_node", data=model.geometry.lattice_to_node)

        results = f.create_group("results")
        results.attrs["n_groups"] = model.library.n_groups
        results.create_dataset("flux", data=np.asarray(result.flux))
        results.create_dataset("power", data=np.asarray(result.power))
        results.create_dataset("radial_power", data=result.radial_power())
        results.create_dataset("axial_power", data=result.axial_power())
        results.attrs["f_q"] = result.f_q
        results.attrs["f_dh"] = result.f_dh

        f.create_dataset("iteration_history", data=result.history)
    return path


class StatePoint:
    """Reader for an OpenNDM statepoint, mirroring ``openmc.StatePoint``.

    Use it as a context manager, or call :meth:`close` when done. Every
    property reads from the open file, so none of them outlives the close.

    Parameters
    ----------
    path : path-like
        A statepoint written by :func:`write_statepoint`. Held open for
        reading until :meth:`close`.

    Raises
    ------
    InputError
        If the file is not an OpenNDM statepoint, or carries a
        ``format_version`` this build does not read.

    Examples
    --------
    >>> with StatePoint("statepoint.h5") as sp:      # doctest: +SKIP
    ...     print(sp.k_eff, sp.power.shape)
    """

    def __init__(self, path: os.PathLike | str) -> None:
        import h5py

        self._path = Path(path)
        self._f = h5py.File(self._path, "r")
        filetype = self._f.attrs.get("filetype", b"")
        if isinstance(filetype, bytes):
            filetype = filetype.decode()
        if filetype != _FILETYPE:
            self._f.close()
            raise InputError(
                f"{path} is not an OpenNDM statepoint (filetype={filetype!r})"
            )
        version = int(self._f.attrs.get("format_version", 0))
        if version != STATEPOINT_FORMAT_VERSION:
            self._f.close()
            raise InputError(
                f"{path}: statepoint format version {version} is not supported "
                f"(this build reads version {STATEPOINT_FORMAT_VERSION})"
            )

    @property
    def k_eff(self) -> float:
        """Multiplication factor of the recorded solve, dimensionless."""
        return float(self._f.attrs["k_eff"])

    @property
    def kernel(self) -> str:
        """Nodal kernel that produced the file: ``sanm``, ``nem`` or ``fdm``."""
        return self._f.attrs["kernel"].decode()

    @property
    def mode(self) -> str:
        """Calculation mode: ``forward``, ``adjoint`` or ``fixed_source``."""
        return self._f.attrs["mode"].decode()

    @property
    def converged(self) -> bool:
        """Whether the recorded solve met its outer convergence criteria."""
        return bool(self._f.attrs["converged"])

    @property
    def version(self) -> str:
        """OpenNDM version that wrote the file."""
        return self._f.attrs["version"].decode()

    @property
    def date_and_time(self) -> str:
        """ISO 8601 UTC timestamp of the write."""
        return self._f.attrs["date_and_time"].decode()

    @property
    def flux(self) -> np.ndarray:
        """Scalar flux, shape ``(n_nodes, n_groups)``.

        Carries the solver's normalisation, which makes the volume-averaged
        flux summed over groups 1, so the values are relative rather than in
        cm^-2 s^-1. A copy read from the file on every access.
        """
        return self._f["results/flux"][()]

    @property
    def power(self) -> np.ndarray:
        """Relative node power, shape ``(n_nodes,)``.

        Normalised to a mean of 1 over the powered nodes. A copy read from
        the file on every access.
        """
        return self._f["results/power"][()]

    @property
    def radial_power(self) -> np.ndarray:
        """Volume-weighted radial power map, shape ``(ny, nx)``.

        Normalised to a mean of 1 over the columns that carry power. A copy
        read from the file on every access.
        """
        return self._f["results/radial_power"][()]

    @property
    def axial_power(self) -> np.ndarray:
        """Volume-weighted axial power profile, shape ``(nz,)``.

        A copy read from the file on every access.
        """
        return self._f["results/axial_power"][()]

    @property
    def f_q(self) -> float:
        """Total peaking factor: peak node power over the core average."""
        return float(self._f["results"].attrs["f_q"])

    @property
    def f_dh(self) -> float:
        """Radial enthalpy-rise peaking factor: peak radial power."""
        return float(self._f["results"].attrs["f_dh"])

    @property
    def history(self) -> np.ndarray:
        """Outer iteration history, shape ``(n_outers,)``.

        Structured array with fields ``outer``, ``k_eff``, ``k_change``,
        ``source_change`` and ``inner_iterations``. The two iteration counts
        are integers, the three convergence values dimensionless floats. A
        copy read from the file on every access.
        """
        return self._f["iteration_history"][()]

    @property
    def volumes(self) -> np.ndarray:
        """Node volumes in cm^3, shape ``(n_nodes,)``.

        A copy read from the file on every access.
        """
        return self._f["geometry/volume"][()]

    @property
    def lattice_shape(self) -> tuple[int, int, int]:
        """Shape ``(nz, ny, nx)`` of the originating lattice."""
        return tuple(int(v) for v in self._f["geometry"].attrs["lattice_shape"])

    def close(self) -> None:
        """Close the underlying HDF5 file.

        Every array property reads from it, so they raise once it is closed.
        """
        self._f.close()

    def __enter__(self) -> StatePoint:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<StatePoint {self._path.name} k_eff={self.k_eff:.6f}>"
