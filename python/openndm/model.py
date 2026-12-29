"""The top level model object and the calculation modes (FR-MODE, FR-OPT)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from . import _core
from .channel import absolute_power
from .exceptions import ConvergenceError, InputError
from .geometry import Geometry
from .settings import Settings
from .thermal import (
    CouplingStep,
    PicardCoupling,
    ThermalSolver,
    TransientThermalSolver,
)
from .xslib import XSLibrary

if TYPE_CHECKING:
    from .rods import RodSchedule

__all__ = [
    "BoronSearchResult",
    "CoupledResult",
    "CoupledTransient",
    "CoupledTransientStep",
    "Model",
    "Result",
    "Transient",
    "TransientStep",
]

_SECANT_SEED_STEP_PPM = 100.0
"""Offset from the initial guess to the second point of the secant, in ppm."""


class Result:
    """Results of one solve.

    Arrays are zero-copy views onto the C++ buffers where possible
    (FR-OPT-5); they stay valid as long as this object does.
    """

    def __init__(
        self, raw: _core.Result, geometry: Geometry, library: XSLibrary
    ) -> None:
        self._raw = raw
        self._geom = geometry
        self._lib = library

    @property
    def k_eff(self) -> float:
        """Eigenvalue, dimensionless; zero from a fixed-source solve."""
        return self._raw.k_eff

    @property
    def converged(self) -> bool:
        """Whether the outer iteration met its tolerance before ``max_outer``."""
        return self._raw.converged

    @property
    def outer_iterations(self) -> int:
        """Outer iterations taken."""
        return self._raw.outer_iterations

    @property
    def runtime(self) -> float:
        """Wall-clock time of the solve, in seconds."""
        return self._raw.runtime_seconds

    @property
    def kernel(self) -> str:
        """Name of the kernel that ran."""
        return self._raw.kernel

    @property
    def flux(self) -> np.ndarray:
        """Scalar flux, shape ``(n_nodes, n_groups)``, a view."""
        return self._raw.flux

    @property
    def power(self) -> np.ndarray:
        """Relative node power density, shape ``(n_nodes,)``, a view.

        Normalised to a volume-weighted mean of 1 over the nodes that produce
        power, so it is the ratio to the core average on any mesh.
        """
        return self._raw.power

    @property
    def history(self) -> np.ndarray:
        """Outer iteration history as a structured array, a copy (FR-OUT-7).

        Fields are ``outer``, ``k_eff``, ``k_change``, ``source_change`` and
        ``inner_iterations``.
        """
        records = self._raw.history
        out = np.zeros(
            len(records),
            dtype=[
                ("outer", "i4"),
                ("k_eff", "f8"),
                ("k_change", "f8"),
                ("source_change", "f8"),
                ("inner_iterations", "i4"),
            ],
        )
        for i, r in enumerate(records):
            out[i] = (
                r.outer,
                r.k_eff,
                r.k_change,
                r.source_change,
                r.inner_iterations,
            )
        return out

    def power_lattice(self) -> np.ndarray:
        """Scatter the node power back onto the lattice.

        Returns
        -------
        ndarray, shape (nz, ny, nx)
            Relative node power density, a copy, carrying the normalisation of
            :attr:`power`. Positions with no active node hold ``nan``.
        """
        return self._geom.expand(self.power)

    def radial_power(self) -> np.ndarray:
        """Collapse the node power onto the radial plane (FR-OUT-3).

        Returns
        -------
        ndarray, shape (ny, nx)
            Volume-weighted power per column, a copy, dimensionless and
            normalised to a volume-weighted mean of 1 over the columns that
            carry power. Columns without power hold 0.
        """
        p = self._geom.expand(self.power, fill=0.0)
        v = self._geom.expand(self._geom.volumes, fill=0.0)
        radial = np.einsum("kji,kji->ji", p, v)
        column_volume = v.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            radial = np.where(
                column_volume > 0,
                radial / np.where(column_volume > 0, column_volume, 1),
                0.0,
            )
        active = radial > 0
        if active.any():
            radial = radial / np.average(
                radial[active], weights=column_volume[active]
            )
        return radial

    def axial_power(self) -> np.ndarray:
        """Collapse the node power onto the axial mesh (FR-OUT-3).

        Returns
        -------
        ndarray, shape (nz,)
            Volume-weighted power per plane, a copy, dimensionless and
            normalised to a volume-weighted mean of 1 over the planes that
            carry power. Planes without power hold 0.
        """
        p = self._geom.expand(self.power, fill=0.0)
        v = self._geom.expand(self._geom.volumes, fill=0.0)
        axial = np.einsum("kji,kji->k", p, v)
        volume = v.sum(axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            axial = np.where(volume > 0, axial / np.where(volume > 0, volume, 1), 0.0)
        active = axial > 0
        if active.any():
            axial = axial / np.average(axial[active], weights=volume[active])
        return axial

    @property
    def f_q(self) -> float:
        """Total peaking factor: peak node power density over the core average."""
        p = self.power
        return float(p.max()) if p.size else 0.0

    @property
    def f_dh(self) -> float:
        """Radial enthalpy-rise peaking factor: peak radial power."""
        radial = self.radial_power()
        return float(radial.max()) if radial.size else 0.0

    def __repr__(self) -> str:
        return (
            f"<Result k_eff={self.k_eff:.6f} kernel={self.kernel!r} "
            f"outers={self.outer_iterations} F_q={self.f_q:.3f}>"
        )


class BoronSearchResult:
    """Outcome of a critical boron search (FR-MODE-4).

    Attributes
    ----------
    boron : float
        Boron concentration that met the target eigenvalue, in ppm.
    result : Result
        The solve at that concentration.
    iterations : int
        Evaluations performed, each one a solve.
    history : list of tuple of (float, float)
        Every ``(ppm, k_eff)`` pair the search evaluated, in order.
    """

    def __init__(
        self,
        boron: float,
        result: Result,
        iterations: int,
        history: list[tuple[float, float]],
    ) -> None:
        self.boron = boron
        self.result = result
        self.iterations = iterations
        self.history = history

    @property
    def k_eff(self) -> float:
        """Eigenvalue at the converged concentration."""
        return self.result.k_eff

    def __repr__(self) -> str:
        return (
            f"<BoronSearchResult boron={self.boron:.1f} ppm "
            f"k_eff={self.k_eff:.6f} iterations={self.iterations}>"
        )


class CoupledResult:
    """Outcome of a coupled steady state (FR-MODE-6).

    Attributes
    ----------
    result : Result
        The final neutronics solve, the one whose power the reported
        temperatures are in equilibrium with.
    power : ndarray, shape (n_nodes,)
        Node power that solve produced, in W. Sums to the thermal power
        asked for.
    temperatures : dict of str to ndarray
        Per node, in K, as the thermal solver last reported them.
    densities : dict of str to ndarray
        Per node, in kg/m^3.
    iterations : int
        Picard iterations performed.
    power_change : float
        Relative power change at the last iteration, below the tolerance.
    history : list of CouplingStep
        One entry per iteration, carrying the eigenvalue of each.
    """

    def __init__(
        self,
        result: Result,
        power: np.ndarray,
        temperatures: dict[str, np.ndarray],
        densities: dict[str, np.ndarray],
        iterations: int,
        power_change: float,
        history: list[CouplingStep],
    ) -> None:
        self.result = result
        self.power = power
        self.temperatures = temperatures
        self.densities = densities
        self.iterations = iterations
        self.power_change = power_change
        self.history = history

    @property
    def k_eff(self) -> float:
        """Eigenvalue of the converged state."""
        return self.result.k_eff

    def __repr__(self) -> str:
        return (
            f"<CoupledResult k_eff={self.k_eff:.6f} "
            f"iterations={self.iterations} "
            f"power_change={self.power_change:.2e}>"
        )


@dataclass(frozen=True)
class TransientStep:
    """One completed time step (FR-KIN-6).

    Attributes
    ----------
    time : float
        Time at the end of the step, in s.
    dt : float
        Length of the step, in s.
    total_power : float
        Total fission power, in the units of the library's kappa-fission.
        Not renormalised.
    peak_power : float
        Largest single node power, in the units of ``total_power``.
    iterations : int
        Iterations over the implicit fission source within the step.
    inner_iterations : int
        BiCGSTAB iterations summed over the step.
    converged : bool
        Whether the step met its tolerance. Always true, since a step that
        does not raises.
    """

    time: float
    dt: float
    total_power: float
    peak_power: float
    iterations: int
    inner_iterations: int
    converged: bool

    def __repr__(self) -> str:
        return (
            f"<TransientStep t={self.time:.6g}s power={self.total_power:.6g} "
            f"iterations={self.iterations}>"
        )


class Transient:
    """A time-dependent solve in progress (FR-KIN-1, FR-KIN-2).

    Created by :meth:`Model.start_transient`. The model is advanced in place,
    so its flux is the transient flux from the first step onward.

    Cross sections, rod positions and geometry may be changed between steps;
    a change made before a step belongs to that step's interval. Re-finalize
    the library after writing a composition, as for any other mutation.
    """

    def __init__(
        self,
        model: Model,
        settings: Settings,
        rod_schedule: RodSchedule | None = None,
    ) -> None:
        self._model = model
        self._settings_ = settings
        self._rod_schedule = rod_schedule
        self._history: list[TransientStep] = []

    @property
    def time(self) -> float:
        """Seconds since the transient started."""
        return self._model._solver.transient_time

    @property
    def history(self) -> tuple[TransientStep, ...]:
        """Every step taken so far, oldest first (FR-KIN-6).

        One record per :meth:`step`, so the series grows with the transient.
        A step that raised is not in it.
        """
        return tuple(self._history)

    @property
    def precursors(self) -> np.ndarray:
        """Precursor concentrations, shape ``(n_nodes, n_precursors)``, a copy.

        In the normalisation of the fission source that produced them, so
        comparable with the flux rather than absolute.
        """
        return self._model._solver.precursors

    @property
    def flux(self) -> np.ndarray:
        """Current flux, shape ``(n_nodes, n_groups)``, matching `Result.flux`.

        A view onto the solver's own buffer, so it tracks the next step.
        """
        flux = np.asarray(self._model._solver.flux)
        return flux.reshape(self._model.geometry.n_nodes, self._model.library.n_groups)

    @property
    def fission_power(self) -> np.ndarray:
        r"""Fission power per node, shape ``(n_nodes,)``, a copy.

        :math:`\sum_g \kappa\Sigma_{f,g}\phi_g V` for the current flux, in
        the units of the library's kappa-fission, not renormalised. It sums
        to :attr:`TransientStep.total_power`.
        """
        return self._model._solver.node_fission_power()

    def step(
        self,
        dt: float,
        settings: Settings | None = None,
        **overrides: object,
    ) -> TransientStep:
        """Advance the transient by one step.

        Parameters
        ----------
        dt : float
            Length of the step, in s.
        settings : Settings, optional
            Overrides the settings :meth:`Model.start_transient` resolved,
            for this step only.
        **overrides
            Individual settings overridden for this step, e.g.
            ``step(1e-3, theta=1.0)``.

        Returns
        -------
        TransientStep
            Power and iteration counts at the end of the step.

        Raises
        ------
        InputError
            If the library has been modified since it was finalized.
        ConvergenceError
            If the step does not meet ``step_tolerance`` within
            ``max_step_iterations``. The transient stays at the start of the
            step, so it can be taken again with other settings.
        """
        self._model._require_finalized()
        resolved = (
            self._settings_
            if settings is None and not overrides
            else self._model._settings(settings, overrides)
        )
        if self._rod_schedule is not None:
            self._rod_schedule.place(self.time, float(dt), self.flux)
        record = self._model._solver.step(float(dt), resolved._s)
        completed = TransientStep(
            time=record.time,
            dt=record.dt,
            total_power=record.total_power,
            peak_power=record.peak_power,
            iterations=record.iterations,
            inner_iterations=record.inner_iterations,
            converged=record.converged,
        )
        self._history.append(completed)
        return completed

    def __repr__(self) -> str:
        return f"<Transient t={self.time:.6g}s>"


@dataclass(frozen=True)
class CoupledTransientStep:
    """One completed step of a transient with feedback (FR-MODE-7).

    Attributes
    ----------
    neutronics : TransientStep
        The neutronic step, in the library's power units.
    power : float
        Total power at the end of the step, W.
    peak_node_power : float
        Largest node power at the end of the step, W.
    peak_temperatures : Mapping[str, float]
        Largest temperature at the end of the step, K, under the name the
        thermal solver gives each field.
    mean_temperatures : Mapping[str, float]
        Mean temperature over the thermal solver's own nodes, K, unweighted,
        under the same names.
    """

    neutronics: TransientStep
    power: float
    peak_node_power: float
    peak_temperatures: Mapping[str, float]
    mean_temperatures: Mapping[str, float]

    @property
    def time(self) -> float:
        """Time at the end of the step, s."""
        return self.neutronics.time

    def __repr__(self) -> str:
        return f"<CoupledTransientStep t={self.time:.6g}s power={self.power:.6g} W>"


class CoupledTransient:
    """A time-dependent solve with thermal feedback in progress (FR-MODE-7).

    Created by :meth:`Model.start_coupled_transient`. Each step advances the
    neutronics on the cross sections the thermal state at the start of the
    step implies, then advances the thermal solver on the power at the end
    of it, then hands the new thermal state to ``apply_state``. The feedback
    is therefore lagged by one step, which is first order in the step
    length. See ``docs/theory.md`` §14.
    """

    def __init__(
        self,
        transient: Transient,
        thermal: TransientThermalSolver,
        apply_state: Callable[[dict, dict], None],
        watts_per_unit: float,
    ) -> None:
        self._transient = transient
        self._thermal = thermal
        self._apply_state = apply_state
        self._watts_per_unit = watts_per_unit
        self._node_power = transient.fission_power * watts_per_unit
        self._history: list[CoupledTransientStep] = []

    @property
    def time(self) -> float:
        """Seconds since the transient started."""
        return self._transient.time

    @property
    def history(self) -> tuple[CoupledTransientStep, ...]:
        """Every step taken so far, oldest first (FR-KIN-6).

        One record per :meth:`step`, so the series grows with the transient.
        A step that raised is not in it. The neutronic series alone is
        :attr:`Transient.history` on :attr:`transient`.
        """
        return tuple(self._history)

    @property
    def transient(self) -> Transient:
        """The neutronic transient this drives."""
        return self._transient

    @property
    def thermal(self) -> TransientThermalSolver:
        """The thermal solver this drives."""
        return self._thermal

    @property
    def node_power(self) -> np.ndarray:
        """Power per node at the end of the last step, W, shape ``(n_nodes,)``.

        A copy.
        """
        return self._node_power.copy()

    def step(
        self,
        dt: float,
        settings: Settings | None = None,
        **overrides: object,
    ) -> CoupledTransientStep:
        """Advance the neutronics and the thermal state by one step.

        Parameters
        ----------
        dt : float
            Length of the step, s.
        settings : Settings, optional
            Overrides the transient's settings for this step only.
        **overrides
            Individual settings overridden for this step.

        Returns
        -------
        CoupledTransientStep
            The neutronic step and the power in W at its end.

        Raises
        ------
        InputError
            If ``apply_state`` left the library unfinalized, or on what
            :meth:`Transient.step` and the thermal solver refuse.
        ConvergenceError
            If the neutronic step does not converge. Neither solver has
            advanced, so the step can be taken again.
        """
        record = self._transient.step(dt, settings, **overrides)
        self._node_power = self._transient.fission_power * self._watts_per_unit
        self._thermal.set_heat_source(self._node_power)
        self._thermal.advance(dt)
        temperatures = {
            name: np.array(value, dtype=float, copy=True)
            for name, value in self._thermal.get_temperatures().items()
        }
        densities = {
            name: np.array(value, dtype=float, copy=True)
            for name, value in self._thermal.get_densities().items()
        }
        self._apply_state(temperatures, densities)
        completed = CoupledTransientStep(
            neutronics=record,
            power=float(self._node_power.sum()),
            peak_node_power=float(self._node_power.max()),
            peak_temperatures={
                name: float(value.max()) for name, value in temperatures.items()
            },
            mean_temperatures={
                name: float(value.mean()) for name, value in temperatures.items()
            },
        )
        self._history.append(completed)
        return completed

    def __repr__(self) -> str:
        return f"<CoupledTransient t={self.time:.6g}s>"


class Model:
    """A geometry, a cross section library and the settings that solve them.

    The model owns a persistent solver, so a perturbed re-solve can reuse the
    converged flux and coupling coefficients rather than starting cold
    (FR-OPT-3). Nothing here touches the filesystem: build, solve, read
    results, mutate, re-solve is a pure in-memory loop (FR-OPT-1).

    Parameters
    ----------
    geometry : Geometry
        Node and surface mesh to solve on. Held by reference, so mutating it
        and calling :meth:`refresh` is the supported perturbation path.
    library : XSLibrary
        Must be finalized. A branch-parameterised library must be collapsed
        with :meth:`XSLibrary.interpolate` first. Held by reference as well.
    settings : Settings, optional
        Defaults applied to every solve. The defaults of :class:`Settings`
        if omitted.

    Raises
    ------
    InputError
        If the library is not finalized, or still carries more than one
        branch state.

    Examples
    --------
    >>> import numpy as np, openndm
    >>> lib = openndm.XSLibrary(1, 1)
    >>> lib.set_composition(0, D=[1.0], absorption=[0.08],
    ...                     nu_fission=[0.1], kappa_fission=[0.1], chi=[1.0],
    ...                     scatter=[[0.0]])
    >>> _ = lib.finalize()
    >>> geom = openndm.Geometry.from_lattice(
    ...     np.zeros((8, 8, 8), int), pitch=12.5,
    ...     boundaries=dict.fromkeys(
    ...         ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"],
    ...         "zero_flux"))
    >>> model = openndm.Model(geom, lib, openndm.Settings(verbosity=0))
    >>> round(model.solve().k_eff, 4)
    1.2054
    """

    def __init__(
        self,
        geometry: Geometry,
        library: XSLibrary,
        settings: Settings | None = None,
    ) -> None:
        if not library.finalized:
            raise InputError(
                "library must be finalized before use; call library.finalize()"
            )
        if library.n_states > 1:
            raise InputError(
                "a branch-parameterised library must be collapsed first; "
                "call library.interpolate(**state)"
            )
        self.geometry = geometry
        self.library = library
        self.settings = settings if settings is not None else Settings()
        self._solver = _core.Solver(geometry._g, library._lib)
        self._last_result: Result | None = None

    def solve(self, settings: Settings | None = None, **overrides: object) -> Result:
        """Run a static eigenvalue solve (FR-MODE-1, FR-MODE-2).

        Parameters
        ----------
        settings : Settings, optional
            Overrides the model's settings for this call only.
        **overrides
            Individual settings overridden for this call, e.g.
            ``model.solve(kernel='nem', warm_start=True)``.

        Returns
        -------
        Result

        Raises
        ------
        ConvergenceError
            If the outer iteration exhausts ``max_outer``. The exception
            carries the iteration count and the last residual.
        """
        self._require_finalized()
        self._last_result = Result(
            self._solver.solve(self._settings(settings, overrides)._s),
            self.geometry,
            self.library,
        )
        return self._last_result

    def solve_adjoint(self, **overrides: object) -> Result:
        """Adjoint static eigenvalue (FR-MODE-2).

        The adjoint reuses the nonlinear coupling coefficients from a forward
        solve, so a cold call runs the forward problem first.

        Parameters
        ----------
        **overrides
            Individual settings overridden for this call, as for
            :meth:`solve`.

        Returns
        -------
        Result
            Adjoint solve, whose ``flux`` is the adjoint flux.

        Raises
        ------
        ConvergenceError
            If the outer iteration exhausts ``max_outer``.
        """
        return self.solve(mode="adjoint", **overrides)

    def solve_fixed_source(self, source: ArrayLike, **overrides: object) -> Result:
        """Solve with a fixed external source, including subcritical multiplication.

        Parameters
        ----------
        source : array_like, shape (n_nodes, n_groups)
            External source density per node and group, in cm^-3 s^-1.
        **overrides
            Individual settings overridden for this call, as for
            :meth:`solve`.

        Returns
        -------
        Result
            Fixed-source solve. Its ``k_eff`` is zero, there being no
            eigenvalue to report.

        Raises
        ------
        InputError
            If ``source`` is not shaped ``(n_nodes, n_groups)``.
        ConvergenceError
            If the solve exhausts ``max_outer``.
        """
        arr = np.asarray(source, dtype=float)
        expected = (self.geometry.n_nodes, self.library.n_groups)
        if arr.shape != expected:
            raise InputError(f"source must have shape {expected}, got {arr.shape}")
        self._require_finalized()
        settings = self._settings(None, overrides)
        return Result(
            self._solver.solve_fixed_source(arr.ravel(order="C"), settings._s),
            self.geometry,
            self.library,
        )

    def search_boron(
        self,
        apply_boron: Callable[[XSLibrary, float], None],
        *,
        target_k: float = 1.0,
        guess: float = 800.0,
        bracket: tuple[float, float] = (0.0, 3000.0),
        tolerance: float = 1.0e-6,
        max_iterations: int = 20,
        evaluate_state: Callable[[], Result] | None = None,
        **overrides: object,
    ) -> BoronSearchResult:
        """Critical boron search (FR-MODE-4).

        Iterates the boron concentration to ``target_k`` using the secant
        method, falling back to bisection whenever a secant step leaves the
        bracket. ``apply_boron`` is called with the library and a candidate
        concentration and must mutate the library in place; this keeps the
        boron model in the caller's hands rather than hard-coding a
        correlation.

        Parameters
        ----------
        apply_boron : callable
            ``apply_boron(library, ppm)``, mutating and re-finalizing.
        target_k : float
            Eigenvalue to search for.
        guess : float
            Starting concentration in ppm.
        bracket : (float, float)
            Hard limits on the search, in ppm.
        tolerance : float, optional
            Absolute ``k_eff`` distance from ``target_k`` at which the search
            stops.
        max_iterations : int, optional
            Iteration cap for the search.
        evaluate_state : callable, optional
            ``evaluate_state()`` returning the :class:`Result` at the current
            boron, in place of a single static solve. This is what couples
            the search to thermal-hydraulic feedback: pass a closure running
            :meth:`solve_coupled` and each boron step is searched against a
            converged coupled state rather than an isolated one. It is
            called after ``apply_boron`` and is responsible for its own
            refresh.
        **overrides
            Individual settings overridden for every solve in the search, as
            for :meth:`solve`. Ignored when ``evaluate_state`` is given, which
            runs its own solves.

        Returns
        -------
        BoronSearchResult

        Raises
        ------
        ConvergenceError
            If ``max_iterations`` is reached without meeting ``tolerance``, or
            if two evaluations return the same eigenvalue.
        """
        lo, hi = bracket
        if not lo <= guess <= hi:
            raise InputError(f"guess {guess} is outside the bracket {bracket}")

        history = []

        def evaluate(ppm: float) -> tuple[float, Result]:
            apply_boron(self.library, ppm)
            if evaluate_state is None:
                self._solver.reset()
                result = self.solve(**overrides)
            else:
                result = evaluate_state()
            history.append((ppm, result.k_eff))
            return result.k_eff - target_k, result

        f0, r0 = evaluate(guess)
        if abs(f0) < tolerance:
            return BoronSearchResult(guess, r0, 1, history)

        k_is_above_target = f0 > 0
        toward_target = (
            _SECANT_SEED_STEP_PPM if k_is_above_target else -_SECANT_SEED_STEP_PPM
        )
        x0, x1 = guess, min(max(guess + toward_target, lo), hi)
        f1, r1 = evaluate(x1)

        for iteration in range(2, max_iterations + 1):
            if abs(f1) < tolerance:
                return BoronSearchResult(x1, r1, iteration, history)
            if f1 == f0:
                raise _stalled_search_error(
                    history, x0, x1, target_k, bracket, iteration, abs(f1)
                )
            x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
            if not lo <= x2 <= hi or not np.isfinite(x2):
                x2 = 0.5 * (lo + hi)
            x0, f0 = x1, f1
            x1 = x2
            f1, r1 = evaluate(x1)
            lo, hi = _tightened_bracket(lo, hi, x1, f0, f1)

        raise ConvergenceError(
            f"boron search did not reach k_eff = {target_k} in "
            f"{max_iterations} iterations",
            iterations=max_iterations,
            residual=abs(f1),
        )

    def solve_coupled(
        self,
        thermal: ThermalSolver,
        apply_state: Callable[[dict, dict], None],
        *,
        total_power: float,
        percent: float = 100.0,
        relaxation: float = 1.0,
        tolerance: float = 1.0e-5,
        max_iterations: int = 50,
        settings: Settings | None = None,
        **overrides: object,
    ) -> CoupledResult:
        """Steady state with thermal-hydraulic feedback (FR-MODE-6).

        Solve, hand the power to the thermal model, push what comes back into
        the cross sections, solve again, until the power stops moving. The
        feedback model stays in the caller's hands, the way
        :meth:`search_boron` keeps the boron model there: nothing here reads
        a temperature or knows what a branch axis is.

        Parameters
        ----------
        thermal : ThermalSolver
            Anything satisfying the protocol, built-in or external.
        apply_state : callable
            ``apply_state(temperatures, densities)``, given what the thermal
            solver produced, per node. It must write the new state into
            ``self.library`` **in place** and re-finalize, because the solver
            holds a reference to that library object rather than a copy. See
            :meth:`~openndm.XSLibrary.interpolate_by_composition` and its
            ``out`` argument, or
            :meth:`~openndm.CompositionMapping.average` for reducing a node
            field onto compositions.
        total_power : float
            Thermal power of the modelled geometry at full power, W. A
            quarter core carries a quarter of the core's power.
        percent : float, optional
            Percent of full power.
        relaxation : float, optional
            Under-relaxation on the power, in ``(0, 1]``.
        tolerance : float, optional
            Relative power change below which the loop stops.
        max_iterations : int, optional
            Picard iteration cap.
        settings : Settings, optional
            Overrides the model's settings for every solve in the loop.
        **overrides
            Individual settings overridden the same way.

        Returns
        -------
        CoupledResult

        Raises
        ------
        ConvergenceError
            If the power is still moving after ``max_iterations``, or if any
            neutronics solve fails to converge.
        InputError
            If ``apply_state`` leaves the library unfinalized, or replaces it
            rather than writing into it.

        Notes
        -----
        Every iteration calls :meth:`refresh`, which keeps the flux, so
        passing ``warm_start=True`` starts each solve from the previous
        iteration's.
        """
        latest: dict[str, Result] = {}
        library = self.library

        def power_source() -> np.ndarray:
            if self.library is not library:
                raise InputError(
                    "apply_state replaced the model's library; write into it "
                    "in place instead, so the solver keeps its reference"
                )
            self.refresh()
            result = self.solve(settings, **overrides)
            latest["result"] = result
            return absolute_power(
                result.power, self.geometry.volumes, total_power, percent
            )

        coupling = PicardCoupling(
            thermal,
            apply_state,
            relaxation=relaxation,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
        outcome = coupling.solve(
            power_source, k_eff_source=lambda: latest["result"].k_eff
        )
        result = latest["result"]
        return CoupledResult(
            result=result,
            power=absolute_power(
                result.power, self.geometry.volumes, total_power, percent
            ),
            temperatures=outcome.temperatures,
            densities=outcome.densities,
            iterations=outcome.iterations,
            power_change=outcome.history[-1].power_change,
            history=outcome.history,
        )

    def sweep(
        self,
        mutate: Callable[[Model, object], None],
        cases: Sequence,
        *,
        warm_start: bool = True,
        **overrides: object,
    ) -> list[Result]:
        """Solve a sequence of perturbed models in memory (FR-MODE-8).

        The geometry and the library are reused across cases, and by default
        each solve warm starts from the previous one.

        Parameters
        ----------
        mutate : callable
            ``mutate(model, case)``, applied before each solve.
        cases : sequence
            Opaque case descriptors handed to ``mutate``.
        warm_start : bool, optional
            Whether each solve after the first starts from the previous
            case's flux. The first is always cold.
        **overrides
            Individual settings overridden for every solve, as for
            :meth:`solve`.

        Returns
        -------
        list of Result
            One result per case, in the order given.

        Raises
        ------
        ConvergenceError
            From the first case that fails to converge. The results of the
            cases before it are lost with the exception.
        """
        results = []
        for i, case in enumerate(cases):
            mutate(self, case)
            self.refresh()
            results.append(self.solve(warm_start=warm_start and i > 0, **overrides))
        return results

    def surface_currents(self) -> np.ndarray:
        """Net current on every surface, shape ``(n_surfaces, n_groups)``.

        Positive along the surface normal, which runs from the surface's
        low-side node to its high-side node. To form the leakage out of a
        node, add ``+J * area`` for every surface where the node is on the low
        side and ``-J * area`` where it is on the high side; that works
        unchanged for a boundary surface, where only one side exists.

        Returns
        -------
        ndarray, shape (n_surfaces, n_groups)
            Net current per surface and group, a copy, in the normalisation
            of :attr:`Result.flux` rather than absolute.

        Raises
        ------
        InputError
            If no solve has completed.
        """
        return self._solver.surface_currents()

    def coupling_coefficients(self) -> tuple[np.ndarray, np.ndarray]:
        """Finite difference and corrected coupling of every surface.

        The ratio of the second to the first is what ``Settings.dhat_limit``
        bounds. Available after a solve that failed to converge.

        Returns
        -------
        dtilde, dhat : ndarray, shape (n_surfaces, n_groups)
            Current per unit flux, dimensionless. Copies.
        """
        return self._solver.coupling_coefficients()

    def neutron_balance(self) -> np.ndarray:
        r"""Residual of the node balance, shape ``(n_nodes, n_groups)``.

        For a converged solution every entry is zero to within the iteration
        tolerance:

        .. math::

            \sum_s \pm J_s A_s + \Sigma_{r,g} V \phi_g
                - \sum_{g' \neq g} \Sigma_{s,g' \to g} V \phi_{g'}
                - \frac{\chi_g}{k} \sum_{g'} \nu\Sigma_{f,g'} V \phi_{g'}
                = 0

        Residuals are normalised by the node's total reaction rate, so they
        are dimensionless and comparable between nodes. This is the standard
        internal consistency check for a nodal code: it fails on a wrong
        coupling coefficient, a mis-assembled scattering term or a boundary
        condition applied to the wrong face, none of which need move k_eff
        very far.

        The residual is bounded by whichever convergence criterion is looser,
        the inner linear solve or the outer iteration. At the library defaults
        expect around ``1e-5``, set by ``Settings.inner_tolerance``; tightening
        both that and ``fission_source_tolerance`` brings it to about
        ``1e-10``. Compare against those rather than against a fixed number.

        Returns
        -------
        ndarray, shape (n_nodes, n_groups)
            Normalised residual per node and group, a copy, dimensionless.

        Raises
        ------
        InputError
            If no solve has completed.
        """
        result = self._last_result
        if result is None:
            raise InputError("no solution available; call solve() first")

        geometry = self.geometry
        library = self.library
        n_groups = library.n_groups
        flux = np.asarray(result.flux).reshape(geometry.n_nodes, n_groups)
        volume = geometry.volumes
        compositions = geometry.compositions

        removal = library.array("removal")[compositions]
        nu_fission = library.array("nu_fission")[compositions]
        chi = library.array("chi")[compositions]
        scatter = library.array("scatter")[compositions]

        residual = removal * flux * volume[:, None]
        scattered_into_group = np.einsum("nij,ni->nj", scatter, flux)
        stayed_within_group = np.einsum("nii,ni->ni", scatter, flux)
        in_scatter = scattered_into_group - stayed_within_group
        residual -= in_scatter * volume[:, None]
        fission = np.einsum("ng,ng->n", nu_fission, flux)
        residual -= chi * (fission / result.k_eff)[:, None] * volume[:, None]

        currents = self.surface_currents()
        for index, surface in enumerate(geometry._g.surfaces):
            flow = currents[index] * surface.area
            if surface.lo >= 0:
                residual[surface.lo] += flow
            if surface.hi >= 0:
                residual[surface.hi] -= flow

        scale = removal * flux * volume[:, None]
        scale = np.maximum(np.abs(scale), np.abs(scale).max() * 1.0e-12)
        return residual / scale

    def start_transient(
        self,
        settings: Settings | None = None,
        *,
        rod_schedule: RodSchedule | None = None,
        **overrides: object,
    ) -> Transient:
        """Begin a time-dependent solve from the converged static solution.

        The static eigenvalue is generally not one, so the fission source is
        divided by it for the whole transient. That criticality normalisation
        is what makes a null transient null: without it a core at k = 1.03
        would ramp from the first step, and the ramp would look like physics.

        Precursors start at the equilibrium of the initial fission source.

        Parameters
        ----------
        settings : Settings, optional
            Overrides the model's settings for the transient.
        rod_schedule : RodSchedule, optional
            Moves its banks before every step.
        **overrides
            Individual settings overridden the same way, e.g.
            ``start_transient(theta=1.0)``.

        Returns
        -------
        Transient
            Driver with a :meth:`Transient.step` method. It resolves these
            settings once, so a later step takes them unless given its own.

        Raises
        ------
        InputError
            If the library has been modified since it was finalized, or a
            scheduled bank is not where its schedule starts.
        """
        self._require_finalized()
        if rod_schedule is not None:
            rod_schedule.require_start()
        resolved = self._settings(settings, overrides)
        self._solver.start_transient(resolved._s)
        return Transient(self, resolved, rod_schedule)

    def start_coupled_transient(
        self,
        thermal: TransientThermalSolver,
        apply_state: Callable[[dict, dict], None],
        *,
        total_power: float,
        percent: float = 100.0,
        settings: Settings | None = None,
        rod_schedule: RodSchedule | None = None,
        **overrides: object,
    ) -> CoupledTransient:
        """Begin a transient with thermal-hydraulic feedback (FR-MODE-7).

        Start from a converged coupled steady state, normally the one
        :meth:`solve_coupled` leaves: the library already reflects the
        thermal state ``thermal`` holds, and the current flux is the power
        distribution that state was computed for. The power scale is fixed
        here, so ``total_power`` is the power at the start.

        Parameters
        ----------
        thermal : TransientThermalSolver
            Thermal solver holding the initial state, such as a
            :class:`~openndm.ChannelModel` with transient conduction.
        apply_state : callable
            ``apply_state(temperatures, densities)``, as for
            :meth:`solve_coupled`: it writes the state into ``self.library``
            in place and re-finalizes.
        total_power : float
            Thermal power of the modelled geometry at full power, W.
        percent : float, optional
            Percent of full power at the start.
        settings : Settings, optional
            Overrides the model's settings for the transient.
        rod_schedule : RodSchedule, optional
            Moves its banks before every step.
        **overrides
            Individual settings overridden the same way.

        Returns
        -------
        CoupledTransient
            Driver with a :meth:`CoupledTransient.step` method.

        Raises
        ------
        InputError
            If ``thermal`` cannot be stepped in time, the power is not
            positive, or the library is unfinalized.
        """
        if not isinstance(thermal, TransientThermalSolver):
            raise InputError(
                "the thermal solver must provide advance(dt) to be stepped "
                "in time; see TransientThermalSolver"
            )
        if not total_power > 0.0 or not 0.0 < percent <= 100.0:
            raise InputError(
                f"a coupled transient starts from a positive power, got "
                f"{total_power} W at {percent}%"
            )
        transient = self.start_transient(
            settings, rod_schedule=rod_schedule, **overrides
        )
        initial = float(transient.fission_power.sum())
        if not initial > 0.0:
            raise InputError("the initial state produces no fission power")
        watts_per_unit = total_power * percent / 100.0 / initial
        return CoupledTransient(transient, thermal, apply_state, watts_per_unit)

    def refresh(self) -> None:
        """Re-read the geometry and library after mutating them in place.

        Call this after :meth:`swap_assemblies` or after changing cross
        sections, so the cached per-node data and coupling coefficients follow.
        The solver object survives, so buffers stay allocated.

        The converged flux and Dhat are kept, so a solve with
        ``warm_start=True`` starts from them (FR-OPT-3). A cold solve discards
        both and retraces the path a fresh model would take. A retained
        adjoint solution is dropped, since the forward Dhat it rests on
        belongs to the old model.

        Writing a composition marks the library unfinalized, because its
        removal cross sections are derived at finalize time. Re-finalize
        before calling this, or it raises rather than letting a solve run on
        stale data.

        Raises
        ------
        InputError
            If a transient is in progress. A step re-reads the cross
            sections, the compositions and the coupling on its own, so there
            is nothing to refresh between steps.
        """
        self._require_finalized()
        self._solver.refresh()

    def swap_assemblies(self, a: int | str, b: int | str) -> None:
        """Exchange the compositions of two radial positions (FR-OPT-7).

        Parameters
        ----------
        a, b : int or str
            Flat radial indices into the ``(ny, nx)`` lattice, or position
            labels from :attr:`Geometry.labels`; the whole axial column moves
            with the assembly.

        Raises
        ------
        InputError
            On an unknown label, or if either position is inactive on any
            plane. Nothing is swapped unless both columns are whole.
        """
        column_a = self._assembly_nodes(a)
        column_b = self._assembly_nodes(b)
        compositions = self.geometry.compositions
        for node_a, node_b in zip(column_a, column_b, strict=True):
            self.geometry.set_composition(node_a, int(compositions[node_b]))
            self.geometry.set_composition(node_b, int(compositions[node_a]))

    def set_composition(self, position: int | str, composition: int) -> None:
        """Reassign one radial position's composition (FR-OPT-7).

        Parameters
        ----------
        position : int or str
            Flat radial index into the ``(ny, nx)`` lattice, or a position
            label from :attr:`Geometry.labels`. The whole axial column takes
            the new composition.
        composition : int
            Composition index into the library.

        Raises
        ------
        InputError
            On an unknown label, or if the position is inactive on any plane.
        """
        for node in self._assembly_nodes(position):
            self.geometry.set_composition(node, int(composition))

    def set_rotation(self, position: int | str, quarter_turns: int) -> None:
        """Turn one radial position's assembly to an orientation (FR-OPT-7).

        Parameters
        ----------
        position : int or str
            Flat radial index into the ``(ny, nx)`` lattice, or a position
            label from :attr:`Geometry.labels`. The whole axial column turns.
        quarter_turns : int
            0 to 3, counter-clockwise about +z, absolute and not cumulative.
            Only the discontinuity factors turn with it.

        Raises
        ------
        InputError
            On an unknown label, a turn count outside 0 to 3, or if the
            position is inactive on any plane.
        """
        for node in self._assembly_nodes(position):
            self.geometry.set_rotation(node, int(quarter_turns))

    def rotate_assembly(self, position: int | str, quarter_turns: int = 1) -> None:
        """Turn one radial position's assembly further round (FR-OPT-7).

        Parameters
        ----------
        position : int or str
            Flat radial index into the ``(ny, nx)`` lattice, or a position
            label from :attr:`Geometry.labels`. The whole axial column turns.
        quarter_turns : int, optional
            Quarter turns counter-clockwise about +z to add to the
            orientation the position already has, taken modulo four, so a
            negative count turns it clockwise.

        Raises
        ------
        InputError
            On an unknown label, or if the position is inactive on any plane.
        """
        rotations = self.geometry.rotations
        for node in self._assembly_nodes(position):
            turned = (int(rotations[node]) + int(quarter_turns)) % 4
            self.geometry.set_rotation(node, turned)

    def _assembly_nodes(self, position: int | str) -> list[int]:
        """Node indices of one radial position, bottom plane first.

        Raises
        ------
        InputError
            If the position is inactive on any plane. A loading pattern moves
            a whole assembly, so a partial column is an input error rather
            than something to apply to the planes that do exist.
        """
        shape = self.geometry.shape
        row, column = divmod(self.geometry.position(position), shape[2])
        mapping = self.geometry.lattice_to_node.reshape(shape)
        nodes = [int(mapping[plane, row, column]) for plane in range(shape[0])]
        if any(node < 0 for node in nodes):
            label = str(self.geometry.labels[row, column])
            raise InputError(
                f"radial position {label!r} is inactive on some plane"
            )
        return nodes

    def _require_finalized(self) -> None:
        """Refuse to solve a library that has been mutated since finalizing.

        ``removal`` is derived from absorption and the scattering matrix at
        finalize time, and the kernels read it rather than recomputing it.
        Writing a composition afterwards marks the library unfinalized but
        leaves the cached removal in place, so solving anyway silently uses
        the *old* absorption while every accessor reports the new one.
        """
        if not self.library.finalized:
            raise InputError(
                "the library has been modified since it was finalized, so its "
                "removal cross sections are stale; call library.finalize() "
                "before solving"
            )

    def _settings(
        self, settings: Settings | None, overrides: dict[str, object]
    ) -> Settings:
        base = settings if settings is not None else self.settings
        if not overrides:
            return base
        merged = Settings()
        for name in dir(base._s):
            if name.startswith("_"):
                continue
            try:
                setattr(merged._s, name, getattr(base._s, name))
            except AttributeError:
                continue
        for key, value in overrides.items():
            setattr(merged, key, value)
        return merged

    def __repr__(self) -> str:
        return (
            f"<Model {self.geometry!r} {self.library!r} "
            f"kernel={self.settings.kernel!r}>"
        )


def _tightened_bracket(
    lo: float, hi: float, x: float, f_previous: float, f_current: float
) -> tuple[float, float]:
    """Narrow the search bracket onto the side the root is now known to be on.

    The secant method does not maintain a bracket of its own, so the bisection
    fallback it takes on a step outside the bracket is only valid while the
    bracket still straddles the root.
    """
    if f_current > 0:
        return (max(lo, x) if f_previous < 0 else lo), hi
    return lo, (min(hi, x) if f_previous > 0 else hi)


def _stalled_search_error(
    history: list[tuple[float, float]],
    x0: float,
    x1: float,
    target_k: float,
    bracket: tuple[float, float],
    iteration: int,
    residual: float,
) -> ConvergenceError:
    """Explain a secant step that two equal eigenvalues left undefined.

    The usual cause is not an insensitive model but an unreachable target: the
    search walks to a bracket edge, gets clamped, and evaluates the same
    concentration twice. Which of the three it is follows from the spread of
    the eigenvalues seen so far, and saying so is far more useful to the
    caller than reporting insensitivity.
    """
    observed = [k for _, k in history]
    low, high = min(observed), max(observed)
    if high - low < 1.0e-12:
        return ConvergenceError(
            f"k_eff did not respond to boron at all: it stayed at "
            f"{high:.6f} across {len(history)} concentrations "
            f"between {history[0][0]:.1f} and {history[-1][0]:.1f} "
            f"ppm. Check that apply_boron mutates the library it "
            f"is handed and re-finalizes it.",
            iterations=iteration,
            residual=residual,
        )
    if not low <= target_k <= high:
        return ConvergenceError(
            f"k_eff = {target_k} is not reachable within the "
            f"bracket {bracket} ppm: over {len(history)} "
            f"evaluations k_eff stayed between {low:.6f} and "
            f"{high:.6f}. Widen the bracket, or check that boron "
            f"moves k_eff in the direction you expect.",
            iterations=iteration,
            residual=residual,
        )
    return ConvergenceError(
        f"boron search stalled: k_eff did not change between "
        f"{x0:.1f} and {x1:.1f} ppm. Check that apply_boron "
        f"mutates the library it is handed and re-finalizes it.",
        iterations=iteration,
        residual=residual,
    )
