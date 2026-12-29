"""The coupling corrections re-solved inside a time step (FR-KIN-2)."""

from __future__ import annotations

import numpy as np
import pytest

import openndm

FUEL = {
    "D": [1.5, 0.4],
    "nu_fission": [0.0, 0.135],
    "kappa_fission": [0.0, 0.135],
    "chi": [1.0, 0.0],
    "scatter": [[0.0, 0.02], [0.0, 0.0]],
    "inv_velocity": [1.0 / 1.25e7, 1.0 / 2.5e5],
}

FACES = {
    "x_min": "reflective",
    "x_max": "vacuum",
    "y_min": "reflective",
    "y_max": "vacuum",
    "z_min": "reflective",
    "z_max": "reflective",
}


def core_with_a_movable_absorber(subdivide=1, kernel="sanm"):
    """A solved 5x5 core whose composition 2 is one rodded assembly."""
    library = openndm.XSLibrary(2, 3)
    for index, thermal_absorption in enumerate((0.085, 0.13, 0.13)):
        library.set_composition(index, absorption=[0.01, thermal_absorption], **FUEL)
    library.set_delayed([0.0065], [0.08])
    library.finalize()
    core = np.zeros((1, 5, 5), dtype=int)
    core[0, 0, 0] = 1
    core[0, 3, 3] = 2
    geometry = openndm.Geometry.from_lattice(
        core, pitch=20.0, subdivide=(subdivide, subdivide, 1), boundaries=FACES
    )
    settings = openndm.Settings(
        kernel=kernel,
        verbosity=0,
        k_tolerance=1.0e-11,
        fission_source_tolerance=1.0e-10,
        inner_tolerance=1.0e-9,
        max_outer=3000,
    )
    model = openndm.Model(geometry, library, settings)
    model.solve()
    return model


def power_after_the_absorber_weakens(subdivide, **settings):
    """Relative power 10 ms after the absorber in one assembly drops."""
    model = core_with_a_movable_absorber(subdivide)
    transient = model.start_transient(
        max_step_iterations=50000, step_tolerance=1.0e-10, **settings
    )
    initial = transient.step(1.0e-12).total_power
    model.library.set_composition(2, absorption=[0.01, 0.12], **FUEL)
    model.library.finalize()
    step = transient.step(0.01)
    assert step.converged
    return step.total_power / initial


@pytest.mark.parametrize("kernel", ["sanm", "nem"])
@pytest.mark.parametrize("theta", [0.5, 1.0])
def test_a_null_transient_stays_null_with_the_update_on(kernel, theta):
    model = core_with_a_movable_absorber(kernel=kernel)
    transient = model.start_transient(
        theta=theta, transient_nodal_update=True, max_step_iterations=5000
    )
    initial = transient.step(1.0e-12).total_power
    for _ in range(5):
        step = transient.step(0.1)
        assert step.converged
    assert step.total_power / initial == pytest.approx(1.0, abs=1.0e-7)


def test_the_update_removes_most_of_the_coarse_mesh_transient_error():
    reference = power_after_the_absorber_weakens(4, transient_nodal_update=True)
    updated = power_after_the_absorber_weakens(1, transient_nodal_update=True)
    frozen = power_after_the_absorber_weakens(1)
    assert abs(updated - reference) < 0.2 * abs(frozen - reference)


def test_the_update_interval_does_not_move_the_answer():
    every = power_after_the_absorber_weakens(1, transient_nodal_update=True)
    sparse = power_after_the_absorber_weakens(
        1, transient_nodal_update=True, nodal_update_interval=20
    )
    assert sparse == pytest.approx(every, abs=1.0e-7)


def test_the_coupling_coefficients_are_shaped_by_surface_and_group():
    model = core_with_a_movable_absorber()
    dtilde, dhat = model.coupling_coefficients()
    assert dtilde.shape == dhat.shape == model.surface_currents().shape
    assert np.all(np.abs(dhat) <= model.settings.dhat_limit * dtilde + 1.0e-15)
