"""Statepoint writing and reading (FR-OUT-1, FR-OUT-2)."""

from __future__ import annotations

import numpy as np
import pytest

import openndm

ALL_REFLECTIVE = dict.fromkeys(
    ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"], "reflective"
)


def a_critical_box():
    """A critical leakage-free one-group box with delayed neutrons."""
    library = openndm.XSLibrary(1, 1)
    library.set_composition(
        0,
        D=[1.0],
        absorption=[0.1],
        nu_fission=[0.1],
        kappa_fission=[0.1],
        chi=[1.0],
        scatter=[[0.0]],
        inv_velocity=[1.0 / 2.2e5],
    )
    library.set_delayed([0.0065], [0.08])
    library.finalize()
    geometry = openndm.Geometry.from_lattice(
        np.zeros((1, 1, 1), dtype=int), pitch=20.0, boundaries=ALL_REFLECTIVE
    )
    return openndm.Model(geometry, library, openndm.Settings(verbosity=0))


class AdiabaticLump:
    """A thermal solver with no heat removal, over two unequal nodes."""

    def __init__(self):
        self.temperature = np.array([500.0, 600.0])
        self.power = 0.0

    def set_heat_source(self, q):
        self.power = float(np.sum(q))

    def solve(self):
        pass

    def advance(self, dt):
        self.temperature = self.temperature + self.power * dt

    def get_temperatures(self):
        return {"fuel_temperature": self.temperature.copy()}

    def get_densities(self):
        return {}


def test_statepoint_round_trip(tmp_path, iaea_model):
    result = iaea_model.solve()
    path = openndm.write_statepoint(
        tmp_path / "statepoint.h5",
        result,
        iaea_model,
        extra={"leakage_correction": "none"},
    )
    with openndm.StatePoint(path) as sp:
        assert sp.k_eff == pytest.approx(result.k_eff)
        assert sp.kernel == result.kernel
        assert sp.mode == "forward"
        assert sp.converged
        assert sp.version == openndm.__version__
        assert np.allclose(sp.flux, np.asarray(result.flux))
        assert np.allclose(sp.power, np.asarray(result.power))
        assert np.allclose(sp.radial_power, result.radial_power())
        assert np.allclose(sp.axial_power, result.axial_power())
        assert sp.f_q == pytest.approx(result.f_q)
        assert sp.lattice_shape == iaea_model.geometry.shape
        assert sp.history.shape[0] == result.outer_iterations


def test_statepoint_records_extra_metadata(tmp_path, iaea_model):
    """The leakage convention has to travel with the results.

    B1, P1 and a plain buckling-corrected D give measurably different group
    constants, so a cross-code comparison against a deck generated elsewhere
    is meaningless unless the file says which was used.
    """
    import h5py

    result = iaea_model.solve()
    path = openndm.write_statepoint(
        tmp_path / "sp.h5", result, iaea_model, extra={"leakage_correction": "b1"}
    )
    with h5py.File(path, "r") as f:
        assert f.attrs["leakage_correction"].decode() == "b1"


def test_reading_a_foreign_file_is_rejected(tmp_path):
    import h5py

    openmc_filetype = "statepoint"
    path = tmp_path / "not_ours.h5"
    with h5py.File(path, "w") as f:
        f.attrs["filetype"] = np.bytes_(openmc_filetype)
    with pytest.raises(openndm.InputError, match="not an OpenNDM statepoint"):
        openndm.StatePoint(path)


def test_unknown_statepoint_version_is_rejected(tmp_path, iaea_model):
    import h5py

    result = iaea_model.solve()
    path = openndm.write_statepoint(tmp_path / "sp.h5", result, iaea_model)
    with h5py.File(path, "a") as f:
        f.attrs["format_version"] = 99
    with pytest.raises(openndm.InputError, match="format version 99"):
        openndm.StatePoint(path)


def test_a_transient_series_round_trips(tmp_path):
    model = a_critical_box()
    result = model.solve()
    transient = model.start_transient()
    for _ in range(3):
        transient.step(0.01)

    path = openndm.write_statepoint(
        tmp_path / "sp.h5", result, model, transient=transient
    )
    with openndm.StatePoint(path) as sp:
        assert sp.has_transient
        steps = sp.transient_steps
        assert steps.shape == (len(transient.history),)
        assert np.allclose(steps["time"], [r.time for r in transient.history])
        assert np.allclose(steps["dt"], 0.01)
        assert np.allclose(
            steps["total_power"], [r.total_power for r in transient.history]
        )
        assert np.allclose(
            steps["peak_power"], [r.peak_power for r in transient.history]
        )
        assert steps["converged"].all()
        assert sp.peak_temperatures == {}


def test_a_coupled_series_carries_power_and_temperatures(tmp_path):
    model = a_critical_box()
    result = model.solve()
    lump = AdiabaticLump()
    coupled = model.start_coupled_transient(
        lump, lambda temperatures, densities: None, total_power=1.0
    )
    for _ in range(2):
        coupled.step(0.01)

    path = openndm.write_statepoint(
        tmp_path / "sp.h5", result, model, transient=coupled
    )
    with openndm.StatePoint(path) as sp:
        steps = sp.transient_steps
        assert np.allclose(steps["power"], [r.power for r in coupled.history])
        assert np.allclose(
            steps["peak_node_power"], [r.peak_node_power for r in coupled.history]
        )
        assert np.allclose(
            steps["time"], [r.neutronics.time for r in coupled.history]
        )
        peak = sp.peak_temperatures["fuel_temperature"]
        mean = sp.mean_temperatures["fuel_temperature"]
        assert np.allclose(
            peak, [r.peak_temperatures["fuel_temperature"] for r in coupled.history]
        )
        assert np.allclose(
            mean, [r.mean_temperatures["fuel_temperature"] for r in coupled.history]
        )
        assert np.all(peak > mean)


def test_a_statepoint_without_a_transient_says_so(tmp_path, iaea_model):
    result = iaea_model.solve()
    path = openndm.write_statepoint(tmp_path / "sp.h5", result, iaea_model)
    with openndm.StatePoint(path) as sp:
        assert not sp.has_transient
        assert sp.peak_temperatures == {}
        assert sp.mean_temperatures == {}
        with pytest.raises(openndm.InputError, match="no transient series"):
            _ = sp.transient_steps
