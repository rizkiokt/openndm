"""The sensitivity study drivers: meshes, peaks, coolant mass and the colorset."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import openndm

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
RECORDS = BENCHMARKS / "results"
FLOW_AREA = 0.02
MASS_FLOW = 80.0


def _load(folder, script):
    """Import a driver by path, since several share the name ``run.py``."""
    path = BENCHMARKS / folder / f"{script}.py"
    spec = importlib.util.spec_from_file_location(f"{folder}_{script}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mms = _load("analytic", "mms")
study = _load("neacrp", "study")
worths = _load("neacrp", "worth_study")
colorset = _load("openmc_colorset", "run")
slab = _load("openmc_slab", "run")
sys.modules["run"] = colorset
core = _load("openmc_colorset", "core")
del sys.modules["run"]


@pytest.mark.parametrize("case", ["A2", "B2", "C2"])
@pytest.mark.parametrize("split", [1, 2, 4])
def test_the_even_mesh_splits_every_deck_layer_equally(case, split):
    deck_planes = study.axial_planes(case, "base", 1)
    planes = study.axial_planes(case, "even", split)
    assert planes[::split] == pytest.approx(deck_planes)
    widths = np.diff(planes).reshape(-1, split)
    assert widths == pytest.approx(np.repeat(widths[:, :1], split, axis=1))


def test_the_inserted_mesh_is_the_even_mesh_plus_the_rod_tips():
    even = study.axial_planes("B2", "even", 4)
    inserted = study.axial_planes("B2", "inserted", 4)
    added = np.setdiff1d(inserted, even)
    tips = [tip for tip in study.rod_tips("B2") if tip < even[-1]]
    assert added == pytest.approx(tips)


def test_the_step_schedule_reaches_the_end_and_refines_both_stages():
    fine, coarse = study.step_schedule(refine=4.0, burst=0.5, end=5.0)
    assert fine == pytest.approx((0.0, 0.5, 0.00125, 400))
    assert coarse == pytest.approx((0.5, 5.0, 0.0125, 360))


def test_the_early_peak_ignores_a_rise_on_the_first_long_step():
    history = [[0.0, 1.0], [0.1, 1.065], [0.2, 1.064], [0.25, 1.066]]
    peaks = study.transient_peaks(history, burst=0.2)
    assert (peaks["peak_power"], peaks["peak_time_s"]) == (1.066, 0.25)
    assert (peaks["early_peak_power"], peaks["early_peak_time_s"]) == (1.065, 0.1)


def test_a_committed_history_keeps_its_recorded_global_peak():
    record = json.loads((RECORDS / "b3_B2_graded66.json").read_text())
    updated = record["transients"][1]
    peaks = study.transient_peaks(updated["history"], burst=0.2)
    assert peaks["peak_power"] == updated["peak_power"]
    assert peaks["peak_time_s"] == updated["peak_time_s"]
    assert peaks["early_peak_time_s"] == pytest.approx(0.105)
    assert peaks["early_peak_power"] < peaks["peak_power"]


@pytest.fixture
def inventory():
    """Two heated columns, the second twice as wide, beside a reflector."""
    geometry = openndm.Geometry.from_lattice(
        np.array([[[0, 0, 1]], [[1, 1, 1]]]),
        pitch=20.0,
        dx=[10.0, 20.0, 20.0],
        dz=[50.0, 100.0],
    )
    fuelled = np.asarray(geometry.compositions) == 0
    return study.CoolantInventory(geometry, fuelled, FLOW_AREA, MASS_FLOW)


def test_the_inventory_counts_only_the_heated_channels(inventory):
    masses = inventory.masses(np.full(6, 700.0))
    assert masses == pytest.approx([700.0 * FLOW_AREA * 1.5] * 2)


def test_a_thinning_coolant_expels_the_mass_it_loses(inventory):
    before = inventory.masses(np.full(6, 700.0))
    after = inventory.masses(np.full(6, 693.0))
    dt = 0.005
    lost = 7.0 * FLOW_AREA * 1.5
    expelled = inventory.expelled_flow(before, after, dt)
    assert expelled * MASS_FLOW * dt == pytest.approx([lost, lost])


def test_the_core_mean_weights_channels_by_area(inventory):
    assert inventory.core_mean(np.array([3.0, 0.0])) == pytest.approx(1.0)


def _heated_column(model, layers=4):
    """One uniformly heated channel, 100 cm tall."""
    geometry = openndm.Geometry.from_lattice(
        np.zeros((layers, 1, 1), dtype=int), pitch=(20.0, 20.0, 100.0 / layers)
    )
    pins = openndm.PinGeometry(4.1195e-3, 6.8e-5, 5.71e-4, 1.2655e-2, 264, 25)
    channel = model(
        geometry,
        pins,
        mass_flow=MASS_FLOW,
        inlet_temperature=560.0,
        water=openndm.ConstantWater(specific_heat=5000.0),
        conduction=openndm.PinConduction(
            pins,
            fuel_conductivity=openndm.neacrp_fuel_conductivity,
            clad_conductivity=openndm.neacrp_clad_conductivity,
            gap_conductance=1.0e4,
            film_coefficient=3.0e4,
            fuel_density=10000.0,
            clad_density=6600.0,
            fuel_heat_capacity=lambda t: np.full_like(t, 300.0),
            clad_heat_capacity=lambda t: np.full_like(t, 300.0),
        ),
        direct_heating=1.0,
    )
    channel.set_heat_source(np.full(layers, 4.0e6 / layers))
    return channel


def test_an_upwind_layer_holds_its_outlet_enthalpy():
    upwind = _heated_column(study.UpwindChannel)
    centred = _heated_column(openndm.ChannelModel)
    upwind.solve()
    centred.solve()
    rise = 4.0e6 / MASS_FLOW
    inlet = upwind.outlet_enthalpy[0] - rise
    assert upwind.outlet_enthalpy == pytest.approx(centred.outlet_enthalpy)
    assert upwind.enthalpy - inlet == pytest.approx(rise * np.arange(1, 5) / 4)
    assert centred.enthalpy - inlet == pytest.approx(rise * (np.arange(4) + 0.5) / 4)


def test_an_upwind_step_conserves_energy():
    channel = _heated_column(study.UpwindChannel)
    before = channel.enthalpy
    mass = channel.get_densities()["moderator_density"] * channel.pins.flow_area * 0.25
    inlet = channel.outlet_enthalpy[0]
    dt = 0.05
    channel.advance(dt)
    stored = mass @ (channel.enthalpy - before)
    removed = MASS_FLOW * dt * (channel.outlet_enthalpy[0] - inlet)
    from_pins = 264 * 0.25 * dt * channel.pin_state.surface_heat_rate.sum()
    assert stored > 0.0
    assert stored + removed == pytest.approx(4.0e6 * dt + from_pins, rel=1.0e-9)


def test_peaking_factors_weight_nodes_by_volume_and_skip_the_reflector():
    density = np.array([1.0, 3.0, 2.0, 0.0])
    volumes = np.array([2.0, 1.0, 1.0, 5.0])
    fuelled = np.array([True, True, True, False])
    region = np.array([0, 0, 1, 1])
    peak = study.peaking_factor(density, volumes, fuelled, region)
    assert peak == pytest.approx(2.0 / (7.0 / 4.0))


@pytest.fixture(scope="module")
def zero_power_core():
    """A1 at the committed critical boron, solved without feedback.

    The study core rewrites the deck's mesh, which other tests read.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study.deck, "QUARTER_GEOMETRY", study.deck.QUARTER_GEOMETRY)
        core = study.Core(study.Options("A1"))
        core.ppm = 564.9904962466301
        yield core, core.frozen()


def test_the_study_core_keeps_the_committed_zero_power_state(zero_power_core):
    core, result = zero_power_core
    peaking = core.peaking(result)
    assert result.k_eff == pytest.approx(1.0, abs=1.0e-6)
    assert peaking["f_xy_assembly"] == pytest.approx(1.914, abs=5.0e-4)
    assert peaking["f_q_assembly"] == pytest.approx(2.945, abs=5.0e-4)
    assert peaking["f_q_deck_layers"] == pytest.approx(peaking["f_q_assembly"])


def test_the_ejected_worth_leaves_the_rod_where_it_was(zero_power_core):
    core, _ = zero_power_core
    outcome = worths.worth(core, "sanm")
    assert outcome["worth_pcm"] == pytest.approx(819.816, abs=0.05)
    assert core.positions[core.ejected] == core.card["positions"][core.ejected]


def _count(layout, fill):
    return sum(row.count(fill) for row in layout)


def test_the_rodded_layout_is_the_published_one():
    layout = colorset.pin_layout("B", rodded=True)
    absorbers = {
        (row, column)
        for row, fills in enumerate(layout)
        for column, fill in enumerate(fills)
        if fill == "absorber"
    }
    assert absorbers == set(colorset.ROD_POSITIONS)
    assert layout[4][4] == "water"
    assert _count(layout, "fuel") == 72


def test_removing_the_rods_changes_only_the_rodded_pins():
    rodded = colorset.pin_layout("B", rodded=True)
    unrodded = colorset.pin_layout("B", rodded=False)
    changed = {
        (row, column)
        for row in range(colorset.PINS)
        for column in range(colorset.PINS)
        if rodded[row][column] != unrodded[row][column]
    }
    assert changed == set(colorset.ROD_POSITIONS)
    assert _count(unrodded, "fuel") == 80
    assert colorset.pin_layout("A", rodded=True) == colorset.pin_layout(
        "A", rodded=False
    )


def test_the_manufactured_source_is_positive_and_upscatters():
    assert mms.SCATTER[1, 0] > 0.0
    for side in (100.0, 4.0):
        assert (mms.source_amplitudes(side) > 0.0).all()


@pytest.mark.parametrize("side", [100.0, 4.0])
@pytest.mark.parametrize(("kernel", "low", "high"), [
    ("fdm", 1.8, 2.2), ("nem", 3.0, 5.5), ("sanm", 3.0, 5.5),
])
def test_the_upscattering_solution_converges(side, kernel, low, high):
    errors = [mms.solve(side, nodes, kernel)["l2_error"] for nodes in (8, 16)]
    assert low < math.log2(errors[0] / errors[1]) < high


def test_thin_nodes_reach_the_series_and_agree_with_nem():
    thin = [mms.solve(0.5, 16, kernel) for kernel in ("nem", "sanm")]
    assert max(thin[0]["kappa_squared"]) < 1.0e-3
    assert thin[1]["l2_error"] == pytest.approx(thin[0]["l2_error"], rel=1.0e-3)


def test_unlabelled_records_are_rodded_and_mixtures_are_refused():
    assert colorset.shared_configuration([{}, {}]) == "rodded"
    with pytest.raises(ValueError, match="mix configurations"):
        colorset.shared_configuration([{}, {"configuration": "unrodded"}])


@pytest.mark.parametrize("groups", ["2", "8"])
def test_the_committed_rodded_solution_is_reproduced(groups):
    runs = {
        problem: json.loads(
            (RECORDS / "b6_openmc" / f"{problem}_0.json").read_text()
        )
        for problem in ("A", "B")
    }
    constants = [runs[name][f"constants{groups}"][0] for name in ("A", "B")]
    factors = [runs[name][f"adf{groups}"] for name in ("A", "B")]
    committed = json.loads((RECORDS / "b6_summary.json").read_text())
    expected = committed["rows"][0]["variants"][f"{groups}g isolated adf"]
    solved = colorset.nodal(constants, factors)
    assert solved["k"] == pytest.approx(expected["k"], abs=1.0e-8)
    assert solved["power_a"] == pytest.approx(expected["power_a"], abs=1.0e-7)


@pytest.fixture
def slab_regions():
    """Two media with linearly anisotropic scattering in two groups."""

    def region(nu_fission):
        isotropic = np.array([[0.40, 0.02], [0.001, 1.10]])
        anisotropic = np.array([[0.15, 0.01], [0.0, 0.30]])
        removal = np.array([0.01, 0.08])
        total = removal + isotropic.sum(axis=1)
        return {
            "total": total.tolist(),
            "D": (1.0 / (3.0 * (total - np.diag(anisotropic)))).tolist(),
            "absorption": removal.tolist(),
            "nu_fission": [0.005, nu_fission],
            "kappa_fission": [0.005, nu_fission],
            "chi": [1.0, 0.0],
            "scatter": [
                isotropic.tolist(),
                anisotropic.tolist(),
                np.zeros((2, 2)).tolist(),
                np.zeros((2, 2)).tolist(),
            ],
        }

    return [region(0.13), region(0.10)]


def test_the_single_cosine_slab_is_the_converged_diffusion_solution(slab_regions):
    exact = slab.slab(slab_regions, "diffusion", 1.0)
    library = openndm.XSLibrary(2, 2)
    for index, region in enumerate(slab_regions):
        fields = {name: region[name] for name in colorset.FIELDS}
        fields["scatter"] = region["scatter"][0]
        library.set_composition(index, **fields)
    library.finalize()
    geometry = openndm.Geometry.from_lattice(
        np.array([[[0, 1]]]),
        pitch=(slab.HALF_WIDTH, 20.0, 20.0),
        subdivide=(16, 1, 1),
        boundaries=dict.fromkeys(colorset.FACES, "reflective"),
    )
    nodal = openndm.Model(
        geometry,
        library,
        openndm.Settings(verbosity=0, k_tolerance=1e-11, inner_tolerance=1e-10),
    ).solve()
    power = nodal.power_lattice().reshape(2, 16).mean(axis=1)
    assert nodal.k_eff == pytest.approx(exact["k"], abs=1.0e-7)
    assert power[0] / power.mean() == pytest.approx(exact["power_a"], abs=1.0e-5)


def test_absent_moments_leave_the_transport_solution_alone(slab_regions):
    first = slab.slab(slab_regions, "P1", 1.0)
    third = slab.slab(slab_regions, "P3", 1.0)
    isotropic = slab.slab(slab_regions, "P0", 1.0)
    assert third["k"] == pytest.approx(first["k"], abs=1.0e-10)
    assert abs(first["power_a"] - isotropic["power_a"]) > 1.0e-3


def test_the_reflector_factor_is_the_flux_ratio_at_the_interface():
    diffusion, absorption, current = 0.5, 0.02, 0.3
    constants = {"D": [diffusion], "absorption": [absorption], "scatter": [0.0]}
    rate = math.sqrt(absorption / diffusion)
    slope = diffusion * rate
    depth = math.tanh(rate * colorset.WIDTH)
    flux = current / slope * (slope + 0.5 * depth) / (slope * depth + 0.5)
    factor = core.reflector_factors(constants, [current], [1.1 * flux])
    assert factor == pytest.approx([1.1])


def test_the_small_core_is_symmetric_and_feels_the_reflector_factor():
    places = core.symmetric_positions()
    assert sum(len(members) for members in places.values()) == 21
    fuel = {"D": [1.0], "absorption": [0.02], "nu_fission": [0.03],
            "kappa_fission": [0.03], "chi": [1.0], "scatter": [0.0]}
    water = {**fuel, "nu_fission": [0.0], "kappa_fission": [0.0], "chi": [0.0]}
    plain = core.solve_core([fuel, fuel], water, None, None)
    unit = core.solve_core([fuel, fuel], water, None, np.ones(1))
    leaky = core.solve_core([fuel, fuel], water, None, np.full(1, 0.5))
    assert plain["powers"] == pytest.approx(plain["powers"].T, abs=1.0e-6)
    assert unit["k"] == plain["k"]
    assert abs(leaky["k"] - plain["k"]) > 1.0e-3
