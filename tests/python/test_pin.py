"""Radial fuel pin conduction and the Doppler temperature (FR-TH-2, FR-TH-4)."""

from __future__ import annotations

import numpy as np
import pytest

import openndm
from openndm.channel import ChannelModel, PinGeometry
from openndm.pin import PinConduction, PinState

COOLANT = 580.0
FUEL_K = 3.0
CLAD_K = 15.0
GAP_H = 1.0e4
FILM_H = 3.0e4
RATE = 2.0e4

PINS = PinGeometry(
    fuel_radius=4.11950e-3,
    gap_thickness=6.8e-5,
    clad_thickness=5.71e-4,
    pin_pitch=1.2655e-2,
    n_pins=264,
    n_guide_tubes=25,
)


def conduction(**kwargs):
    settings = {
        "fuel_conductivity": FUEL_K,
        "clad_conductivity": CLAD_K,
        "gap_conductance": GAP_H,
        "film_coefficient": FILM_H,
    }
    settings.update(kwargs)
    return PinConduction(PINS, **settings)


def solved(model=None, rate=RATE, coolant=COOLANT):
    model = conduction() if model is None else model
    return model.solve(np.array([rate]), np.array([coolant]))


def test_the_pin_api_is_importable_from_the_package():
    assert openndm.PinConduction is PinConduction
    assert openndm.PinState is PinState


def test_zero_power_leaves_every_radius_at_the_coolant_temperature():
    state = solved(rate=0.0)
    assert np.all(state.profile == COOLANT)
    assert float(state.clad_inner[0]) == COOLANT
    assert float(state.clad_outer[0]) == COOLANT
    assert float(state.average[0]) == pytest.approx(COOLANT, rel=1e-14)
    assert float(state.doppler[0]) == COOLANT


def test_the_pellet_profile_is_the_analytic_parabola_at_every_ring():
    model = conduction(n_rings=16)
    state = solved(model)

    generation = RATE / (np.pi * PINS.fuel_radius**2)
    radii = model.radii
    expected = state.surface[0] + generation * (
        PINS.fuel_radius**2 - radii**2
    ) / (4.0 * FUEL_K)
    assert state.profile[0] == pytest.approx(expected, rel=1.0e-13)


def test_the_centre_to_surface_rise_is_the_closed_form():
    state = solved()
    rise = float(state.centre[0] - state.surface[0])
    assert rise == pytest.approx(RATE / (4.0 * np.pi * FUEL_K), rel=1.0e-13)


@pytest.mark.parametrize("n_rings", [1, 2, 5, 40, 200])
def test_a_constant_conductivity_is_exact_at_any_ring_count(n_rings):
    state = solved(conduction(n_rings=n_rings))
    rise = float(state.centre[0] - state.surface[0])
    assert rise == pytest.approx(RATE / (4.0 * np.pi * FUEL_K), rel=1.0e-13)


def test_doubling_the_conductivity_halves_the_centre_to_surface_rise():
    single = solved()
    double = solved(conduction(fuel_conductivity=2.0 * FUEL_K))

    assert float(double.centre[0] - double.surface[0]) == pytest.approx(
        0.5 * float(single.centre[0] - single.surface[0])
    )


def test_the_gap_carries_the_jump_its_conductance_implies():
    state = solved()
    jump = float(state.surface[0] - state.clad_inner[0])
    expected = RATE / (2.0 * np.pi * PINS.fuel_radius * GAP_H)
    assert jump == pytest.approx(expected, rel=1.0e-13)


def test_the_cladding_carries_a_logarithmic_drop():
    state = solved()
    drop = float(state.clad_inner[0] - state.clad_outer[0])
    ratio = np.log(PINS.clad_outer_radius / PINS.clad_inner_radius)
    assert drop == pytest.approx(RATE * ratio / (2.0 * np.pi * CLAD_K), rel=1.0e-13)


def test_the_film_carries_the_rise_its_coefficient_implies():
    state = solved()
    rise = float(state.clad_outer[0] - COOLANT)
    expected = RATE / (2.0 * np.pi * PINS.clad_outer_radius * FILM_H)
    assert rise == pytest.approx(expected, rel=1.0e-13)


def test_the_four_resistances_add_up_to_the_centreline():
    state = solved()
    pellet = RATE / (4.0 * np.pi * FUEL_K)
    gap = RATE / (2.0 * np.pi * PINS.fuel_radius * GAP_H)
    ratio = np.log(PINS.clad_outer_radius / PINS.clad_inner_radius)
    clad = RATE * ratio / (2.0 * np.pi * CLAD_K)
    film = RATE / (2.0 * np.pi * PINS.clad_outer_radius * FILM_H)

    assert float(state.centre[0]) == pytest.approx(
        COOLANT + pellet + gap + clad + film, rel=1.0e-13
    )


def test_every_temperature_rise_is_linear_in_the_linear_heat_rate():
    single = solved(rate=RATE)
    double = solved(rate=2.0 * RATE)

    assert float(double.centre[0] - COOLANT) == pytest.approx(
        2.0 * float(single.centre[0] - COOLANT), rel=1.0e-13
    )


def test_the_volume_average_sits_midway_between_centre_and_surface():
    state = solved()
    midway = 0.5 * (float(state.centre[0]) + float(state.surface[0]))
    assert float(state.average[0]) == pytest.approx(midway, rel=1.0e-13)


def test_the_volume_average_weighting_reproduces_the_volume_average():
    state = solved(conduction(doppler_weight=0.5))
    assert float(state.doppler[0]) == pytest.approx(
        float(state.average[0]), rel=1.0e-13
    )


def test_the_doppler_weighting_is_the_users_to_choose():
    for weight in (0.0, 0.3, 0.7, 1.0):
        state = solved(conduction(doppler_weight=weight))
        expected = weight * float(state.surface[0]) + (1.0 - weight) * float(
            state.centre[0]
        )
        assert float(state.doppler[0]) == pytest.approx(expected, rel=1.0e-13)


def test_the_default_weighting_is_the_convention_the_requirement_names():
    state = solved()
    expected = 0.7 * float(state.surface[0]) + 0.3 * float(state.centre[0])
    assert float(state.doppler[0]) == pytest.approx(expected, rel=1.0e-13)


def test_a_conductivity_correlation_may_be_injected_instead_of_a_constant():
    def rising(temperature):
        return FUEL_K * (1.0 + 1.0e-4 * (np.asarray(temperature) - COOLANT))

    hotter = solved(conduction(fuel_conductivity=FUEL_K, n_rings=64))
    softer = solved(conduction(fuel_conductivity=rising, n_rings=64))

    assert float(softer.centre[0]) < float(hotter.centre[0])
    assert float(softer.surface[0]) == pytest.approx(float(hotter.surface[0]))


@pytest.mark.parametrize("n_rings", [1, 2, 10, 80])
def test_a_linear_conductivity_is_exact_at_any_ring_count(n_rings):
    """The Gauss rule integrates a linear conductivity without error."""
    slope = 1.0e-3

    def rising(temperature):
        return FUEL_K * (1.0 + slope * (np.asarray(temperature) - COOLANT))

    state = solved(conduction(fuel_conductivity=rising, n_rings=n_rings))
    surface = float(state.surface[0]) - COOLANT
    centre = float(state.centre[0]) - COOLANT
    integral = FUEL_K * (centre - surface + 0.5 * slope * (centre**2 - surface**2))
    assert integral == pytest.approx(RATE / (4.0 * np.pi), rel=1.0e-12)


def test_a_whole_core_of_pins_solves_in_one_call():
    rates = np.linspace(0.0, 3.0e4, 7)
    coolant = np.linspace(560.0, 600.0, 7)
    state = conduction().solve(rates, coolant)

    assert state.profile.shape == (7, 11)
    assert float(state.centre[0]) == pytest.approx(coolant[0])
    assert np.all(np.diff(state.centre) > 0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fuel_conductivity": 0.0},
        {"clad_conductivity": -1.0},
        {"gap_conductance": 0.0},
        {"film_coefficient": -1.0},
        {"n_rings": 0},
        {"doppler_weight": -0.1},
        {"doppler_weight": 1.1},
    ],
)
def test_the_conduction_model_rejects_invalid_settings(kwargs):
    with pytest.raises(openndm.InputError):
        conduction(**kwargs)


@pytest.mark.parametrize(
    "rate, coolant",
    [
        (np.zeros(3), np.zeros(4)),
        (np.zeros((2, 2)), np.zeros((2, 2))),
        (np.full(3, -1.0), np.full(3, COOLANT)),
        (np.full(3, np.nan), np.full(3, COOLANT)),
    ],
)
def test_an_impossible_heat_rate_is_an_error(rate, coolant):
    with pytest.raises(openndm.InputError):
        conduction().solve(rate, coolant)


def test_the_pin_objects_are_described_by_their_reprs():
    assert "10 rings" in repr(conduction())
    assert "doppler_weight=0.7" in repr(conduction())
    assert "peak centre" in repr(solved())


FUEL_DENSITY = 10400.0
CLAD_DENSITY = 6550.0
FUEL_CP = 300.0
CLAD_CP = 330.0


def transient_conduction(**kwargs):
    settings = {
        "fuel_density": FUEL_DENSITY,
        "clad_density": CLAD_DENSITY,
        "fuel_heat_capacity": FUEL_CP,
        "clad_heat_capacity": CLAD_CP,
    }
    settings.update(kwargs)
    return conduction(**settings)


def at_coolant(model, n_nodes=1):
    return model.solve(np.zeros(n_nodes), np.full(n_nodes, COOLANT))


def test_an_unbounded_step_lands_on_the_steady_state():
    model = transient_conduction()
    rates = np.array([RATE, 0.5 * RATE, 0.0])
    coolant = np.array([COOLANT, COOLANT - 10.0, COOLANT - 20.0])
    steady = model.solve(rates, coolant)
    stepped = model.step(rates, coolant, at_coolant(model, 3), 1.0e15)
    np.testing.assert_allclose(stepped.profile, steady.profile, rtol=1.0e-12)
    np.testing.assert_allclose(stepped.clad_outer, steady.clad_outer, rtol=1.0e-12)
    np.testing.assert_allclose(stepped.surface_heat_rate, rates, atol=1.0e-6)


def test_a_steady_solve_reports_the_heat_rate_leaving_the_cladding():
    state = solved()
    assert state.surface_heat_rate[0] == RATE


def test_marching_at_constant_power_relaxes_onto_the_steady_state():
    model = transient_conduction(
        fuel_conductivity=openndm.neacrp_fuel_conductivity,
        clad_conductivity=openndm.neacrp_clad_conductivity,
        fuel_heat_capacity=openndm.neacrp_fuel_heat_capacity,
        clad_heat_capacity=openndm.neacrp_clad_heat_capacity,
    )
    steady = solved(model)
    state = at_coolant(model)
    for _ in range(200):
        state = model.step(np.array([RATE]), np.array([COOLANT]), state, 0.5)
    np.testing.assert_allclose(state.profile, steady.profile, rtol=1.0e-10)


def test_a_step_conserves_the_energy_it_stores():
    """Heat raised minus heat rejected is the change in stored heat, exactly."""
    model = transient_conduction()
    rates = np.array([RATE, 2.0 * RATE])
    coolant = np.full(2, COOLANT)
    dt = 0.3
    before = at_coolant(model, 2)
    after = model.step(rates, coolant, before, dt)
    retained = (rates - after.surface_heat_rate) * dt
    stored = model.stored_energy(after) - model.stored_energy(before)
    np.testing.assert_allclose(retained, stored, rtol=1.0e-10)
    assert np.all(after.surface_heat_rate < rates)


def test_a_lumped_pin_heats_up_on_its_analytic_time_constant():
    """With negligible internal resistance the pin is one heat capacity
    behind the film, so its temperature rises as 1 - exp(-t/tau), and
    backward Euler approaches that at first order.
    """
    model = transient_conduction(
        fuel_conductivity=1.0e9,
        clad_conductivity=1.0e9,
        gap_conductance=1.0e14,
    )
    clad_area = np.pi * (PINS.clad_outer_radius**2 - PINS.clad_inner_radius**2)
    capacity = (
        FUEL_DENSITY * FUEL_CP * np.pi * PINS.fuel_radius**2
        + CLAD_DENSITY * CLAD_CP * clad_area
    )
    conductance = FILM_H * 2.0 * np.pi * PINS.clad_outer_radius
    tau = capacity / conductance
    exact = COOLANT + RATE / conductance * (1.0 - np.exp(-1.0))

    def average_at_tau(n_steps):
        state = at_coolant(model)
        rate, coolant = np.array([RATE]), np.array([COOLANT])
        for _ in range(n_steps):
            state = model.step(rate, coolant, state, tau / n_steps)
        return state.average[0]

    errors = [abs(average_at_tau(n) - exact) for n in (16, 32, 64)]
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(orders > 0.95), orders


@pytest.mark.parametrize(
    "kwargs",
    [{"fuel_density": 0.0}, {"clad_density": -1.0}, {"fuel_heat_capacity": 0.0}],
)
def test_the_transient_properties_must_be_positive(kwargs):
    with pytest.raises(openndm.InputError):
        transient_conduction(**kwargs)


def test_a_step_without_heat_capacities_is_refused():
    model = conduction()
    assert not model.is_transient
    with pytest.raises(openndm.InputError, match="heat_capacity"):
        model.step(np.array([RATE]), np.array([COOLANT]), solved(model), 1.0)


@pytest.mark.parametrize("dt", [0.0, -1.0])
def test_a_step_must_move_forward_in_time(dt):
    model = transient_conduction()
    with pytest.raises(openndm.InputError, match="positive"):
        model.step(np.array([RATE]), np.array([COOLANT]), at_coolant(model), dt)


def test_a_step_from_a_state_of_another_shape_is_refused():
    model = transient_conduction()
    with pytest.raises(openndm.InputError, match="previous state"):
        model.step(np.array([RATE]), np.array([COOLANT]), at_coolant(model, 2), 1.0)


def channel_with_conduction(**kwargs):
    geometry = openndm.Geometry.from_lattice(
        np.zeros((10, 1, 1), dtype=int), pitch=(21.606, 21.606, 30.0)
    )
    settings = {
        "mass_flow": 82.12102,
        "inlet_temperature": 560.0,
        "water": openndm.IF97Water(),
        "conduction": conduction(),
    }
    settings.update(kwargs)
    return geometry, ChannelModel(geometry, PINS, **settings)


def test_a_channel_without_conduction_reports_the_coolant_alone():
    geometry, channel = channel_with_conduction(conduction=None)
    channel.set_heat_source(np.full(geometry.n_nodes, 2.0e6))
    channel.solve()

    assert set(channel.get_temperatures()) == {"moderator_temperature"}
    assert channel.pin_state is None


def test_a_channel_with_conduction_reports_the_fuel_as_well():
    geometry, channel = channel_with_conduction()
    channel.set_heat_source(np.full(geometry.n_nodes, 2.0e6))
    channel.solve()

    fields = channel.get_temperatures()
    assert set(fields) == {
        "moderator_temperature",
        "fuel_temperature",
        "doppler_temperature",
    }
    assert np.all(fields["fuel_temperature"] > fields["moderator_temperature"])
    assert np.all(fields["doppler_temperature"] < fields["fuel_temperature"])


def test_the_fuel_starts_at_the_inlet_before_any_power_is_set():
    _, channel = channel_with_conduction()
    fields = channel.get_temperatures()
    assert fields["fuel_temperature"] == pytest.approx(560.0, abs=1.0e-8)
    assert fields["doppler_temperature"] == pytest.approx(560.0, abs=1.0e-8)


def test_direct_heating_cools_the_fuel_without_warming_the_outlet():
    geometry, cold = channel_with_conduction(direct_heating=0.0)
    _, warm = channel_with_conduction(direct_heating=0.019)
    power = np.full(geometry.n_nodes, 2.0e6)

    for channel in (cold, warm):
        channel.set_heat_source(power)
        channel.solve()

    assert float(warm.outlet_temperature[0]) == pytest.approx(
        float(cold.outlet_temperature[0]), rel=1.0e-14
    )
    cold_rise = cold.get_temperatures()["fuel_temperature"] - 560.0
    warm_rise = warm.get_temperatures()["fuel_temperature"] - 560.0
    assert np.all(warm_rise < cold_rise)


def test_a_conduction_model_built_on_other_pins_is_an_error():
    other = PinGeometry(5.0e-3, 1.0e-4, 6.0e-4, 1.3e-2, 264, 25)
    with pytest.raises(openndm.InputError):
        channel_with_conduction(
            conduction=PinConduction(
                other,
                fuel_conductivity=FUEL_K,
                clad_conductivity=CLAD_K,
                gap_conductance=GAP_H,
                film_coefficient=FILM_H,
            )
        )


def test_the_coupled_fields_drive_the_picard_loop():
    geometry, channel = channel_with_conduction()
    seen = {}

    def apply_state(temperatures, densities):
        seen.update(temperatures)

    coupling = openndm.PicardCoupling(channel, apply_state)
    result = coupling.solve(lambda: np.full(geometry.n_nodes, 2.0e6))

    assert result.converged
    assert seen["doppler_temperature"].min() > 560.0
    assert "fuel_temperature" in result.temperatures


MASS_FLOW = 82.12102


def axial_power(n_nodes, peak=1.5e6):
    return peak * np.sin(np.linspace(0.2, 2.9, n_nodes))


def transient_channel(**kwargs):
    return channel_with_conduction(
        conduction=transient_conduction(), direct_heating=0.02, **kwargs
    )


def test_an_unbounded_channel_step_lands_on_the_steady_state():
    geometry, stepped = transient_channel()
    _, steady = transient_channel()
    power = axial_power(geometry.n_nodes)
    steady.set_heat_source(power)
    steady.solve()
    stepped.set_heat_source(power)
    stepped.advance(1.0e15)
    np.testing.assert_allclose(
        stepped.pin_state.profile, steady.pin_state.profile, rtol=1.0e-12
    )
    np.testing.assert_allclose(stepped.enthalpy, steady.enthalpy, rtol=1.0e-12)


def test_a_channel_step_splits_the_power_between_the_pins_and_the_coolant():
    """Power raised is stored in the pins and the coolant or carried out."""
    geometry, channel = transient_channel()
    model = channel.pin_state
    inlet = channel.outlet_enthalpy.copy()
    enthalpy = channel.enthalpy
    density = channel.get_densities()["moderator_density"]
    stored_before = transient_conduction().stored_energy(model)
    power = axial_power(geometry.n_nodes)
    dt = 0.2
    channel.set_heat_source(power)
    channel.advance(dt)

    pin_length = PINS.n_pins * np.asarray(geometry.dz) / 100.0
    stored_after = transient_conduction().stored_energy(channel.pin_state)
    stored = ((stored_after - stored_before) * pin_length).sum()
    height = np.asarray(geometry.dz) / 100.0
    mass = density * PINS.flow_area * height
    stored += float((mass * (channel.enthalpy - enthalpy)).sum())
    carried = float((channel.outlet_enthalpy - inlet).sum()) * MASS_FLOW * dt
    assert stored + carried == pytest.approx(power.sum() * dt, rel=1.0e-12)
    assert carried < power.sum() * dt


def test_the_outlet_lags_a_power_step_and_settles_on_the_new_steady_state():
    geometry, channel = transient_channel()
    _, steady = transient_channel()
    power = axial_power(geometry.n_nodes)
    steady.set_heat_source(power)
    steady.solve()
    final = float(steady.outlet_temperature[0])

    channel.set_heat_source(power)
    outlets = []
    for _ in range(100):
        channel.advance(1.0)
        outlets.append(float(channel.outlet_temperature[0]))

    assert outlets[0] < final - 1.0
    assert np.all(np.diff(outlets) > -1.0e-9)
    assert outlets[-1] == pytest.approx(final, abs=1.0e-6)


def test_the_transient_channel_satisfies_the_transient_protocol():
    _, channel = transient_channel()
    assert isinstance(channel, openndm.TransientThermalSolver)
    assert isinstance(channel, openndm.ThermalSolver)


@pytest.mark.parametrize("model", [None, "steady"])
def test_a_channel_without_transient_conduction_refuses_to_advance(model):
    _, channel = channel_with_conduction(
        conduction=None if model is None else conduction()
    )
    with pytest.raises(openndm.InputError, match="heat capacities"):
        channel.advance(1.0)


def test_the_neacrp_correlations_are_importable_from_the_package():
    assert openndm.neacrp_fuel_conductivity is not None
    assert openndm.neacrp_clad_conductivity is not None
    assert openndm.neacrp_fuel_heat_capacity is not None
    assert openndm.neacrp_clad_heat_capacity is not None


@pytest.mark.parametrize(
    ("temperature", "expected"),
    [(300.0, 10.528), (800.0, 4.008), (1200.0, 2.958), (2000.0, 2.166)],
)
def test_the_neacrp_fuel_conductivity_is_its_stated_relation(temperature, expected):
    """NEACRP-L-335 Section 2.7: lambda = 1.05 + 2150 / (T - 73.15)."""
    assert float(openndm.neacrp_fuel_conductivity(temperature)) == pytest.approx(
        1.05 + 2150.0 / (temperature - 73.15)
    )
    assert float(openndm.neacrp_fuel_conductivity(temperature)) == pytest.approx(
        expected, abs=5.0e-4
    )


def test_the_neacrp_fuel_conductivity_falls_with_temperature():
    temperatures = np.linspace(300.0, 2000.0, 200)
    values = openndm.neacrp_fuel_conductivity(temperatures)
    assert np.all(np.diff(values) < 0.0)
    assert np.all(values > 1.05)


@pytest.mark.parametrize("temperature", [73.15, 70.0, 0.0, -100.0])
def test_the_neacrp_fuel_conductivity_refuses_its_own_pole(temperature):
    with pytest.raises(openndm.InputError, match="diverges"):
        openndm.neacrp_fuel_conductivity(temperature)


@pytest.mark.parametrize(
    ("temperature", "expected"),
    [(300.0, 12.682), (600.0, 16.487), (1000.0, 21.580)],
)
def test_the_neacrp_clad_conductivity_is_its_stated_relation(temperature, expected):
    t = temperature
    stated = 7.51 + 2.09e-2 * t - 1.45e-5 * t**2 + 7.67e-9 * t**3
    assert float(openndm.neacrp_clad_conductivity(t)) == pytest.approx(stated)
    assert float(openndm.neacrp_clad_conductivity(t)) == pytest.approx(
        expected, abs=1.0e-3
    )


def test_the_neacrp_clad_conductivity_rises_over_the_reactor_range():
    temperatures = np.linspace(300.0, 1000.0, 200)
    values = openndm.neacrp_clad_conductivity(temperatures)
    assert np.all(np.diff(values) > 0.0)
    assert np.all((values > 12.0) & (values < 22.0))


@pytest.mark.parametrize(
    ("temperature", "expected"), [(300.0, 233.7), (800.0, 285.1), (1200.0, 293.2)]
)
def test_the_neacrp_fuel_heat_capacity_is_its_stated_relation(
    temperature, expected
):
    t = temperature
    stated = 162.3 + 0.3038 * t - 2.391e-4 * t**2 + 6.404e-8 * t**3
    assert float(openndm.neacrp_fuel_heat_capacity(t)) == pytest.approx(stated)
    assert float(openndm.neacrp_fuel_heat_capacity(t)) == pytest.approx(
        expected, abs=0.05
    )


@pytest.mark.parametrize(
    ("temperature", "expected"), [(300.0, 286.96), (600.0, 321.38)]
)
def test_the_neacrp_clad_heat_capacity_is_linear(temperature, expected):
    assert float(openndm.neacrp_clad_heat_capacity(temperature)) == pytest.approx(
        252.54 + 0.11474 * temperature
    )
    assert float(openndm.neacrp_clad_heat_capacity(temperature)) == pytest.approx(
        expected, abs=5.0e-3
    )


def test_the_correlations_broadcast_over_arrays():
    temperatures = np.array([[400.0, 800.0], [1200.0, 1600.0]])
    for correlation in (
        openndm.neacrp_fuel_conductivity,
        openndm.neacrp_clad_conductivity,
        openndm.neacrp_fuel_heat_capacity,
        openndm.neacrp_clad_heat_capacity,
    ):
        values = correlation(temperatures)
        assert values.shape == temperatures.shape
        assert np.all(np.isfinite(values))


def test_a_pin_driven_by_the_neacrp_correlations_runs_cooler_at_the_centre():
    """The fuel is more conductive below 1200 K than the 3.0 stand-in."""
    constant = conduction(fuel_conductivity=FUEL_K, n_rings=64)
    cited = conduction(
        fuel_conductivity=openndm.neacrp_fuel_conductivity,
        clad_conductivity=openndm.neacrp_clad_conductivity,
        n_rings=64,
    )
    hot = solved(constant)
    real = solved(cited)

    assert float(real.centre[0]) < float(hot.centre[0])
    assert float(real.surface[0]) < float(hot.surface[0])
    assert float(real.centre[0]) > COOLANT


@pytest.mark.parametrize("n_rings", [4, 10, 40])
def test_the_neacrp_profile_matches_its_conductivity_integral(n_rings):
    """The centre satisfies the analytic integral of the correlation."""

    def integral(temperature):
        return 1.05 * temperature + 2150.0 * np.log(temperature - 73.15)

    state = solved(
        conduction(
            fuel_conductivity=openndm.neacrp_fuel_conductivity, n_rings=n_rings
        )
    )
    conducted = integral(float(state.centre[0])) - integral(float(state.surface[0]))
    assert conducted == pytest.approx(RATE / (4.0 * np.pi), rel=1.0e-6)
