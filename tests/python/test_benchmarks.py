"""Benchmark decks against their published references (NFR-QA-2).

The acceptance criterion in the specification is 100 pcm on k_eff for a static
benchmark with a published solution. Both IAEA decks meet it; the analytic
deck is checked against exact algebra instead. See ``benchmarks/README.md``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

import openndm

import conftest
from conftest import IAEA_2D_REFERENCE, IAEA_3D_REFERENCE, IAEA_MAP, chain_library

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

from common import (  # noqa: E402
    AXIAL_REFLECTOR,
    CORE_HEIGHT,
    FULL_CORE_FUEL_ASSEMBLIES,
    IAEA_ORDER,
    IAEA_RADIAL_MAP,
    IAEA_WIDTHS,
    PARTIAL_ROD_POSITION,
    PARTIAL_ROD_TIP_HEIGHT,
    benchmark_settings,
    check_radial_map,
    full_core_fuel_assemblies,
)

ACCEPTANCE_PCM = 100.0
"""Specification acceptance criterion for a static benchmark, in pcm."""

REFINED_2D_PCM = 2.0
"""Limit on IAEA-2D at four nodes per assembly, in pcm. Measured: 0.1."""

REFINED_3D_PCM = 15.0
"""Limit on IAEA-3D at 10 cm nodes, in pcm. Measured: NEM +3.1, SANM +10.8."""

ASSEMBLY_POWER_TOLERANCE = 2.0e-3
"""Relative limit on each IAEA-2D assembly power. Measured: 5e-4."""


def _deck(name):
    """Import a deck's run.py under a unique module name.

    Every deck's entry point is called run.py, so importing them by bare name
    would return whichever one was imported first.
    """
    path = BENCHMARKS / name / "run.py"
    spec = importlib.util.spec_from_file_location(f"benchmark_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _solve(geometry, library, kernel="sanm"):
    settings = openndm.Settings(verbosity=0)
    return openndm.Model(geometry, library, settings).solve(kernel=kernel)


def pcm(k, reference):
    return 1.0e5 * (k - reference)


def test_radial_map_invariants_hold():
    """Symmetry, an edge-connected fuel-1 band and the fuel assembly count."""
    check_radial_map()


def test_radial_map_unfolds_to_the_full_core():
    """An earlier map was symmetric and connected, and had 201 assemblies."""
    assert full_core_fuel_assemblies(IAEA_RADIAL_MAP) == FULL_CORE_FUEL_ASSEMBLIES
    assert FULL_CORE_FUEL_ASSEMBLIES == 1 + 4 * 7 + 4 * 37


def test_a_map_with_an_extra_fuel_assembly_is_refused():
    oversized = IAEA_RADIAL_MAP.copy()
    oversized[6, 5] = oversized[5, 6] = 1
    with pytest.raises(ValueError, match="fuel assemblies"):
        check_radial_map(oversized)


def test_conftest_map_matches_the_benchmark_deck():
    """The verification suite and the deck must not drift apart."""
    assert np.array_equal(IAEA_MAP, IAEA_RADIAL_MAP)
    assert conftest.IAEA_WIDTHS == IAEA_WIDTHS


def test_conftest_core_matches_the_benchmark_deck(tight):
    """Same core, same buckling, same boundaries: the same eigenvalue."""
    suite = openndm.Model(
        conftest.iaea_geometry(),
        conftest.iaea_library(buckling=conftest.IAEA_2D_BUCKLING),
        tight,
    )
    deck = openndm.Model(*_deck("iaea2d").build(), tight)
    assert suite.solve().k_eff == deck.solve().k_eff


def test_performance_deck_library_matches_the_test_suite_copy():
    """The two synthetic eight-group libraries must not drift apart.

    `benchmarks/performance` needs one to size NFR-PERF-2 and the verification
    suite needs one to cover more than two groups, and neither can import the
    other. This is the same guard as the core map above, for the same reason:
    a correction applied to one copy and not the other is invisible.
    """
    deck = _deck("performance").eight_group_library()
    suite = chain_library()
    assert deck.n_groups == suite.n_groups
    assert deck.n_compositions == suite.n_compositions
    for index in range(suite.n_compositions):
        a = deck.composition(index)
        b = suite.composition(index)
        for field in ("D", "absorption", "nu_fission", "chi", "scatter"):
            np.testing.assert_allclose(
                np.asarray(getattr(a, field)),
                np.asarray(getattr(b, field)),
                err_msg=f"composition {index} field {field}",
            )


def test_performance_deck_doppler_library_actually_depends_on_temperature():
    """A flat branch grid would converge NFR-PERF-3 in one iteration.

    The timing is only worth reading if the Picard loop has something to
    converge, and a library whose two states are identical gives it nothing
    while still passing the target with room to spare.
    """
    deck = _deck("performance")
    library = deck.doppler_library(len(IAEA_ORDER))
    assert [axis.name for axis in library.axes] == ["fuel_temperature"]
    assert library.axes[0].points == list(deck.FUEL_TEMPERATURES)
    for index in range(len(IAEA_ORDER)):
        cold = np.asarray(library.composition(index, 0).absorption)
        hot = np.asarray(library.composition(index, 1).absorption)
        np.testing.assert_allclose(hot, cold * (1.0 + deck.DOPPLER_SWING))


def test_performance_deck_reports_every_target():
    """Each NFR-PERF case must have a stated target, so none is quietly dropped."""
    targets = _deck("performance").TARGETS
    for case in range(1, 8):
        assert f"NFR-PERF-{case}" in targets
    assert "FR-OPT-3" in targets


def test_iaea_2d_sanm_reproduces_the_reference_at_one_node_per_assembly():
    """The headline nodal result: one node per assembly, 20 cm mesh."""
    geometry, library = _deck("iaea2d").build(subdivide=1)
    result = _solve(geometry, library)
    error = pcm(result.k_eff, IAEA_2D_REFERENCE)
    assert abs(error) < ACCEPTANCE_PCM, f"{error:+.1f} pcm from the reference"


@pytest.mark.parametrize("kernel", ["fdm", "nem", "sanm"])
def test_iaea_2d_all_kernels_reproduce_the_reference_when_refined(kernel):
    geometry, library = _deck("iaea2d").build(subdivide=2)
    result = _solve(geometry, library, kernel)
    error = pcm(result.k_eff, IAEA_2D_REFERENCE)
    assert abs(error) < ACCEPTANCE_PCM, f"{kernel}: {error:+.1f} pcm"


@pytest.mark.parametrize("kernel", ["nem", "sanm"])
def test_iaea_2d_refined_nodal_solve_lands_on_the_reference(kernel):
    """The coarse 100 pcm criterion once passed on a wrong core."""
    geometry, library = _deck("iaea2d").build(subdivide=4)
    model = openndm.Model(geometry, library, benchmark_settings())
    error = pcm(model.solve(kernel=kernel).k_eff, IAEA_2D_REFERENCE)
    assert abs(error) < REFINED_2D_PCM, f"{kernel}: {error:+.2f} pcm"


@pytest.mark.parametrize("kernel", ["nem", "sanm"])
def test_iaea_2d_assembly_powers_match_the_published_map(kernel):
    """Every assembly against ANL-7416, which an eigenvalue cannot stand in for."""
    deck = _deck("iaea2d")
    subdivide = 4
    geometry, library = deck.build(subdivide=subdivide)
    result = openndm.Model(geometry, library, benchmark_settings()).solve(kernel=kernel)
    power = deck.assembly_power(result, subdivide)
    published = deck.published_assembly_power()
    assert np.array_equal(power > 0, published > 0)
    assert published[0, 0] == pytest.approx(0.7456, abs=2.0e-4)
    np.testing.assert_allclose(power, published, rtol=ASSEMBLY_POWER_TOLERANCE)


@pytest.mark.slow
def test_iaea_2d_converges_under_refinement():
    """Refining must not walk the answer away from the reference."""
    deck = _deck("iaea2d")
    errors = []
    for sub in (2, 4, 8):
        geometry, library = deck.build(subdivide=sub)
        errors.append(pcm(_solve(geometry, library).k_eff, IAEA_2D_REFERENCE))
    assert all(abs(e) < 10.0 for e in errors), errors
    assert abs(errors[-1] - errors[-2]) < 1.0, errors


def test_iaea_2d_power_distribution_is_physical():
    geometry, library = _deck("iaea2d").build(subdivide=1)
    radial = _solve(geometry, library).radial_power()
    powered = radial > 0
    area = np.outer(geometry.dy, geometry.dx)
    assert np.average(radial[powered], weights=area[powered]) == pytest.approx(1.0)
    compositions = np.where(IAEA_RADIAL_MAP == 0, -1, IAEA_RADIAL_MAP - 1)
    rodded = compositions == 2
    fuel = np.isin(compositions, [0, 1])
    assert radial[rodded].mean() < radial[fuel].mean()
    assert radial[rodded].max() < 1.0


def test_iaea_3d_sanm_reproduces_the_reference():
    geometry, library = _deck("iaea3d").build(dz_target=20.0)
    result = _solve(geometry, library)
    error = pcm(result.k_eff, IAEA_3D_REFERENCE)
    assert abs(error) < ACCEPTANCE_PCM, f"{error:+.1f} pcm from the reference"


def test_iaea_3d_axial_mesh_converges():
    deck = _deck("iaea3d")
    coarse = _solve(*deck.build(dz_target=20.0)).k_eff
    fine = _solve(*deck.build(dz_target=10.0)).k_eff
    assert abs(pcm(fine, coarse)) < 50.0, (coarse, fine)
    assert abs(pcm(fine, IAEA_3D_REFERENCE)) < ACCEPTANCE_PCM


@pytest.mark.slow
@pytest.mark.parametrize("kernel", ["nem", "sanm"])
def test_iaea_3d_refined_nodal_solve_lands_on_the_reference(kernel):
    geometry, library = _deck("iaea3d").build(dz_target=10.0, subdivide=2)
    error = pcm(_solve(geometry, library, kernel).k_eff, IAEA_3D_REFERENCE)
    assert abs(error) < REFINED_3D_PCM, f"{kernel}: {error:+.1f} pcm"


def test_iaea_3d_partial_rod_tip_lands_on_a_plane_boundary():
    """Smearing a rod tip across a node is worth tens of pcm.

    It shows up as an axial mesh that refuses to converge monotonically, which
    is easy to mistake for a solver problem.
    """
    deck = _deck("iaea3d")
    for dz_target in (20.0, 10.0, 5.0, 4.0):
        dz, n_below_tip = deck.axial_mesh(dz_target)
        height_below_tip = sum(dz[1 : 1 + n_below_tip])
        assert height_below_tip == pytest.approx(PARTIAL_ROD_TIP_HEIGHT), dz_target
        assert sum(dz[1:-1]) == pytest.approx(CORE_HEIGHT)


def test_iaea_3d_rods_are_where_the_specification_draws_them():
    """ANL-7416 Supplement 2, Problem 11, Figs. 1 and 2.

    The rods of the radial map run the full height of the core. The partial
    rod spans z = 280 to 360 cm. All of them pass through the top reflector.
    """
    geometry, _ = _deck("iaea3d").build(dz_target=20.0)
    lattice = geometry.expand(geometry.compositions.astype(float), fill=-1.0)
    middle = np.cumsum(geometry.dz) - np.asarray(geometry.dz) / 2.0

    full_rods = IAEA_RADIAL_MAP == 1 + IAEA_ORDER.index("fuel_2_rodded")
    partial_rod = np.zeros_like(full_rods)
    partial_rod[PARTIAL_ROD_POSITION] = True
    in_core = (middle > AXIAL_REFLECTOR) & (middle < AXIAL_REFLECTOR + CORE_HEIGHT)
    partial_rod_tip = 280.0

    for z, active, plane in zip(middle, in_core, lattice, strict=True):
        rodded_fuel = plane == IAEA_ORDER.index("fuel_2_rodded")
        rodded_reflector = plane == IAEA_ORDER.index("reflector_rodded")
        inserted = full_rods | (partial_rod & (z > partial_rod_tip))
        above_the_core = z > AXIAL_REFLECTOR + CORE_HEIGHT
        assert np.array_equal(rodded_fuel, inserted & active), z
        assert np.array_equal(rodded_reflector, inserted & above_the_core), z


def test_iaea_3d_axial_profile_is_bottom_peaked():
    """The partial rod enters from the top and pushes the power down."""
    geometry, library = _deck("iaea3d").build(dz_target=20.0)
    axial = _solve(geometry, library).axial_power()
    assert axial[0] == 0.0 and axial[-1] == 0.0
    peak = int(np.argmax(axial))
    midplane = (len(axial) - 1) / 2.0
    assert 1 < peak < midplane, (peak, midplane, axial)


def test_analytic_deck_reports_the_exact_reference():
    assert _deck("analytic").analytic() == pytest.approx(1.205387388, abs=1.0e-8)


def test_biblis_2d_sanm_reproduces_the_reference():
    """The deck is parsed from its source, not transcribed.

    An earlier attempt at this benchmark was written from memory and not
    shipped: the map used five of the eight compositions and put fuel where
    the reflector belongs, and the reference it was written against was
    1.02513 rather than the 1.02511 the source deck states. Both wrong, and
    tuning the first to reproduce the second would have looked like a pass.
    """
    deck = _deck("biblis2d")
    geometry, library = deck.build()
    error = pcm(_solve(geometry, library).k_eff, deck.PUBLISHED_K_EFF)
    assert abs(error) < ACCEPTANCE_PCM, f"SANM is {error:+.1f} pcm from the reference"


@pytest.mark.parametrize("kernel", ["fdm", "nem", "sanm"])
def test_biblis_2d_all_kernels_reproduce_the_reference_when_refined(kernel):
    deck = _deck("biblis2d")
    geometry, library = deck.build(subdivide=2)
    error = pcm(_solve(geometry, library, kernel).k_eff, deck.PUBLISHED_K_EFF)
    assert abs(error) < ACCEPTANCE_PCM, f"{kernel} is {error:+.1f} pcm"


def test_biblis_map_uses_every_composition():
    """The failure mode of the transcribed deck, asserted against directly.

    Eight compositions are defined and eight must appear. The map written
    from memory used five, which is the kind of thing that survives every
    check except comparing against the source.
    """
    deck = _deck("biblis2d")
    present = {int(v) for v in np.unique(deck.NODE_MAP) if v != 0}
    assert present == set(range(1, len(deck.COMPOSITIONS) + 1)), (
        f"map uses compositions {sorted(present)} of {len(deck.COMPOSITIONS)} defined"
    )


def test_biblis_symmetry_faces_carry_the_half_width_assemblies():
    """West and north are the symmetry cuts, so the map must be oriented.

    If the map were flipped the half-width assemblies would sit on the outer
    faces instead, which changes the core size without changing the node
    count.
    """
    deck = _deck("biblis2d")
    core = deck.NODE_MAP
    north_west, south_east = core[-1, 0], core[0, -1]
    first_fuel, outside_the_core = 1, 0
    assert north_west == first_fuel
    assert south_east == outside_the_core


def _lmw():
    return _deck("lmw")


def test_lmw_map_puts_fuel_on_the_symmetry_corner():
    """The map is printed north row first, so reading it in order inverts it.

    Getting this backwards puts the reflector where the core centre belongs
    and leaves the half-width assemblies on the vacuum faces instead of the
    symmetry cuts. It is the same convention the BIBLIS deck needed, and it
    is asserted rather than assumed because a flipped core still runs.
    """
    lmw = _lmw()
    core = lmw.node_map()
    middle = core[len(core) // 2]
    assert middle[0, 0] == 1, "inner core belongs on the south-west corner"
    assert middle[-1, -1] == 0, "the north-east corner is outside the core"
    assert (core[0] == core[-1]).all(), "both axial ends are reflector planes"


def test_lmw_symmetry_cuts_are_the_reflective_faces():
    lmw = _lmw()
    assert lmw.BOUNDARIES["x_min"] == "reflective"
    assert lmw.BOUNDARIES["y_min"] == "reflective"
    assert lmw.BOUNDARIES["x_max"] == "vacuum"
    assert lmw.BOUNDARIES["y_max"] == "vacuum"


def test_lmw_banks_reach_only_the_inner_core_and_the_reflector():
    """Every rodded column is inner core, which is why only it has increments.

    A bank that reached the outer core would need a rodded counterpart for it,
    and the deck gives none; an unsubstituted node looks exactly like a
    correctly withdrawn one, so this is checked rather than discovered.
    """
    lmw = _lmw()
    assert lmw.rod_bases() == [0, 2]
    nonzero = [
        index
        for index, delta in enumerate(lmw.ROD_DELTA)
        if any(any(v) for v in delta.values())
    ]
    assert nonzero == [0]


def test_lmw_bank_columns_match_the_deck():
    lmw = _lmw()
    assert int((lmw.BANK_MAP == 1).sum()) == 5
    assert int((lmw.BANK_MAP == 2).sum()) == 4


def test_lmw_rod_schedule_follows_the_deck():
    lmw = _lmw()
    _, _, rods = lmw.build()
    schedule = openndm.RodSchedule(rods, lmw.motion())
    expected = {
        0.0: (180.0, 100.0),
        7.5: (180.0, 122.5),
        80.0 / 3.0: (122.5, 180.0),
        47.5: (60.0, 180.0),
        60.0: (60.0, 180.0),
    }
    for time, (bank_1, bank_2) in expected.items():
        assert schedule.positions(time) == pytest.approx(
            {"bank_1": bank_1, "bank_2": bank_2}
        )


def test_lmw_steady_state_is_near_critical():
    """An operating core, so the initial state has to be close to critical."""
    lmw = _lmw()
    geometry, library, rods = lmw.build()
    model = openndm.Model(geometry, library, openndm.Settings(verbosity=0))
    rods.insert(openndm.RodSchedule(rods, lmw.motion()).positions(0.0))
    model.refresh()
    k_eff = rods.converge_cusping(model).k_eff
    assert abs(pcm(k_eff, 1.0)) < 500.0, k_eff


def test_lmw_withdrawing_adds_reactivity_and_inserting_removes_it():
    """The sign of every bank, which a flipped axis would silently invert."""
    lmw = _lmw()
    geometry, library, rods = lmw.build()
    model = openndm.Model(geometry, library, openndm.Settings(verbosity=0))

    def k_at(bank_1, bank_2):
        rods.insert({"bank_1": bank_1, "bank_2": bank_2})
        model.refresh()
        return rods.converge_cusping(model).k_eff

    initial = k_at(180.0, 100.0)
    withdrawn = k_at(180.0, 180.0)
    inserted = k_at(60.0, 180.0)
    assert withdrawn > initial, (withdrawn, initial)
    assert inserted < withdrawn, (inserted, withdrawn)


@pytest.mark.slow
def test_lmw_power_rises_then_falls():
    """The shape of the transient, which is what the scenario is designed for.

    Bank 2 withdraws from the start and bank 1 only begins inserting at
    7.5 s, so the power rises first; bank 1 overtakes it and the power ends
    below where it started. The peak is 1.7247 for any step up to 1 s, as long
    as every step is iterated to its tolerance.
    """
    lmw = _lmw()
    geometry, library, rods = lmw.build()
    model = openndm.Model(geometry, library, openndm.Settings(verbosity=0))
    _, history = lmw.run(model, rods, dt=1.0, total=40.0)
    time, power = history[:, 0], history[:, 1]

    peak = int(np.argmax(power))
    assert 10.0 < time[peak] < 30.0, time[peak]
    assert power[peak] == pytest.approx(1.7247, rel=2.0e-3), power[peak]
    assert power[-1] < 1.0, power[-1]
    rising = power[: peak + 1]
    assert np.all(np.diff(rising) > 0.0), "power should rise monotonically first"


def _assembly_power():
    spec = importlib.util.spec_from_file_location(
        "assembly_power", BENCHMARKS / "assembly_power.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("problem", ["iaea3d", "biblis2d"])
def test_the_published_power_maps_average_to_one(problem):
    deck = _assembly_power()
    _, octant, widths = deck.PROBLEMS[problem]
    power = deck.full_map(octant, widths.size)
    average = deck.core_average(power, np.outer(widths, widths))
    assert average == pytest.approx(1.0, abs=1.0e-3)


@pytest.mark.parametrize(
    ("problem", "subdivide", "limit_percent"),
    [("biblis2d", 2, 0.15), ("iaea3d", 2, 1.0)],
)
def test_assembly_powers_match_the_published_map(problem, subdivide, limit_percent):
    row = _assembly_power().compare(problem, subdivide, 20.0, "sanm")
    assert row["E_A_without_doubtful_percent"] < limit_percent
