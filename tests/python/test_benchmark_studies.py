"""The sensitivity study drivers: meshes, peaks, coolant mass and the colorset."""

from __future__ import annotations

import importlib.util
import json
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


study = _load("neacrp", "study")
colorset = _load("openmc_colorset", "run")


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
