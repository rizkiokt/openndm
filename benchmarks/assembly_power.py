#!/usr/bin/env python3
"""Assembly powers of IAEA-3D and BIBLIS-2D against published maps.

``E_A`` is the largest absolute difference between a computed and a reference
assembly power relative to the reference, over the fuelled assemblies.

Run with ``python assembly_power.py --problem iaea3d --output iaea3d.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from common import IAEA_WIDTHS, benchmark_settings, solver_revision

import openndm

HERE = Path(__file__).resolve().parent

IAEA3D_POWER = [
    [0.729, 1.281, 1.422, 1.193, 0.610, 0.953, 0.959, 0.777],
    [1.397, 1.432, 1.291, 1.072, 1.055, 0.976, 0.757],
    [1.368, 1.311, 1.181, 1.089, 1.000, 0.711],
    [1.178, 0.972, 0.923, 0.866],
    [0.476, 0.700, 0.611],
    [0.597],
]
"""Axially averaged assembly power, core average 1.

ANL-7416 Supplement 2, solution 11-A1-1, Table 3, extrapolated column, page
288. Row ``j`` starts on the diagonal, at column ``j``.
"""

BIBLIS_POWER = [
    [1.091, 1.101, 1.242, 1.220, 1.081, 0.982, 1.094, 1.014],
    [1.117, 1.134, 1.223, 1.067, 1.031, 1.071, 0.970],
    [1.122, 1.105, 1.120, 0.923, 0.930, 0.824],
    [1.160, 1.038, 0.950, 0.765, 0.545],
    [1.122, 0.992, 0.874],
    [1.199, 0.684],
]
"""Assembly power, core average 1, from the core centre outwards.

Mueller and Weiss, Ann. Nucl. Energy 18 (1991) 535, as reprinted in Figure 10
of J. Tek. Reaktor Nukl. 20 (2018) 111. Read from the reprint and not from the
original. Its lower triangle repeats the upper one except for 1.088 against
1.081 at (4, 0) and 1.039 against 1.038 at (4, 3); the upper one is used.
"""

DOUBTFUL = {"iaea3d": [], "biblis2d": [(0, 4), (4, 0)]}
"""Assemblies whose two printed reference values disagree by over 0.1%."""


def full_map(rows: list[list[float]], size: int) -> np.ndarray:
    """Unfold a diagonal octant into a symmetric ``(size, size)`` quarter map."""
    power = np.zeros((size, size))
    for j, row in enumerate(rows):
        for i, value in enumerate(row, start=j):
            power[j, i] = power[i, j] = value
    return power


def load_deck(name: str) -> ModuleType:
    """Import one benchmark's ``run.py`` under its own name."""
    spec = importlib.util.spec_from_file_location(name, HERE / name / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def core_average(power: np.ndarray, area: np.ndarray) -> float:
    """Area-weighted mean over the fuelled assemblies."""
    fuel = power > 0.0
    return float(np.average(power[fuel], weights=area[fuel]))


def iaea3d_case(subdivide: int, dz: float) -> tuple:
    geometry, library = load_deck("iaea3d").build(dz, subdivide)

    def assemblies(result: openndm.Result) -> np.ndarray:
        size = len(IAEA_WIDTHS)
        nodes = result.radial_power().reshape(size, subdivide, size, subdivide)
        return nodes.mean(axis=(1, 3))

    return geometry, library, assemblies


def biblis_case(subdivide: int, dz: float) -> tuple:
    geometry, library = load_deck("biblis2d").build(subdivide)

    def assemblies(result: openndm.Result) -> np.ndarray:
        from_centre = result.radial_power()[::-1]
        edges = np.r_[0, np.arange(1, 18, 2)] * subdivide
        starts = edges[:-1]
        counts = np.diff(edges)
        summed = np.add.reduceat(from_centre, starts, axis=0)
        summed = np.add.reduceat(summed, starts, axis=1)
        return summed / np.outer(counts, counts)

    return geometry, library, assemblies


PROBLEMS = {
    "iaea3d": (iaea3d_case, IAEA3D_POWER, np.r_[0.5, np.ones(8)]),
    "biblis2d": (biblis_case, BIBLIS_POWER, np.r_[0.5, np.ones(8)]),
}


def compare(
    problem: str, subdivide: int, dz: float, kernel: str
) -> dict[str, object]:
    """Solve one mesh with one kernel and compare every assembly power."""
    case, octant, widths = PROBLEMS[problem]
    reference = full_map(octant, widths.size)
    area = np.outer(widths, widths)
    geometry, library, assemblies = case(subdivide, dz)
    settings = benchmark_settings(kernel=kernel, max_outer=5000)
    clock = time.perf_counter()
    result = openndm.Model(geometry, library, settings).solve()
    computed = assemblies(result)
    fuel = reference > 0.0
    if not np.array_equal(fuel, computed > 0.0):
        raise ValueError("the reference and the model fuel different assemblies")
    computed = computed / core_average(computed, area)
    error = np.zeros_like(reference)
    error[fuel] = computed[fuel] / reference[fuel] - 1.0
    certain = error.copy()
    for position in DOUBTFUL[problem]:
        certain[position] = 0.0
    worst = np.unravel_index(np.argmax(np.abs(error)), error.shape)
    return {
        "problem": problem,
        "solver_revision": solver_revision(),
        "kernel": kernel,
        "subdivide": subdivide,
        "dz_cm": dz,
        "nodes": geometry.n_nodes,
        "outer_iterations": int(result.outer_iterations),
        "k_eff": result.k_eff,
        "E_A_percent": 100.0 * float(np.abs(error).max()),
        "E_A_without_doubtful_percent": 100.0 * float(np.abs(certain).max()),
        "rms_percent": 100.0 * float(np.sqrt(np.mean(error[fuel] ** 2))),
        "worst_assembly": [int(index) for index in worst],
        "reference_core_average": core_average(reference, area),
        "power": computed.round(5).tolist(),
        "wall_s": time.perf_counter() - clock,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=tuple(PROBLEMS), required=True)
    parser.add_argument("--subdivide", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--dz", type=float, nargs="+", default=[20.0])
    parser.add_argument("--kernel", nargs="+", default=["fdm", "nem", "sanm"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = []
    for subdivide in args.subdivide:
        for dz in args.dz:
            for kernel in args.kernel:
                row = compare(args.problem, subdivide, dz, kernel)
                rows.append(row)
                print(
                    f"{args.problem} sub={subdivide} dz={dz:g} {kernel:4s} "
                    f"k={row['k_eff']:.6f} E_A={row['E_A_percent']:.3f}% "
                    f"certain={row['E_A_without_doubtful_percent']:.3f}% "
                    f"rms={row['rms_percent']:.3f}% at {row['worst_assembly']} "
                    f"{row['wall_s']:.1f} s",
                    flush=True,
                )
    print(f"reference core average {rows[0]['reference_core_average']:.5f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
