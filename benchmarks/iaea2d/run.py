#!/usr/bin/env python3
"""IAEA 2D PWR benchmark, quarter core, two groups.

The canonical coarse-mesh nodal verification problem, ANL-7416 Supplement 2
Problem 11-A2: 9x9 assemblies of 20 cm pitch, halved on the two reflective
symmetry faces, no incoming current on the outer reflector boundary, and an
axial buckling standing in for the third dimension.

Run with ``python run.py``; pass ``--subdivide N`` to refine radially.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from common import (
    IAEA_2D_BUCKLING,
    IAEA_BOUNDARIES,
    IAEA_WIDTHS,
    benchmark_settings,
    check_radial_map,
    iaea_library,
    radial_map_to_compositions,
    report,
)

import openndm

PUBLISHED_K_EFF = 1.029585
"""Reference eigenvalue, Mueller 1991 as stated in KOMODO's ``IAEA2D`` deck.

ANL-7416 gives 1.02959, extrapolated from finite difference.
"""

PUBLISHED_THERMAL_FLUX = [
    [3.120, 5.482, 6.085, 5.068, 2.552, 3.914, 3.911, 3.160],
    [6.006, 6.193, 5.503, 4.477, 4.336, 3.977, 3.079],
    [6.149, 5.630, 4.935, 4.480, 4.080, 2.896],
    [4.992, 4.047, 3.794, 3.540],
    [1.969, 2.869, 2.498],
    [2.448],
]
"""Assembly-average thermal flux of the fuel assemblies, arbitrary units.

ANL-7416 Supplement 2, solution 11-A2-1, Table 3, extrapolated column. Row
``j`` starts on the diagonal, at column ``j``; the map is symmetric about it.
"""


def published_assembly_power() -> np.ndarray:
    """Reference assembly power, normalised to a core average of 1.

    Thermal fission is the only power source and every fuel has the same
    fission cross section, so the power is the thermal flux renormalised.

    Returns
    -------
    ndarray, shape (9, 9)
        Dimensionless, 0 where there is no fuel.
    """
    power = np.zeros((len(IAEA_WIDTHS), len(IAEA_WIDTHS)))
    for j, row in enumerate(PUBLISHED_THERMAL_FLUX):
        for i, flux in enumerate(row, start=j):
            power[j, i] = power[i, j] = flux
    area = np.outer(IAEA_WIDTHS, IAEA_WIDTHS)
    return power / np.average(power[power > 0], weights=area[power > 0])


def assembly_power(result: openndm.Result, subdivide: int) -> np.ndarray:
    """Average the node power of a solve over each assembly.

    Returns
    -------
    ndarray, shape (9, 9)
        Dimensionless, 0 where there is no fuel.
    """
    n = len(IAEA_WIDTHS)
    nodes = result.radial_power().reshape(n, subdivide, n, subdivide)
    return nodes.mean(axis=(1, 3))


def build(subdivide: int = 1) -> tuple[openndm.Geometry, openndm.XSLibrary]:
    check_radial_map()
    radial = radial_map_to_compositions()
    core = radial[np.newaxis, :, :]
    geometry = openndm.Geometry.from_lattice(
        core,
        pitch=20.0,
        dx=IAEA_WIDTHS,
        dy=IAEA_WIDTHS,
        subdivide=(subdivide, subdivide, 1),
        boundaries={
            **IAEA_BOUNDARIES,
            "z_min": "reflective",
            "z_max": "reflective",
        },
        outside="vacuum",
    )
    return geometry, iaea_library(buckling=IAEA_2D_BUCKLING)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subdivide", type=int, default=1)
    parser.add_argument("--statepoint", type=Path, default=None)
    args = parser.parse_args()

    geometry, library = build(args.subdivide)
    settings = benchmark_settings()
    print(f"IAEA-2D: {geometry.n_nodes} nodes, {args.subdivide} node(s)/assembly")

    result = None
    for kernel in ("fdm", "nem", "sanm"):
        model = openndm.Model(geometry, library, settings)
        result = model.solve(kernel=kernel)
        report(f"IAEA-2D sub={args.subdivide}", result, PUBLISHED_K_EFF)

    radial = assembly_power(result, args.subdivide)
    print("\nradial assembly power (SANM):")
    for row in radial[::-1]:
        print("  " + " ".join("  .  " if v == 0 else f"{v:5.3f}" for v in row))
    reference = published_assembly_power()
    fuel = reference > 0
    worst = np.abs(radial[fuel] / reference[fuel] - 1.0).max()
    print(f"largest assembly power error against ANL-7416: {100 * worst:.2f}%")

    if args.statepoint:
        model = openndm.Model(geometry, library, settings)
        openndm.write_statepoint(args.statepoint, model.solve(), model)
        print(f"\nwrote {args.statepoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
