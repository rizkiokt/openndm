#!/usr/bin/env python3
"""IAEA 3D PWR benchmark, quarter core, two groups.

ANL-7416 Supplement 2, Problem 11. The 2D radial map extruded to 380 cm: a
20 cm bottom reflector, 340 cm of active core, and a 20 cm top reflector, with
no incoming current on any outer face.

The rods the radial map carries are fully inserted, from the top of the core
to the bottom. One more assembly, on the diagonal, holds a partial rod
inserted 80 cm from the top, z = 280 to 360 cm. Every rod continues through
the top reflector as the rodded reflector material.

The axial mesh always places the rod tip exactly on a plane boundary. Smearing
a rod tip across a node is worth tens of pcm and shows up as an axial mesh
that refuses to converge monotonically.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from common import (
    AXIAL_REFLECTOR,
    CORE_HEIGHT,
    IAEA_BOUNDARIES,
    IAEA_ORDER,
    IAEA_WIDTHS,
    PARTIAL_ROD_POSITION,
    PARTIAL_ROD_TIP_HEIGHT,
    benchmark_settings,
    check_radial_map,
    iaea_library,
    radial_map_to_compositions,
    report,
)

import openndm

PUBLISHED_K_EFF = 1.02903
"""Published reference eigenvalue for the benchmark as specified."""

FUEL_2_RODDED = IAEA_ORDER.index("fuel_2_rodded")
REFLECTOR = IAEA_ORDER.index("reflector")
REFLECTOR_RODDED = IAEA_ORDER.index("reflector_rodded")


def axial_mesh(dz_target: float = 20.0) -> tuple[list[float], int]:
    """Axial widths with the partial rod's tip on a plane boundary.

    Parameters
    ----------
    dz_target : float, optional
        Target node height in cm. Each section takes the nearest whole number
        of equal planes.

    Returns
    -------
    dz : list of float
        Plane heights in cm, bottom to top, both reflectors included.
    n_below_tip : int
        Active planes below the tip.
    """
    below = PARTIAL_ROD_TIP_HEIGHT
    above = CORE_HEIGHT - PARTIAL_ROD_TIP_HEIGHT
    n_below = max(1, round(below / dz_target))
    n_above = max(1, round(above / dz_target))
    dz = (
        [AXIAL_REFLECTOR]
        + [below / n_below] * n_below
        + [above / n_above] * n_above
        + [AXIAL_REFLECTOR]
    )
    return dz, n_below


def build(dz_target: float = 20.0, subdivide: int = 1):
    """Stack the reflectors and the two core layers.

    Parameters
    ----------
    dz_target : float, optional
        Target axial node height in cm.
    subdivide : int, optional
        Radial nodes per assembly along each axis.

    Returns
    -------
    geometry : openndm.Geometry
    library : openndm.XSLibrary
    """
    check_radial_map()
    below_tip = radial_map_to_compositions()
    above_tip = below_tip.copy()
    above_tip[PARTIAL_ROD_POSITION] = FUEL_2_RODDED

    outside = below_tip == openndm.INACTIVE
    bottom_reflector = np.where(outside, openndm.INACTIVE, REFLECTOR)
    top_reflector = np.where(
        above_tip == FUEL_2_RODDED, REFLECTOR_RODDED, bottom_reflector
    )

    dz, n_below = axial_mesh(dz_target)
    n_above = len(dz) - 2 - n_below
    core = np.stack(
        [bottom_reflector]
        + [below_tip] * n_below
        + [above_tip] * n_above
        + [top_reflector]
    )

    geometry = openndm.Geometry.from_lattice(
        core,
        pitch=20.0,
        dx=IAEA_WIDTHS,
        dy=IAEA_WIDTHS,
        dz=dz,
        subdivide=(subdivide, subdivide, 1),
        boundaries={**IAEA_BOUNDARIES, "z_min": "vacuum", "z_max": "vacuum"},
        outside="vacuum",
    )
    return geometry, iaea_library()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dz", type=float, default=20.0, help="target axial node height [cm]"
    )
    parser.add_argument("--subdivide", type=int, default=1)
    parser.add_argument("--statepoint", type=Path, default=None)
    args = parser.parse_args()

    geometry, library = build(args.dz, args.subdivide)
    settings = benchmark_settings()
    nz = geometry.shape[0]
    print(
        f"IAEA-3D: {geometry.n_nodes} nodes, {nz} axial planes, "
        f"partial rod tip {PARTIAL_ROD_TIP_HEIGHT:.0f} cm above the core bottom"
    )

    result = None
    for kernel in ("fdm", "nem", "sanm"):
        model = openndm.Model(geometry, library, settings)
        result = model.solve(kernel=kernel)
        report(f"IAEA-3D dz={args.dz:g}", result, PUBLISHED_K_EFF)

    axial = result.axial_power()
    print("\naxial power profile (SANM):")
    peak = max(axial.max(), 1e-12)
    for k, value in enumerate(axial):
        bar = "#" * round(40 * value / peak)
        print(f"  plane {k:2d}  {value:6.4f}  {bar}")

    if args.statepoint:
        model = openndm.Model(geometry, library, settings)
        openndm.write_statepoint(args.statepoint, model.solve(), model)
        print(f"\nwrote {args.statepoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
