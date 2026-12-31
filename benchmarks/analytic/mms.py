#!/usr/bin/env python3
"""V-2: a manufactured two-group flux with upscattering, down to thin nodes.

A product of sines in a zero-flux cube solves the fixed-source problem exactly
once the source is chosen to match. The thermal group scatters back into the
fast group. A small ``--side`` makes the nodes thin, so that
``kappa^2 = Sigma_r h^2 / D`` falls where SANM sums its basis as a series.

Run with ``python mms.py --side 100 4 --nodes 4 8 16 32 64``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from common import solver_revision

import openndm

DIFFUSION = np.array([1.5, 0.4])
"""cm."""

ABSORPTION = np.array([0.01, 0.05])
"""1/cm."""

SCATTER = np.array([[0.0, 0.02], [0.03, 0.0]])
"""From row to column, 1/cm. Upscattering is 0.03 of a thermal removal of 0.08."""

NU_FISSION = np.array([0.0, 0.01])
"""1/cm."""

CHI = np.array([1.0, 0.0])
AMPLITUDE = np.array([1.0, 0.6])
KERNELS = ("fdm", "nem", "sanm")
FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")


def library() -> openndm.XSLibrary:
    """The one composition of the cube."""
    out = openndm.XSLibrary(2, 1)
    out.set_composition(
        0,
        D=DIFFUSION,
        absorption=ABSORPTION,
        nu_fission=NU_FISSION,
        kappa_fission=NU_FISSION,
        chi=CHI,
        scatter=SCATTER,
    )
    out.finalize(warn=False)
    return out


def source_amplitudes(side: float) -> np.ndarray:
    """Source of each group over the product of sines, ``(2,)``."""
    buckling = 3.0 * (math.pi / side) ** 2
    removal = ABSORPTION + SCATTER.sum(axis=1)
    gained = SCATTER.T @ AMPLITUDE + CHI * (NU_FISSION @ AMPLITUDE)
    return (DIFFUSION * buckling + removal) * AMPLITUDE - gained


def node_means(nodes: int) -> np.ndarray:
    """Node averages of the product of sines, ``(nodes**3,)``."""
    edges = np.linspace(0.0, math.pi, nodes + 1)
    axis = -np.diff(np.cos(edges)) / np.diff(edges)
    return np.einsum("k,j,i->kji", axis, axis, axis).ravel()


def kappa_squared(side: float, nodes: int) -> np.ndarray:
    """``Sigma_r h^2 / D`` of each group, ``(2,)``."""
    removal = ABSORPTION + SCATTER.sum(axis=1) - CHI * NU_FISSION
    return removal * (side / nodes) ** 2 / DIFFUSION


def solve(side: float, nodes: int, kernel: str) -> dict:
    """Relative L2 flux error of one kernel on one mesh."""
    geometry = openndm.Geometry.from_lattice(
        np.zeros((nodes, nodes, nodes), dtype=int),
        pitch=side / nodes,
        boundaries=dict.fromkeys(FACES, "zero_flux"),
    )
    shape = node_means(nodes)
    exact = np.outer(shape, AMPLITUDE)
    settings = openndm.Settings(
        kernel=kernel,
        verbosity=0,
        k_tolerance=1.0e-12,
        fission_source_tolerance=1.0e-11,
        inner_tolerance=1.0e-10,
        max_outer=5000,
    )
    clock = time.perf_counter()
    result = openndm.Model(geometry, library(), settings).solve_fixed_source(
        np.outer(shape, source_amplitudes(side))
    )
    error = np.asarray(result.flux) - exact
    return {
        "side_cm": side,
        "nodes_per_side": nodes,
        "kernel": kernel,
        "kappa_squared": kappa_squared(side, nodes).tolist(),
        "l2_error": float(np.linalg.norm(error) / np.linalg.norm(exact)),
        "l2_error_by_group": (
            np.linalg.norm(error, axis=0) / np.linalg.norm(exact, axis=0)
        ).tolist(),
        "outer_iterations": int(result.outer_iterations),
        "converged": bool(result.converged),
        "wall_s": time.perf_counter() - clock,
    }


def observed_orders(rows: list[dict]) -> list[float]:
    """Order of the error between successive meshes of one kernel and side."""
    return [
        math.log(coarse["l2_error"] / fine["l2_error"])
        / math.log(fine["nodes_per_side"] / coarse["nodes_per_side"])
        for coarse, fine in pairwise(rows)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=float, nargs="+", default=[100.0, 4.0])
    parser.add_argument("--nodes", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--kernel", nargs="+", default=KERNELS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    studies = []
    for side in args.side:
        for kernel in args.kernel:
            rows = [solve(side, nodes, kernel) for nodes in args.nodes]
            orders = observed_orders(rows)
            studies.append(
                {"side_cm": side, "kernel": kernel, "orders": orders, "rows": rows}
            )
            for row, order in zip(rows, [math.nan, *orders], strict=True):
                low, high = sorted(row["kappa_squared"])
                print(
                    f"L={side:g} cm n={row['nodes_per_side']:3d} {kernel:4s} "
                    f"error {row['l2_error']:.3e} order {order:5.2f} "
                    f"kappa^2 {low:.2e} to {high:.2e} "
                    f"{row['outer_iterations']} outers {row['wall_s']:.1f} s",
                    flush=True,
                )
    if args.output:
        record = {
            "solver_revision": solver_revision(),
            "D": DIFFUSION.tolist(),
            "absorption": ABSORPTION.tolist(),
            "scatter": SCATTER.tolist(),
            "nu_fission": NU_FISSION.tolist(),
            "chi": CHI.tolist(),
            "amplitude": AMPLITUDE.tolist(),
            "studies": studies,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
