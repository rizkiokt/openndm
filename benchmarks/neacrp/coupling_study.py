#!/usr/bin/env python3
"""Size and place of the coupling correction in iterations that fail.

Solves the initial NEACRP core from a flat guess, stops it after a growing
number of outer iterations and records the largest ``|dhat| / dtilde`` on the
interior surfaces each time. The solver is deterministic from a flat guess, so
the stops sample one iteration history.

The thermal state is the one SANM converges to on the same planes, or the
hot zero power state with ``--state cold``.

Run with ``python coupling_study.py A2 --mesh inserted --split 2 --kernel nem``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import neacrp_build as build
import numpy as np
from study import Core, Options, tight_settings

import openndm

STOPS = (1, 2, 3, 5, 10, 15, 16, 17, 18, 20, 30, 50, 100, 200, 500, 1000, 2000)
"""Outer iteration counts the history is sampled at."""


def largest_ratio(core: Core, model: openndm.Model, limit: float) -> dict:
    """Largest interior ``|dhat| / dtilde``, and where it sits.

    The ``fuel`` entry covers the faces between two fuelled nodes only.
    """
    dtilde, dhat = model.coupling_coefficients()
    surfaces = model.geometry._g.surfaces
    interior = np.array([s.lo >= 0 and s.hi >= 0 for s in surfaces])
    ratio = np.zeros_like(dhat)
    ratio[interior] = np.abs(dhat[interior]) / dtilde[interior]
    fuelled = ~np.isin(core.base, build.REFLECTOR)
    inside = np.array(
        [s.lo >= 0 and s.hi >= 0 and fuelled[s.lo] and fuelled[s.hi] for s in surfaces]
    )
    return {
        **place(model, ratio),
        "fuel": place(model, np.where(inside[:, None], ratio, 0.0)),
        "at_limit": int(np.sum(ratio >= limit * (1.0 - 1.0e-9))),
        "above_one": int(np.sum(ratio > 1.0)),
    }


def place(model: openndm.Model, ratio: np.ndarray) -> dict:
    """Value and position of the largest entry, ``(n_surfaces, n_groups)``."""
    index, group = np.unravel_index(np.argmax(ratio), ratio.shape)
    surface = model.geometry._g.surfaces[index]
    nodes = model.geometry._g.nodes
    pair = [nodes[surface.lo], nodes[surface.hi]]
    edges = np.r_[0.0, np.cumsum(model.geometry.dz)]
    return {
        "max_ratio": float(ratio.max()),
        "group": int(group) + 1,
        "axis": "xyz"[int(surface.axis)],
        "lower_node_ijk": [int(v) for v in pair[0].ijk],
        "upper_node_ijk": [int(v) for v in pair[1].ijk],
        "height_cm": float(edges[pair[1].ijk[2]]),
        "layers_cm": [float(node.width[2]) for node in pair],
    }


def sample(core: Core, kernel: str, limit: float, stops: tuple[int, ...]) -> dict:
    """Follow one iteration to convergence, breakdown or the last stop."""
    history = []
    outcome = {"kernel": kernel, "dhat_limit": limit, "outcome": "iteration limit"}
    for stop in stops:
        settings = tight_settings(kernel=kernel, dhat_limit=limit, max_outer=stop)
        model = openndm.Model(core.geometry, core.library, settings)
        entry = {"outer": stop}
        finished = None
        try:
            result = model.solve()
            finished = "converged"
            entry.update(outer=result.outer_iterations, k_eff=result.k_eff)
        except openndm.exceptions.ConvergenceError as error:
            entry.update(outer=error.iterations, residual=error.residual)
            if error.iterations < stop or "collapsed" in str(error):
                finished = str(error)
        entry.update(largest_ratio(core, model, limit))
        history.append(entry)
        if finished:
            outcome["outcome"] = finished
            break
    outcome["history"] = history
    outcome["largest_seen"] = max(entry["max_ratio"] for entry in history)
    return outcome


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--mesh", default="inserted")
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--kernel", default="nem")
    parser.add_argument("--limit", type=float, nargs="+", default=[1.0, 10.0])
    parser.add_argument("--boron", type=float, required=True, help="ppm")
    parser.add_argument("--state", choices=("coupled", "cold"), default="coupled")
    parser.add_argument("--state-limit", type=float, default=10.0)
    parser.add_argument("--stops", type=int, nargs="+", default=STOPS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    options = Options(
        args.case, mesh=args.mesh, split=args.split, dhat_limit=args.state_limit
    )
    core = Core(options)
    core.ppm = args.boron
    core.write_library()
    if args.state == "coupled":
        core.coupled()
    record = {
        "options": vars(options),
        "state": args.state,
        "boron_ppm": args.boron,
        "fuel_layers": core.fuel_layers,
        "thinnest_layer_cm": min(core.widths),
        "runs": [sample(core, args.kernel, x, tuple(args.stops)) for x in args.limit],
    }
    for run in record["runs"]:
        last = run["history"][-1]
        fuel = last["fuel"]
        print(
            f"{args.case} {core.fuel_layers} layers {run['kernel']} "
            f"limit {run['dhat_limit']:g}: {run['outcome']} at outer "
            f"{last['outer']}, last ratio {last['max_ratio']:.4g}, "
            f"largest {run['largest_seen']:.4g}, group {last['group']} "
            f"{last['axis']} face at z={last['height_cm']:.2f} cm between layers "
            f"{last['layers_cm'][0]:.3f} and {last['layers_cm'][1]:.3f} cm, "
            f"{last['at_limit']} at the limit; in the fuel {fuel['max_ratio']:.4g}, "
            f"group {fuel['group']} {fuel['axis']} face at z={fuel['height_cm']:.2f} cm"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
