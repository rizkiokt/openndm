#!/usr/bin/env python3
"""What sets the ejected worth at full power: thermal fields, kernel, shape.

``fields`` replaces converged thermal fields by their fuel average and solves
the worth again at the same boron. ``kernels`` solves the worth with every
kernel on the thermal fields SANM converges to. ``importance`` follows the
ejection with the thermal fields held, and weights the neutron production with
the initial adjoint flux.

Run with ``python worth_study.py kernels --case A2 --radial 4 --output a2.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import neacrp_reference as reference
import numpy as np
from common import solver_revision
from study import EJECTION_TIME, WITHDRAWN, Core, Options, pcm

import openndm

IMPORTANCE_STEP = 0.0025
"""Step of the ejection without feedback, s."""

IMPORTANCE_END = 0.15
"""End of the ejection without feedback, s."""


def worth(core: Core, kernel: str) -> dict:
    """Ejected worth at the thermal fields the core holds now."""
    eigenvalues = []
    for place in (core.restore, core.eject):
        place()
        core.write_library()
        core.model.refresh()
        eigenvalues.append(core.model.solve(kernel=kernel).k_eff)
    core.restore()
    k_in, k_out = eigenvalues
    return {"k_in": k_in, "k_out": k_out, "worth_pcm": pcm(k_in, k_out)}


def uniform_fields(core: Core) -> dict:
    """Worth with chosen thermal fields flat at their fuel average."""
    converged = core.state
    weights = np.asarray(core.geometry.volumes) * core.fuelled
    flat = [np.full_like(field, np.average(field, weights=weights))
            for field in converged]
    doppler, moderator, density = converged
    variants = {
        "converged": converged,
        "uniform Doppler": (flat[0], moderator, density),
        "uniform moderator": (doppler, flat[1], flat[2]),
        "uniform": tuple(flat),
    }
    out = {}
    for name, fields in variants.items():
        core.state = fields
        out[name] = worth(core, "sanm")
    core.state = converged
    return out


def every_kernel(core: Core) -> dict:
    """Worth with each kernel, or why one of them failed."""
    out = {}
    for kernel in ("fdm", "nem", "sanm"):
        try:
            out[kernel] = worth(core, kernel)
        except openndm.exceptions.ConvergenceError as error:
            out[kernel] = {"failed": str(error)}
    return out


def importance(core: Core, update: bool) -> dict:
    """Total and importance-weighted production of an ejection, no feedback.

    Rows of ``history`` hold the time, s, then the fission power, the neutron
    production and the production weighted with the initial fast adjoint flux,
    each over its initial value.
    """
    core.restore()
    core.write_library()
    model = openndm.Model(core.geometry, core.library, core.settings)
    model.solve()
    adjoint = model.solve_adjoint()
    weight = np.array(adjoint.flux)[:, 0]
    forward = model.solve()
    volumes = np.asarray(core.geometry.volumes)
    transient = model.start_transient(
        theta=1.0,
        max_step_iterations=20000,
        step_tolerance=1.0e-9,
        transient_nodal_update=update,
        nodal_update_interval=20 if update else 1,
    )

    def scores() -> np.ndarray:
        nu_fission = np.array(
            [core.library.composition(i).nu_fission for i in range(volumes.size)]
        )
        production = volumes * np.sum(nu_fission * transient.flux, axis=1)
        return np.array(
            [transient.fission_power.sum(), production.sum(), weight @ production]
        )

    initial = scores()
    start = core.card["positions"][core.ejected]
    history = [[0.0, 1.0, 1.0, 1.0]]
    for index in range(1, round(IMPORTANCE_END / IMPORTANCE_STEP) + 1):
        now = index * IMPORTANCE_STEP
        travelled = min(now / EJECTION_TIME, 1.0)
        core.positions[core.ejected] = start + (WITHDRAWN - start) * travelled
        core.write_library()
        transient.step(IMPORTANCE_STEP)
        history.append([now, *(scores() / initial)])
    core.restore()
    return {
        "updated_coupling": update,
        "k_forward": forward.k_eff,
        "k_adjoint": adjoint.k_eff,
        "history": history,
    }


STUDIES = {
    "fields": uniform_fields,
    "kernels": every_kernel,
    "importance": lambda core: [importance(core, update) for update in (False, True)],
}
"""What each command runs on the critical core."""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="+", choices=(*STUDIES,))
    parser.add_argument("--case", choices=("A2", "B2", "C2"), required=True)
    parser.add_argument("--mesh", default="base")
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--radial", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    options = Options(
        args.case, mesh=args.mesh, split=args.split, radial=args.radial
    )
    core = Core(options)
    search = core.search_boron(
        reference.INITIAL_STEADY_STATE[args.case]["boron_ppm"]
    )
    record = {
        "options": vars(options),
        "solver_revision": solver_revision(),
        "nodes": core.geometry.n_nodes,
        "fuel_layers": core.fuel_layers,
        "boron_ppm": search.boron,
        "k_eff": search.result.k_eff,
        **{study: STUDIES[study](core) for study in args.study},
    }
    print(f"{record['options']} {core.fuel_layers} layers {search.boron:.4f} ppm")
    for study in args.study:
        if study == "importance":
            for run in record[study]:
                ended = next(
                    row for row in run["history"] if row[0] >= EJECTION_TIME - 1.0e-9
                )
                print(f"importance updated={run['updated_coupling']} {ended}")
        else:
            print(study, json.dumps(record[study], indent=1))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
