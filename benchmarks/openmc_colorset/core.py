#!/usr/bin/env python3
"""A small two-dimensional core with a water reflector and vacuum outside.

Twenty-one of the colorset's 9x9 pin assemblies, twelve A and nine rodded B, in
a 5x5 square without its corners. One assembly width of water surrounds them.

``core`` runs OpenMC on the whole pin-resolved core. ``reflector`` runs it on
one assembly A beside the same water, which gives the reflector constants and
the current and flux at the interface. ``solve`` predicts the core from those
and from the isolated assemblies of ``run.py``, so no constant of the ordinary
two-step result has seen the core. ``core`` constants, tallied in it, show what
is left when that error is removed.

Run ``python core.py core 0 out/core_0.json`` and the same for ``reflector``
over the replicates, put the ``A`` and ``B`` runs of ``run.py`` beside them,
then ``python core.py solve out``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import run as colorset
from common import solver_revision

import openndm

LOADING = (
    "WWWWWWW",
    "WWABAWW",
    "WABABAW",
    "WBABABW",
    "WABABAW",
    "WWABAWW",
    "WWWWWWW",
)
"""Core map. It is its own mirror image, so the order of rows is immaterial."""

SIDE = len(LOADING)
SUBDIVIDE = 8
SEED = 900001


def transport(problem: str, replicate: int, particles: int, batches: int) -> dict:
    """One OpenMC run of the core or of the reflector problem."""
    import openmc
    import openmc.mgxs

    import openndm.gc

    lattices, materials = colorset.assembly_lattices()
    water = next(material for material in materials if material.name == "water")
    domains = {
        name: openmc.Universe(name=name, cells=[openmc.Cell(fill=lattice)])
        for name, lattice in lattices.items()
    }
    domains["W"] = openmc.Universe(name="W", cells=[openmc.Cell(fill=water)])
    pitch, height = colorset.WIDTH, colorset.HALF_HEIGHT
    bottom = openmc.ZPlane(-height, boundary_type="reflective")
    top = openmc.ZPlane(height, boundary_type="reflective")
    axial = +bottom & -top
    tallies = openmc.Tallies()
    mesh = openmc.RegularMesh()
    if problem == "core":
        half = 0.5 * SIDE * pitch
        box = openmc.model.RectangularPrism(
            2.0 * half, 2.0 * half, boundary_type="vacuum"
        )
        lattice = openmc.RectLattice()
        lattice.pitch = (pitch, pitch)
        lattice.lower_left = (-half, -half)
        lattice.universes = [[domains[name] for name in row] for row in LOADING]
        geometry = openmc.Geometry([openmc.Cell(fill=lattice, region=-box & axial)])
        used = list(domains.values())
        mesh.lower_left = (-half, -half, -height)
        mesh.upper_right = (half, half, height)
        mesh.dimension = (SIDE, SIDE, 1)
        source = openmc.stats.Box(mesh.lower_left, mesh.upper_right)
    else:
        half = 0.5 * pitch
        west = openmc.XPlane(-half, boundary_type="reflective")
        interface = openmc.XPlane(half)
        east = openmc.XPlane(half + pitch, boundary_type="vacuum")
        south = openmc.YPlane(-half, boundary_type="reflective")
        north = openmc.YPlane(half, boundary_type="reflective")
        strip = +south & -north & axial
        geometry = openmc.Geometry(
            [
                openmc.Cell(fill=domains["A"], region=+west & -interface & strip),
                openmc.Cell(fill=domains["W"], region=+interface & -east & strip),
            ]
        )
        used = [domains["W"]]
        mesh.lower_left = (-half, -half, -height)
        mesh.upper_right = (half, half, height)
        mesh.dimension = (1, 1, 1)
        source = openmc.stats.Box(mesh.lower_left, mesh.upper_right)
        slab = openmc.RegularMesh()
        slab.lower_left = (half, -half, -height)
        slab.upper_right = (
            half + colorset.SLAB_FRACTION * pitch, half, height
        )
        slab.dimension = (1, 1, 1)
        for name, edges in colorset.GROUP_EDGES.items():
            energy = openmc.EnergyFilter(edges)
            for score, where in (
                ("current", openmc.SurfaceFilter(interface)),
                ("flux", openmc.MeshFilter(slab)),
            ):
                tally = openmc.Tally(name=f"{score}{name}")
                tally.filters = [where, energy]
                tally.scores = [score]
                tallies.append(tally)
    power = openmc.Tally(name="power")
    power.filters = [openmc.MeshFilter(mesh)]
    power.scores = ["kappa-fission"]
    tallies.append(power)

    settings = openmc.Settings()
    settings.particles = particles
    settings.batches = batches
    settings.inactive = batches // 3
    settings.temperature = {"default": 600.0, "method": "interpolation"}
    offset = 0 if problem == "core" else 1000
    settings.seed = SEED + 10000 * replicate + offset
    settings.source = openmc.IndependentSource(
        space=source, constraints={"fissionable": True}
    )
    pins = openmc.RegularMesh()
    pins.lower_left, pins.upper_right = mesh.lower_left, mesh.upper_right
    pins.dimension = [
        count * colorset.PINS for count in mesh.dimension[:2]
    ] + [1]
    settings.entropy_mesh = pins
    model = openmc.Model(geometry, materials, settings, tallies)
    libraries = colorset.group_libraries(geometry, used, model.tallies)

    clock = time.perf_counter()
    with TemporaryDirectory() as work:
        path = model.run(cwd=work, output=False)
        with openmc.StatePoint(path) as statepoint:
            record = {
                "problem": problem,
                "openmc_version": openmc.__version__,
                "replicate": replicate,
                "seed": settings.seed,
                "particles": particles,
                "batches": batches,
                "inactive": settings.inactive,
                "k": statepoint.keff.n,
                "k_sigma": statepoint.keff.s,
                "entropy": statepoint.entropy.tolist(),
                "k_generation": statepoint.k_generation.tolist(),
            }
            if problem == "core":
                tally = statepoint.get_tally(name="power")
                powers = tally.mean.reshape(SIDE, SIDE)
                mean = powers[powers > 0.0].mean()
                record["powers"] = (powers / mean).tolist()
                sigma = tally.std_dev.reshape(SIDE, SIDE)
                record["power_sigma"] = (sigma / mean).tolist()
            for name, library in libraries.items():
                library.load_from_statepoint(statepoint)
                constants = openndm.gc.from_mgxs_library(library, domains=used)
                record[f"constants{name}"] = [
                    {
                        field: np.asarray(
                            getattr(constants.composition(index), field)
                        ).tolist()
                        for field in colorset.FIELDS
                    }
                    for index in range(len(used))
                ]
                if problem == "reflector":
                    area = pitch * 2.0 * height
                    volume = colorset.SLAB_FRACTION * pitch * area
                    for score, size in (("current", area), ("flux", volume)):
                        tally = statepoint.get_tally(name=f"{score}{name}")
                        record[f"{score}{name}"] = (
                            tally.mean.ravel()[::-1] / size
                        ).tolist()
    record["wall_s"] = time.perf_counter() - clock
    return record


def reflector_factors(constants: dict, current: list, flux: list) -> np.ndarray:
    """Discontinuity factors of the reflector at its interface, ``(G,)``.

    The transport flux at the interface over the flux diffusion gives there
    with the same current entering and vacuum behind one assembly width.
    """
    diffusion = np.array(constants["D"])
    groups = diffusion.size
    scatter = np.reshape(constants["scatter"], (groups, groups))
    off_diagonal = scatter - np.diag(np.diag(scatter))
    removal = np.array(constants["absorption"]) + off_diagonal.sum(axis=1)
    operator = (np.diag(removal) - off_diagonal.T) / diffusion[:, None]
    squares, modes = np.linalg.eig(operator)
    if np.any(squares.imag != 0.0) or squares.real.min() <= 0.0:
        raise ValueError("the reflector has an oscillating mode")
    modes = modes.real
    rates = np.sqrt(squares.real)
    decay = np.exp(-rates * colorset.WIDTH)
    gradient = diffusion[:, None] * modes * rates
    system = np.block(
        [
            [gradient, -gradient * decay],
            [(gradient - 0.5 * modes) * decay, -gradient - 0.5 * modes],
        ]
    )
    amplitude = np.linalg.solve(system, np.r_[current, np.zeros(groups)])
    entering, returning = amplitude[:groups], amplitude[groups:]
    return np.array(flux) / (modes @ (entering + decay * returning))


def solve_core(
    fuel: list[dict],
    water: dict,
    fuel_factors: list | None,
    water_factors: np.ndarray | None,
    subdivide: int = SUBDIVIDE,
) -> dict:
    """SANM solution of the core, with powers over the mean fuel assembly.

    A reflector factor applies only on faces that touch fuel, so every
    combination of such faces is a composition of its own.
    """
    groups = len(water["D"])
    library = openndm.XSLibrary(groups, 2 + 16)

    def write(index: int, entry: dict, factors: np.ndarray) -> None:
        fields = dict(entry)
        fields["scatter"] = np.reshape(fields["scatter"], (groups, groups))
        library.set_composition(index, **fields)
        library.set_adf(index, factors)

    for index, entry in enumerate(fuel):
        factors = np.ones((6, groups))
        if fuel_factors is not None:
            factors[:4] = fuel_factors[index]
        write(index, entry, factors)
    for touching in range(16):
        factors = np.ones((6, groups))
        for face in range(4):
            if water_factors is not None and touching >> face & 1:
                factors[face] = water_factors
        write(2 + touching, water, factors)
    library.finalize(warn=False)

    kinds = np.array([["ABW".index(name) for name in row] for row in LOADING])
    fine = np.kron(kinds, np.ones((subdivide, subdivide), dtype=int))
    fuelled = np.pad(fine < 2, 1)
    touching = (
        fuelled[1:-1, :-2] * 1
        + fuelled[1:-1, 2:] * 2
        + fuelled[:-2, 1:-1] * 4
        + fuelled[2:, 1:-1] * 8
    )
    composition = np.where(fine < 2, fine, 2 + touching)
    geometry = openndm.Geometry.from_lattice(
        composition[None],
        pitch=(colorset.WIDTH / subdivide,) * 2 + (2.0 * colorset.HALF_HEIGHT,),
        boundaries={
            face: "reflective" if face.startswith("z") else "vacuum"
            for face in colorset.FACES
        },
    )
    settings = openndm.Settings(
        kernel="sanm",
        verbosity=0,
        k_tolerance=1.0e-10,
        fission_source_tolerance=1.0e-9,
        inner_tolerance=1.0e-8,
        max_outer=5000,
    )
    result = openndm.Model(geometry, library, settings).solve()
    nodes = result.power_lattice()[0]
    blocks = nodes.reshape(SIDE, subdivide, SIDE, subdivide).mean(axis=(1, 3))
    return {"k": result.k_eff, "powers": blocks / blocks[kinds < 2].mean()}


def symmetric_positions() -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Fuel positions grouped by the symmetry of the square."""
    centre = SIDE // 2
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for row in range(SIDE):
        for column in range(SIDE):
            if LOADING[row][column] == "W":
                continue
            offsets = sorted((abs(row - centre), abs(column - centre)))
            groups.setdefault((offsets[0], offsets[1]), []).append((row, column))
    return dict(sorted(groups.items()))


def symmetric_means(powers: np.ndarray) -> np.ndarray:
    """Mean power of every group of :func:`symmetric_positions`."""
    return np.array(
        [
            np.mean([powers[place] for place in places])
            for places in symmetric_positions().values()
        ]
    )


def solve(folder: Path) -> dict:
    """Pair every prediction with the core run of the same replicate."""
    rows = []
    for replicate in range(colorset.REPLICATES):
        runs = {
            name: json.loads((folder / f"{name}_{replicate}.json").read_text())
            for name in ("core", "reflector", "A", "B")
        }
        reference = symmetric_means(np.array(runs["core"]["powers"]))
        row = {
            "seed": runs["core"]["seed"],
            "k": runs["core"]["k"],
            "powers": reference.tolist(),
            "variants": {},
        }
        for groups in colorset.GROUP_EDGES:
            isolated = [runs[name][f"constants{groups}"][0] for name in ("A", "B")]
            factors = [runs[name][f"adf{groups}"] for name in ("A", "B")]
            beside = runs["reflector"]
            water = beside[f"constants{groups}"][0]
            water_factors = reflector_factors(
                water, beside[f"current{groups}"], beside[f"flux{groups}"]
            )
            row[f"reflector_factors{groups}"] = water_factors.tolist()
            *tallied, tallied_water = runs["core"][f"constants{groups}"]
            variants = {
                "two-step, no factors": (isolated, water, None, None),
                "two-step, fuel factors": (isolated, water, factors, None),
                "two-step, all factors": (isolated, water, factors, water_factors),
                "core constants, no factors": (tallied, tallied_water, None, None),
                "core constants, all factors": (
                    tallied, tallied_water, factors, water_factors,
                ),
            }
            for name, inputs in variants.items():
                nodal = solve_core(*inputs)
                row["variants"][f"{groups}g {name}"] = {
                    "k": nodal["k"],
                    "powers": symmetric_means(nodal["powers"]).tolist(),
                }
        rows.append(row)

    places = symmetric_positions()
    summary = {}
    for key in rows[0]["variants"]:
        errors = np.array(
            [
                100.0 * (np.array(r["variants"][key]["powers"]) / r["powers"] - 1.0)
                for r in rows
            ]
        )
        by_place = {
            f"{LOADING[members[0][0]][members[0][1]]}{place[0]}{place[1]}":
                colorset.interval(errors[:, index])
            for index, (place, members) in enumerate(places.items())
        }
        counts = np.array([len(members) for members in places.values()])
        mean = errors.mean(axis=0)
        summary[key] = {
            "k_pcm": colorset.interval(
                [1.0e5 * (r["variants"][key]["k"] - r["k"]) for r in rows]
            ),
            "power_percent": by_place,
            "largest_percent": float(np.abs(mean).max()),
            "rms_percent": float(np.sqrt(np.average(mean**2, weights=counts))),
        }
    return {
        "loading": LOADING,
        "solver_revision": solver_revision(),
        "reference": {
            "k": colorset.interval([r["k"] for r in rows]),
            "powers": [
                colorset.interval(list(column))
                for column in np.array([r["powers"] for r in rows]).T
            ],
        },
        "summary": summary,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for problem in ("core", "reflector"):
        sample = commands.add_parser(problem)
        sample.add_argument("replicate", type=int)
        sample.add_argument("output", type=Path)
        sample.add_argument("--particles", type=int, default=100000)
        sample.add_argument("--batches", type=int, default=120)
    pair = commands.add_parser("solve")
    pair.add_argument("folder", type=Path)
    pair.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.command == "solve":
        record = solve(args.folder)
        print("reference", record["reference"])
        for key, entry in record["summary"].items():
            print(key, json.dumps(entry))
    else:
        record = transport(
            args.command, args.replicate, args.particles, args.batches
        )
        print(args.command, args.replicate, record["k"], f"{record['wall_s']:.0f} s")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
