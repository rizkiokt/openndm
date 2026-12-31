#!/usr/bin/env python3
"""Two-step check on a colorset whose second assembly holds absorber rods.

A reflected 2x2 checkerboard of 9x9 pin assemblies. Assembly A is fuel with a
central water hole. Assembly B has less U-235 and eight Ag-In-Cd rods, so the
two spectra differ far more than fuel enrichment alone makes them.

``transport`` runs OpenMC on the colorset, or on one assembly alone with
reflected sides, and stores the two- and eight-group constants, the
discontinuity factors and the assembly powers. ``solve`` hands them to OpenNDM
and pairs every nodal solution with the transport run of the same seed.

``--unrodded`` fills the absorber positions with assembly B's own fuel and
changes nothing else, which separates the absorber from the 600 K data.

Run ``python run.py transport colorset 0 out/colorset_0.json`` for each of the
replicates, the same for ``A`` and ``B``, then ``python run.py solve out``.
OpenMC reads its nuclear data from ``OPENMC_CROSS_SECTIONS``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from common import solver_revision

import openndm

GROUP_EDGES = {
    "2": [0.0, 0.625, 20.0e6],
    "8": [0.0, 0.058, 0.14, 0.28, 0.625, 4.0, 5.53e3, 8.21e5, 20.0e6],
}
"""Group boundaries, eV, ascending."""

PIN_PITCH = 1.26
PIN_RADIUS = 0.41
PINS = 9
WIDTH = PINS * PIN_PITCH
HALF_HEIGHT = 10.0
SLAB_FRACTION = 0.01
"""Discontinuity factor slab over the assembly width; it stays in water."""

ROD_POSITIONS = ((2, 2), (2, 4), (2, 6), (4, 2), (4, 6), (6, 2), (6, 4), (6, 6))
"""Absorber rods of assembly B, as (row, column)."""

FUEL_DENSITIES = {
    "A": {"U235": 8.0e-4, "U238": 2.2e-2, "O16": 4.6e-2},
    "B": {"U235": 6.0e-4, "U238": 2.22e-2, "O16": 4.6e-2},
}
"""Fuel number densities, atoms/barn-cm."""

WATER_DENSITIES = {"H1": 4.9e-2, "O16": 2.4e-2}
ABSORBER_FRACTIONS = {"Ag": 0.80, "In": 0.15, "Cd": 0.05}
"""Ag-In-Cd composition by weight, at 10.16 g/cm^3."""

FIELDS = ("D", "absorption", "nu_fission", "kappa_fission", "chi", "scatter")
REPLICATES = 6
STUDENT_95 = 2.570581835636305
"""Two-sided 95% Student factor for five degrees of freedom."""

FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")


def pin_layout(name: str, rodded: bool) -> list[list[str]]:
    """What fills each pin position of one assembly, ``PINS`` by ``PINS``."""
    rows = [["fuel"] * PINS for _ in range(PINS)]
    rows[PINS // 2][PINS // 2] = "water"
    for row, column in ROD_POSITIONS if rodded and name == "B" else ():
        rows[row][column] = "absorber"
    return rows


def assembly_lattices(rodded: bool = True):
    """Pin lattices of A and B, and the materials they use."""
    import openmc

    water = openmc.Material(name="water")
    for nuclide, density in WATER_DENSITIES.items():
        water.add_nuclide(nuclide, density)
    water.add_s_alpha_beta("c_H_in_H2O")
    water.set_density("sum")
    absorber = openmc.Material(name="Ag-In-Cd")
    for element, fraction in ABSORBER_FRACTIONS.items():
        absorber.add_element(element, fraction, "wo")
    absorber.set_density("g/cm3", 10.16)

    def pin(material):
        surface = openmc.ZCylinder(r=PIN_RADIUS)
        return openmc.Universe(
            cells=[
                openmc.Cell(fill=material, region=-surface),
                openmc.Cell(fill=water, region=+surface),
            ]
        )

    materials = [water, absorber]
    hole = openmc.Universe(cells=[openmc.Cell(fill=water)])
    shared = {"water": hole, "absorber": pin(absorber)}
    lattices = {}
    for name, densities in FUEL_DENSITIES.items():
        fuel = openmc.Material(name=f"fuel {name}")
        for nuclide, density in densities.items():
            fuel.add_nuclide(nuclide, density)
        fuel.set_density("sum")
        materials.append(fuel)
        fills = {**shared, "fuel": pin(fuel)}
        lattice = openmc.RectLattice(name=name)
        lattice.pitch = (PIN_PITCH, PIN_PITCH)
        lattice.lower_left = (-0.5 * WIDTH, -0.5 * WIDTH)
        lattice.universes = [
            [fills[fill] for fill in row] for row in pin_layout(name, rodded)
        ]
        lattices[name] = lattice
    return lattices, openmc.Materials(materials)


def group_libraries(geometry, domains, tallies):
    """Tally the group constants of ``domains`` on both structures."""
    import openmc.mgxs

    libraries = {}
    for name, edges in GROUP_EDGES.items():
        library = openmc.mgxs.Library(geometry)
        library.domain_type = "universe"
        library.domains = domains
        library.energy_groups = openmc.mgxs.EnergyGroups(edges)
        library.mgxs_types = [
            "absorption",
            "nu-fission",
            "kappa-fission",
            "chi",
            "diffusion-coefficient",
            "consistent nu-scatter matrix",
            "consistent scatter matrix",
        ]
        library.build_library()
        library.add_to_tallies(tallies, merge=True)
        libraries[name] = library
    return libraries


def transport(
    problem: str,
    replicate: int,
    particles: int,
    batches: int,
    rodded: bool = True,
    entropy_cells: int = 1,
) -> dict:
    """One OpenMC run, reduced to what the nodal comparison needs.

    ``entropy_cells`` is the number of source entropy cells on one assembly
    side; ``PINS`` gives every pin its own.
    """
    import openmc
    import openmc.mgxs

    import openndm.gc

    lattices, materials = assembly_lattices(rodded)
    alone = problem in lattices
    half_width = 0.5 * WIDTH if alone else WIDTH
    corner = (half_width, half_width, HALF_HEIGHT)
    box = openmc.model.RectangularParallelepiped(
        *(sign * bound for bound in corner for sign in (-1.0, 1.0)),
        boundary_type="reflective",
    )
    domains = [
        openmc.Universe(name=name, cells=[openmc.Cell(fill=lattice)])
        for name, lattice in lattices.items()
        if not alone or name == problem
    ]
    fill = domains[0]
    if not alone:
        a, b = domains
        fill = openmc.RectLattice()
        fill.pitch = (WIDTH, WIDTH)
        fill.lower_left = (-WIDTH, -WIDTH)
        fill.universes = [[b, a], [a, b]]
    geometry = openmc.Geometry([openmc.Cell(fill=fill, region=-box)])

    mesh = openmc.RegularMesh()
    mesh.lower_left = tuple(-bound for bound in corner)
    mesh.upper_right = corner
    mesh.dimension = (1, 1, 1) if alone else (2, 2, 1)
    settings = openmc.Settings()
    settings.particles = particles
    settings.batches = batches
    settings.inactive = batches // 3
    settings.temperature = {"default": 600.0, "method": "interpolation"}
    offset = ("colorset", "A", "B").index(problem)
    settings.seed = 700001 + 10000 * replicate + 1000 * offset
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box(mesh.lower_left, mesh.upper_right),
        constraints={"fissionable": True},
    )
    entropy_mesh = openmc.RegularMesh()
    entropy_mesh.lower_left = mesh.lower_left
    entropy_mesh.upper_right = mesh.upper_right
    entropy_mesh.dimension = [
        count * entropy_cells for count in mesh.dimension[:2]
    ] + [1]
    settings.entropy_mesh = entropy_mesh
    power = openmc.Tally(name="assembly power")
    power.filters = [openmc.MeshFilter(mesh)]
    power.scores = ["kappa-fission"]
    model = openmc.Model(geometry, materials, settings, openmc.Tallies([power]))
    libraries = group_libraries(geometry, domains, model.tallies)
    if alone:
        for name, edges in GROUP_EDGES.items():
            openndm.gc.add_adf_tallies(
                model,
                lattices[problem],
                openmc.mgxs.EnergyGroups(edges),
                slab_fraction=SLAB_FRACTION,
                prefix=f"adf{name}",
                z_bounds=(-HALF_HEIGHT, HALF_HEIGHT),
            )

    clock = time.perf_counter()
    with TemporaryDirectory() as work:
        path = model.run(cwd=work, output=False)
        with openmc.StatePoint(path) as statepoint:
            powers = statepoint.get_tally(name="assembly power").mean.ravel()
            record = {
                "problem": problem,
                "configuration": "rodded" if rodded else "unrodded",
                "solver_revision": solver_revision(),
                "openmc_version": openmc.__version__,
                "replicate": replicate,
                "seed": settings.seed,
                "particles": particles,
                "batches": batches,
                "inactive": settings.inactive,
                "k": statepoint.keff.n,
                "k_sigma": statepoint.keff.s,
                "powers": (powers / powers.mean()).tolist(),
                "entropy_mesh": [int(count) for count in entropy_mesh.dimension],
                "entropy": statepoint.entropy.tolist(),
                "k_generation": statepoint.k_generation.tolist(),
            }
            for name, library in libraries.items():
                library.load_from_statepoint(statepoint)
                constants = openndm.gc.from_mgxs_library(library, domains=domains)
                record[f"constants{name}"] = [
                    {
                        field: np.asarray(
                            getattr(constants.composition(index), field)
                        ).tolist()
                        for field in FIELDS
                    }
                    for index in range(len(domains))
                ]
                if alone:
                    factors = openndm.gc.compute_adf(
                        statepoint,
                        prefix=f"adf{name}",
                        slab_fraction=SLAB_FRACTION,
                        warn_sigma=1.0,
                    )
                    sides = slice(0, 4)
                    record[f"adf{name}"] = factors.values[sides].mean(axis=0).tolist()
                    record[f"adf{name}_sigma"] = (
                        0.5 * np.sqrt((factors.std_dev[sides] ** 2).mean(axis=0))
                    ).tolist()
    record["wall_s"] = time.perf_counter() - clock
    return record


def nodal(constants: list[dict], factors: list | None, subdivide: int = 4) -> dict:
    """Solve the checkerboard with SANM; A powers the first position."""
    n_groups = len(constants[0]["D"])
    library = openndm.XSLibrary(n_groups, 2)
    for index, entry in enumerate(constants):
        fields = dict(entry)
        fields["scatter"] = np.reshape(fields["scatter"], (n_groups, n_groups))
        library.set_composition(index, **fields)
        if factors is not None:
            radial = np.tile(factors[index], (4, 1))
            library.set_adf(index, np.vstack([radial, np.ones((2, n_groups))]))
    library.finalize()
    geometry = openndm.Geometry.from_lattice(
        np.array([[[0, 1], [1, 0]]]),
        pitch=(WIDTH, WIDTH, 2.0 * HALF_HEIGHT),
        subdivide=(subdivide, subdivide, 1),
        boundaries=dict.fromkeys(FACES, "reflective"),
    )
    settings = openndm.Settings(
        kernel="sanm",
        verbosity=0,
        k_tolerance=1.0e-11,
        fission_source_tolerance=1.0e-10,
        inner_tolerance=1.0e-9,
        max_outer=5000,
    )
    result = openndm.Model(geometry, library, settings).solve()
    nodes = result.power_lattice()[0]
    power_a = float(nodes[:subdivide, :subdivide].mean() / nodes.mean())
    return {"k": result.k_eff, "power_a": power_a}


def interval(values: list[float]) -> tuple[float, float]:
    """Mean and half-width of its 95% Student interval, six replicates."""
    sample = np.asarray(values)
    if sample.size != REPLICATES:
        raise ValueError(f"expected {REPLICATES} replicates, got {sample.size}")
    half_width = STUDENT_95 * sample.std(ddof=1) / np.sqrt(sample.size)
    return float(sample.mean()), float(half_width)


def shared_configuration(records: list[dict]) -> str:
    """The one configuration all ``records`` were run with.

    Unlabelled records are rodded. Assembly A never holds rods, so its runs
    serve either configuration and are not checked.
    """
    found = {record.get("configuration", "rodded") for record in records}
    if len(found) != 1:
        raise ValueError(f"the runs mix configurations: {sorted(found)}")
    return found.pop()


def solve(folder: Path) -> dict:
    """Pair the nodal solutions with the transport runs in ``folder``."""
    rows = []
    records = []
    for replicate in range(REPLICATES):
        runs = {
            problem: json.loads((folder / f"{problem}_{replicate}.json").read_text())
            for problem in ("colorset", "A", "B")
        }
        records.extend(runs[problem] for problem in ("colorset", "B"))
        reference = runs["colorset"]
        powers = reference["powers"]
        lower_left_and_upper_right = 0.5 * (powers[0] + powers[3])
        row = {
            "seed": reference["seed"],
            "k": reference["k"],
            "power_a": lower_left_and_upper_right,
            "variants": {},
        }
        for name in GROUP_EDGES:
            alone = [runs[p][f"constants{name}"][0] for p in ("A", "B")]
            factors = [runs[p][f"adf{name}"] for p in ("A", "B")]
            sources = {"colorset": reference[f"constants{name}"], "isolated": alone}
            for source, constants in sources.items():
                for label, applied in (("unit", None), ("adf", factors)):
                    key = f"{name}g {source} {label}"
                    row["variants"][key] = nodal(constants, applied)
        rows.append(row)
    summary = {}
    for key in rows[0]["variants"]:
        pairs = [(row, row["variants"][key]) for row in rows]
        power_b = [
            100.0 * ((2.0 - nodal["power_a"]) / (2.0 - row["power_a"]) - 1.0)
            for row, nodal in pairs
        ]
        summary[key] = {
            "power_a_percent": interval(
                [100.0 * (v["power_a"] / row["power_a"] - 1.0) for row, v in pairs]
            ),
            "power_b_percent": interval(power_b),
            "k_pcm": interval([1.0e5 * (v["k"] - row["k"]) for row, v in pairs]),
        }
    reference = {
        "k": interval([row["k"] for row in rows]),
        "power_a": interval([row["power_a"] for row in rows]),
    }
    return {
        "configuration": shared_configuration(records),
        "solver_revision": solver_revision(),
        "reference": reference,
        "summary": summary,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("transport")
    run.add_argument("problem", choices=("colorset", "A", "B"))
    run.add_argument("replicate", type=int)
    run.add_argument("output", type=Path)
    run.add_argument("--particles", type=int, default=20000)
    run.add_argument("--batches", type=int, default=90)
    run.add_argument("--unrodded", action="store_true")
    run.add_argument("--entropy", choices=("assembly", "pin"), default="assembly")
    pair = commands.add_parser("solve")
    pair.add_argument("folder", type=Path)
    pair.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.command == "transport":
        record = transport(
            args.problem,
            args.replicate,
            args.particles,
            args.batches,
            rodded=not args.unrodded,
            entropy_cells=PINS if args.entropy == "pin" else 1,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record) + "\n")
        print(args.problem, args.replicate, record["k"], record["powers"],
              f"{record['wall_s']:.0f} s")
        return 0
    outcome = solve(args.folder)
    print("reference", outcome["reference"])
    for key, value in outcome["summary"].items():
        cells = "  ".join(f"{k} {m:+.3f} +/- {h:.3f}" for k, (m, h) in value.items())
        print(f"{key:20s} {cells}")
    if args.output:
        args.output.write_text(json.dumps(outcome, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
