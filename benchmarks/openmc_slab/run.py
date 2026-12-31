#!/usr/bin/env python3
"""Two-region slab with anisotropic scattering: which model sets the power.

Two homogeneous fuel and water mixtures fill a reflected 20 cm slab. ``transport``
runs continuous-energy OpenMC and tallies the two- and eight-group constants
with the Legendre moments of scattering up to P3. ``solve`` puts them through a
discrete ordinates solution that is exact in space, with P0, P1 and P3
scattering, and with the transport-corrected isotropic scattering a diffusion
code implies. Every solution is paired with the run its constants came from.
``multigroup`` repeats one of them in multigroup OpenMC as an independent check.

Run ``python run.py transport 0 out/slab_0.json`` for each replicate, then
``python run.py solve out``. OpenMC reads its nuclear data from
``OPENMC_CROSS_SECTIONS``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

GROUP_EDGES = {
    "2": [0.0, 0.625, 20.0e6],
    "8": [0.0, 0.058, 0.14, 0.28, 0.625, 4.0, 5.53e3, 8.21e5, 20.0e6],
}
"""Group boundaries, eV, ascending."""

DENSITIES = {
    "A": {"U235": 8.0e-4, "U238": 1.9e-2, "O16": 4.6e-2, "H1": 4.0e-2},
    "B": {"U235": 6.0e-4, "U238": 1.92e-2, "O16": 4.6e-2, "H1": 4.0e-2},
}
"""Number densities, atoms/barn-cm. No thermal scattering data."""

TEMPERATURE = 900.0
"""K."""

HALF_WIDTH = 10.0
"""Thickness of each region, cm."""

ORDER = 3
ORDINATES = 16
"""Gauss-Legendre directions on each side of mu = 0."""

REPLICATES = 6
FIRST_SEED = 503107
SEED_STRIDE = 3000
STUDENT_95 = 2.570581835636305
"""Two-sided 95% Student factor for five degrees of freedom."""

MODELS = ("corrected P0", "P0", "P1", "P3", "diffusion")


def transport(replicate: int, particles: int, batches: int) -> dict:
    """One continuous-energy run and the constants it gives."""
    import openmc
    import openmc.mgxs

    materials = openmc.Materials()
    for name, densities in DENSITIES.items():
        material = openmc.Material(name=name)
        for nuclide, density in densities.items():
            material.add_nuclide(nuclide, density)
        material.set_density("sum")
        material.temperature = TEMPERATURE
        materials.append(material)
    box = openmc.model.RectangularParallelepiped(
        *(-HALF_WIDTH, HALF_WIDTH) * 3, boundary_type="reflective"
    )
    interface = openmc.XPlane(0.0)
    geometry = openmc.Geometry(
        [
            openmc.Cell(fill=material, region=-box & side)
            for material, side in zip(
                materials, (-interface, +interface), strict=True
            )
        ]
    )
    settings = openmc.Settings()
    settings.particles = particles
    settings.batches = batches
    settings.inactive = batches // 3
    settings.seed = FIRST_SEED + SEED_STRIDE * replicate
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-HALF_WIDTH,) * 3, (HALF_WIDTH,) * 3)
    )
    power = openmc.Tally(name="power")
    power.filters = [openmc.MaterialFilter(materials)]
    power.scores = ["kappa-fission"]
    model = openmc.Model(geometry, materials, settings, openmc.Tallies([power]))
    libraries = {}
    for name, edges in GROUP_EDGES.items():
        library = openmc.mgxs.Library(geometry)
        library.domain_type = "material"
        library.domains = materials
        library.energy_groups = openmc.mgxs.EnergyGroups(edges)
        library.legendre_order = ORDER
        library.correction = None
        library.mgxs_types = [
            "total",
            "absorption",
            "nu-fission",
            "kappa-fission",
            "chi",
            "diffusion-coefficient",
            "consistent nu-scatter matrix",
            "consistent scatter matrix",
        ]
        library.build_library()
        library.add_to_tallies(model.tallies, merge=True)
        libraries[name] = library
    clock = time.perf_counter()
    with TemporaryDirectory() as work:
        path = model.run(cwd=work, output=False)
        with openmc.StatePoint(path) as statepoint:
            powers = statepoint.get_tally(name="power").mean.ravel()
            record = {
                "openmc_version": openmc.__version__,
                "replicate": replicate,
                "seed": settings.seed,
                "particles": particles,
                "batches": batches,
                "inactive": settings.inactive,
                "k": statepoint.keff.n,
                "k_sigma": statepoint.keff.s,
                "power_a": float(powers[0] / powers.mean()),
            }
            for name, library in libraries.items():
                library.load_from_statepoint(statepoint)
                record[f"constants{name}"] = [
                    region_constants(library, material) for material in materials
                ]
    record["wall_s"] = time.perf_counter() - clock
    return record


def region_constants(library, material) -> dict:
    """Group constants of one region; ``scatter`` is ``(order + 1, from, to)``.

    Absorption is lowered by the neutrons (n,xn) scattering adds, so that the
    multiplicity-weighted matrix keeps the balance.
    """

    def values(kind: str) -> np.ndarray:
        return np.asarray(library.get_mgxs(material, kind).get_xs(nuclides="sum"))

    production = values("consistent nu-scatter matrix")
    scatter = np.moveaxis(production, -1, 0)
    plain = values("consistent scatter matrix")[..., 0]
    extra = scatter[0].sum(axis=1) - plain.sum(axis=1)
    return {
        "total": values("total").ravel().tolist(),
        "D": values("diffusion-coefficient").ravel().tolist(),
        "absorption": (values("absorption").ravel() - extra).tolist(),
        "nu_fission": values("nu-fission").ravel().tolist(),
        "kappa_fission": values("kappa-fission").ravel().tolist(),
        "chi": values("chi").ravel().tolist(),
        "scatter": scatter.tolist(),
    }


def scattering_model(constants: dict, model: str) -> tuple[np.ndarray, np.ndarray]:
    """Total cross section and Legendre moments, ``(G,)`` and ``(L, G, G)``.

    The isotropic models take ``1 / 3D`` as the total and put the difference
    into within-group scattering, which keeps the removal and ``D``. The others
    take the tallied total. The within-group P0 entry closes the balance in
    every model.
    """
    moments = np.array(constants["scatter"])
    total = np.array(constants["total"])
    kept = {"P0": 1, "P1": 2, "P3": 4}.get(model, 1)
    if model in ("corrected P0", "diffusion"):
        total = 1.0 / (3.0 * np.array(constants["D"]))
    moments = moments[:kept].copy()
    diagonal = np.diag_indices(total.size)
    absorbed = np.array(constants["absorption"])
    moments[0][diagonal] += total - absorbed - moments[0].sum(axis=1)
    return total, moments


def directions(model: str) -> tuple[np.ndarray, np.ndarray]:
    """Cosines and weights on one side; one cosine is spatially exact diffusion."""
    if model == "diffusion":
        return np.array([1.0 / np.sqrt(3.0)]), np.array([1.0])
    points, weights = np.polynomial.legendre.leggauss(ORDINATES)
    return 0.5 * (points + 1.0), 0.5 * weights


def half_slab(
    constants: dict, model: str, k: float
) -> tuple[np.ndarray, np.ndarray]:
    """Interface current and mean flux operators of one reflected region.

    Unknowns are the sums ``u`` and differences ``v`` of the angular flux in
    opposite directions, by group and then direction. The scattering couples
    ``u`` through even and ``v`` through odd moments, so eliminating ``v``
    leaves ``B u'' = A u``, solved by its modes. The first operator gives
    ``B u'`` at the interface and the second the group flux averages, both
    from ``u`` at the interface.
    """
    total, moments = scattering_model(constants, model)
    mu, weight = directions(model)
    fission = np.outer(constants["nu_fission"], constants["chi"]) / k
    size = total.size * mu.size
    loss = {0: np.diag(np.repeat(total, mu.size)), 1: np.zeros((size, size))}
    loss[1] = loss[0].copy()
    for order, matrix in enumerate(moments):
        legendre = np.polynomial.legendre.Legendre.basis(order)(mu)
        gain = matrix + (fission if order == 0 else 0.0)
        angular = (2 * order + 1) * np.outer(legendre, legendre * weight)
        loss[order % 2] -= np.kron(gain.T, angular)
    cosines = np.tile(mu, total.size)
    second = cosines[:, None] * np.linalg.solve(loss[1], np.diag(cosines))
    squares, modes = np.linalg.eig(np.linalg.solve(second, loss[0]))
    rates = np.sqrt(squares.astype(complex))
    inverse = np.linalg.inv(modes)
    tanh = np.tanh(HALF_WIDTH * rates)
    current = second @ (modes * (rates * tanh)) @ inverse
    collapse = np.kron(np.eye(total.size), weight)
    average = collapse @ (modes * (tanh / (HALF_WIDTH * rates))) @ inverse
    if max(np.abs(current.imag).max(), np.abs(average.imag).max()) > 1.0e-8:
        raise ValueError("the modes do not combine to a real solution")
    return current.real, average.real


def slab(regions: list[dict], model: str, guess: float) -> dict:
    """Eigenvalue and relative power of region A for one scattering model.

    The interface flux carries unit total scalar flux and the current mismatch
    is uniform over the unknowns; the eigenvalue is the root of that mismatch.
    """
    _, weight = directions(model)
    groups = len(regions[0]["D"])

    def mismatch(k: float) -> tuple[float, np.ndarray, list[np.ndarray]]:
        operators = [half_slab(region, model, k) for region in regions]
        balance = operators[0][0] + operators[1][0]
        size = len(balance)
        bordered = np.ones((size + 1, size + 1))
        bordered[:size, :size] = balance
        bordered[size, :size] = np.tile(weight, groups)
        bordered[size, size] = 0.0
        answer = np.linalg.solve(bordered, np.eye(size + 1)[size])
        return answer[-1], answer[:-1], [average for _, average in operators]

    k0, k1 = guess + 1.0e-3, guess
    f0 = mismatch(k0)[0]
    for _ in range(30):
        f1, face, averages = mismatch(k1)
        if abs(f1) < 1.0e-12 or k1 == k0:
            break
        k0, f0, k1 = k1, f1, k1 - f1 * (k1 - k0) / (f1 - f0)
    flux = [average @ face for average in averages]
    if min(part.min() for part in flux) <= 0.0:
        raise ValueError("the eigenvalue found is not the fundamental one")
    total = {
        name: [
            float(np.dot(region[name], part))
            for region, part in zip(regions, flux, strict=True)
        ]
        for name in ("nu_fission", "absorption", "kappa_fission")
    }
    imbalance = sum(total["nu_fission"]) / sum(total["absorption"]) - k1
    if abs(imbalance) > 1.0e-8:
        raise ValueError(f"the neutron balance is off by {imbalance}")
    power = total["kappa_fission"]
    return {"k": float(k1), "power_a": 2.0 * power[0] / sum(power)}


def interval(values: list[float]) -> list[float]:
    """Mean and half-width of its 95% Student interval, six replicates."""
    sample = np.asarray(values)
    if sample.size != REPLICATES:
        raise ValueError(f"expected {REPLICATES} replicates, got {sample.size}")
    half_width = STUDENT_95 * sample.std(ddof=1) / np.sqrt(sample.size)
    return [float(sample.mean()), float(half_width)]


def solve(folder: Path) -> dict:
    """Every model on every run's constants, against that run."""
    rows = []
    for replicate in range(REPLICATES):
        run = json.loads((folder / f"slab_{replicate}.json").read_text())
        row = {"seed": run["seed"], "k": run["k"], "power_a": run["power_a"]}
        row["models"] = {
            f"{groups}g {model}": slab(run[f"constants{groups}"], model, run["k"])
            for groups in GROUP_EDGES
            for model in MODELS
        }
        rows.append(row)

    def power_error(row: dict, key: str) -> float:
        return 100.0 * (row["models"][key]["power_a"] / row["power_a"] - 1.0)

    summary = {}
    for key in rows[0]["models"]:
        groups = key.split()[0]
        exact = f"{groups} P3"
        summary[key] = {
            "power_a_percent": interval([power_error(row, key) for row in rows]),
            "k_pcm": interval(
                [1.0e5 * (row["models"][key]["k"] - row["k"]) for row in rows]
            ),
            "power_a_minus_P3_points": interval(
                [power_error(row, key) - power_error(row, exact) for row in rows]
            ),
        }
    groups_effect = {
        model: interval(
            [power_error(r, f"8g {model}") - power_error(r, f"2g {model}")
             for r in rows]
        )
        for model in MODELS
    }
    return {
        "summary": summary,
        "eight_minus_two_groups_points": groups_effect,
        "rows": rows,
    }


def multigroup(run: dict, groups: str, model: str, particles: int) -> dict:
    """Multigroup OpenMC on the constants and scattering model of one run."""
    import openmc

    structure = openmc.mgxs.EnergyGroups(GROUP_EDGES[groups])
    library = openmc.MGXSLibrary(structure)
    materials = openmc.Materials()
    regions = run[f"constants{groups}"]
    for name, region in zip(DENSITIES, regions, strict=True):
        total, moments = scattering_model(region, model)
        data = openmc.XSdata(name, structure)
        data.order = len(moments) - 1
        data.set_total(total)
        data.set_absorption(np.array(region["absorption"]))
        data.set_scatter_matrix(np.moveaxis(moments, 0, -1))
        data.set_nu_fission(np.array(region["nu_fission"]))
        data.set_kappa_fission(np.array(region["kappa_fission"]))
        data.set_chi(np.array(region["chi"]))
        library.add_xsdata(data)
        material = openmc.Material(name=name)
        material.set_density("macro", 1.0)
        material.add_macroscopic(name)
        materials.append(material)
    box = openmc.model.RectangularParallelepiped(
        *(-HALF_WIDTH, HALF_WIDTH) * 3, boundary_type="reflective"
    )
    interface = openmc.XPlane(0.0)
    geometry = openmc.Geometry(
        [
            openmc.Cell(fill=material, region=-box & side)
            for material, side in zip(
                materials, (-interface, +interface), strict=True
            )
        ]
    )
    settings = openmc.Settings()
    settings.energy_mode = "multi-group"
    settings.tabular_legendre = {"enable": True, "num_points": 129}
    settings.particles = particles
    settings.batches = 90
    settings.inactive = 30
    settings.seed = 3400001 + 10000 * run["replicate"]
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-HALF_WIDTH,) * 3, (HALF_WIDTH,) * 3)
    )
    power = openmc.Tally(name="power")
    power.filters = [openmc.MaterialFilter(materials)]
    power.scores = ["kappa-fission"]
    with TemporaryDirectory() as work:
        path = str(Path(work) / "mg.h5")
        library.export_to_hdf5(path)
        materials.cross_sections = path
        problem = openmc.Model(geometry, materials, settings, openmc.Tallies([power]))
        with openmc.StatePoint(problem.run(cwd=work, output=False)) as statepoint:
            powers = statepoint.get_tally(name="power").mean.ravel()
            return {
                "replicate": run["replicate"],
                "seed": settings.seed,
                "groups": groups,
                "model": model,
                "particles": particles,
                "k": statepoint.keff.n,
                "k_sigma": statepoint.keff.s,
                "power_a": float(powers[0] / powers.mean()),
                "discrete_ordinates": slab(regions, model, run["k"]),
            }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("transport")
    sample.add_argument("replicate", type=int)
    sample.add_argument("output", type=Path)
    sample.add_argument("--particles", type=int, default=20000)
    sample.add_argument("--batches", type=int, default=90)
    pair = commands.add_parser("solve")
    pair.add_argument("folder", type=Path)
    pair.add_argument("--output", type=Path)
    check = commands.add_parser("multigroup")
    check.add_argument("run", type=Path)
    check.add_argument("output", type=Path)
    check.add_argument("--groups", choices=tuple(GROUP_EDGES), default="8")
    check.add_argument("--model", choices=("corrected P0", "P1", "P3"), default="P3")
    check.add_argument("--particles", type=int, default=60000)
    args = parser.parse_args()

    if args.command == "solve":
        record = solve(args.folder)
        for key, entry in record["summary"].items():
            cells = "  ".join(
                f"{name} {mean:+.4f} +/- {half:.4f}"
                for name, (mean, half) in entry.items()
            )
            print(f"{key:16s} {cells}")
        print("8g - 2g", record["eight_minus_two_groups_points"])
    elif args.command == "transport":
        record = transport(args.replicate, args.particles, args.batches)
        print(record["seed"], record["k"], record["power_a"], record["wall_s"])
    else:
        run = json.loads(args.run.read_text())
        record = multigroup(run, args.groups, args.model, args.particles)
        print(record)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
