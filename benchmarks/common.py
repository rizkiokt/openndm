"""Shared data for the benchmark decks.

Group constants live here rather than being duplicated per deck, so a
correction to a cross section cannot silently apply to only one of them.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

import openndm

SOLVER_SOURCES = ("src", "include", "python", "CMakeLists.txt")
"""Paths whose content decides what the solver computes."""


def solver_revision() -> str | None:
    """Last commit that touched the solver, ``-dirty`` if it has been edited.

    Describes the checkout, so an installed build must match it. None outside
    a git checkout.
    """
    root = Path(__file__).resolve().parents[1]

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(root), *arguments, "--", *SOLVER_SOURCES]
        return subprocess.run(
            command, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        commit = git("log", "-1", "--format=%H")
        edited = git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return None
    if not commit:
        return None
    return f"{commit}-dirty" if edited else commit


IAEA_MATERIALS = {
    "fuel_1": (1.5, 0.4, 0.010, 0.080, 0.135, 0.020),
    "fuel_2": (1.5, 0.4, 0.010, 0.085, 0.135, 0.020),
    "fuel_2_rodded": (1.5, 0.4, 0.010, 0.130, 0.135, 0.020),
    "reflector": (2.0, 0.3, 0.000, 0.010, 0.000, 0.040),
    "reflector_rodded": (2.0, 0.3, 0.000, 0.055, 0.000, 0.040),
}
"""IAEA PWR benchmark macroscopic data, ANL-7416 Supplement 2, Problem 11.

Columns are D1, D2 in cm, then Sigma_a1, Sigma_a2, nuSigma_f2 and the
1->2 scatter, all cm^-1.

The map, widths, boundaries and rod positions below are those of the KOMODO
sample decks, checked against Figs. 1 and 2 of the problem statement:
  https://github.com/imronuke/KOMODO
  commit dec8c463e0c3c337db796e9569b044416868d083 (MIT)
  smpl/static/IAEA2D
  sha256 2aa91dab25aba77622b556e1f31fdaf5f9f78b96d557e2ccd7786525d5a80547
  smpl/static/IAEA3Ds
  sha256 5b093812cb6aa8fa2a5019b55dfd3ac8fbe408608e74368f96077d0b3d9ad682
"""

IAEA_ORDER = list(IAEA_MATERIALS)

IAEA_RADIAL_MAP = np.array(
    [
        [3, 2, 2, 2, 3, 2, 2, 1, 4],
        [2, 2, 2, 2, 2, 2, 2, 1, 4],
        [2, 2, 2, 2, 2, 2, 1, 1, 4],
        [2, 2, 2, 2, 2, 2, 1, 4, 4],
        [3, 2, 2, 2, 3, 1, 1, 4, 0],
        [2, 2, 2, 2, 1, 1, 4, 4, 0],
        [2, 2, 1, 1, 1, 4, 4, 0, 0],
        [1, 1, 1, 4, 4, 4, 0, 0, 0],
        [4, 4, 4, 4, 0, 0, 0, 0, 0],
    ]
)
"""Quarter-core radial map, 20 cm assembly pitch.

The symmetry lines cut through the middle of row 0 and column 0, whose
assemblies are therefore half as wide; see :data:`IAEA_WIDTHS`. 0 marks a
position outside the core, and the remaining entries are the 1-based material
numbers of :data:`IAEA_MATERIALS`.
"""

IAEA_WIDTHS = [10.0] + [20.0] * 8
"""Assembly widths along x and along y, cm."""

IAEA_2D_BUCKLING = 0.8e-4
"""Axial buckling of the 2D problem, every region and both groups, cm^-2."""

FULL_CORE_FUEL_ASSEMBLIES = 177
"""Fuel assemblies in the full core the quarter map unfolds to."""


def full_core_fuel_assemblies(core_map: np.ndarray) -> int:
    """Count the fuel assemblies of the core a quarter map unfolds to.

    Parameters
    ----------
    core_map : ndarray of int, shape (ny, nx)
        Quarter-core map with the symmetry lines through row 0 and column 0.

    Returns
    -------
    int
        The central assembly once, each other assembly on a symmetry line
        twice, and the rest four times.
    """
    fuel = np.isin(core_map, [1, 2, 3])
    images = np.full(fuel.shape, 4)
    images[0, :] = images[:, 0] = 2
    images[0, 0] = 1
    return int(images[fuel].sum())


def check_radial_map(core_map: np.ndarray | None = None) -> None:
    """Assert the structural invariants of the quarter-core map.

    The map must be symmetric about the diagonal, its peripheral fuel-1 zone
    must be edge-connected, and it must unfold to
    :data:`FULL_CORE_FUEL_ASSEMBLIES`. These are necessary and not
    sufficient: a wrong map once passed the first two.

    Raises
    ------
    ValueError
        If the map is not symmetric about the diagonal, if the peripheral
        fuel-1 band is not edge-connected, or if the fuel assembly count is
        wrong.
    """
    m = IAEA_RADIAL_MAP if core_map is None else np.asarray(core_map)
    if not np.array_equal(m, m.T):
        bad = [tuple(int(v) for v in p) for p in np.argwhere(m != m.T)]
        raise ValueError(f"core map is not symmetric about the diagonal: {bad}")

    ring = {tuple(int(v) for v in p) for p in np.argwhere(m == 1)}
    if not ring:
        raise ValueError("core map has no peripheral fuel-1 zone")
    start = next(iter(ring))
    seen, stack = set(), [start]
    while stack:
        cell = stack.pop()
        if cell in seen:
            continue
        seen.add(cell)
        for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (cell[0] + dj, cell[1] + di)
            if nb in ring and nb not in seen:
                stack.append(nb)
    if len(seen) != len(ring):
        raise ValueError(
            f"the peripheral fuel-1 band is not edge-connected: "
            f"{len(ring) - len(seen)} of {len(ring)} cells are detached"
        )

    count = full_core_fuel_assemblies(m)
    if count != FULL_CORE_FUEL_ASSEMBLIES:
        raise ValueError(
            f"core map unfolds to {count} fuel assemblies, "
            f"expected {FULL_CORE_FUEL_ASSEMBLIES}"
        )


IAEA_BOUNDARIES = {
    "x_min": "reflective",
    "y_min": "reflective",
    "x_max": "vacuum",
    "y_max": "vacuum",
}

AXIAL_REFLECTOR = 20.0
"""Thickness of the bottom and of the top axial reflector, cm."""

CORE_HEIGHT = 340.0
"""Height of the active core, cm: z from 20 to 360."""

PARTIAL_ROD_TIP_HEIGHT = 260.0
"""Height of the partial rod's tip above the bottom of the active core, cm.

The rod enters from the top and is inserted 80 cm, z = 280 to 360 cm. The
rods the radial map carries are fully inserted and have no tip in the core.
"""

PARTIAL_ROD_POSITION = (2, 2)
"""Row and column of the partially rodded assembly in the radial map."""


def iaea_library(buckling: float = 0.0) -> openndm.XSLibrary:
    """Two-group IAEA library, compositions in :data:`IAEA_ORDER`.

    Parameters
    ----------
    buckling : float, optional
        Axial buckling in cm^-2, added to the absorption as ``D * buckling``.
        The 2D problem takes :data:`IAEA_2D_BUCKLING`; the 3D one resolves
        its axial leakage and takes none.
    """
    lib = openndm.XSLibrary(n_groups=2, n_compositions=len(IAEA_ORDER))
    for index, name in enumerate(IAEA_ORDER):
        d1, d2, a1, a2, f2, s12 = IAEA_MATERIALS[name]
        lib.set_composition(
            index,
            D=[d1, d2],
            absorption=[a1 + d1 * buckling, a2 + d2 * buckling],
            nu_fission=[0.0, f2],
            kappa_fission=[0.0, f2],
            chi=[1.0, 0.0] if f2 > 0.0 else [0.0, 0.0],
            scatter=[[0.0, s12], [0.0, 0.0]],
        )
    lib.finalize()
    return lib


def benchmark_settings(**overrides) -> openndm.Settings:
    """Iteration-converged settings for a benchmark deck.

    Tighter than the library defaults, so that the reported eigenvalue is
    limited by the spatial discretisation rather than by the iteration. See
    ``benchmarks/README.md``.
    """
    options = {
        "verbosity": 0,
        "k_tolerance": 1.0e-11,
        "fission_source_tolerance": 1.0e-10,
        "inner_tolerance": 1.0e-9,
        "max_inner": 400,
        "max_outer": 5000,
    }
    options.update(overrides)
    return openndm.Settings(**options)


def radial_map_to_compositions() -> np.ndarray:
    """Convert the 1-based benchmark map to 0-based composition indices."""
    return np.where(
        IAEA_RADIAL_MAP == 0, openndm.INACTIVE, IAEA_RADIAL_MAP - 1
    )


def report(name: str, result, reference: float | None = None) -> None:
    """Print a one-line summary in a form that is easy to diff between runs."""
    line = (
        f"{name:<26s} kernel={result.kernel:<5s} "
        f"k_eff={result.k_eff:.6f}  F_q={result.f_q:.4f}  "
        f"F_dH={result.f_dh:.4f}  outers={result.outer_iterations:4d}  "
        f"{result.runtime * 1e3:7.1f} ms"
    )
    if reference is not None:
        line += f"  ref={reference:.6f} ({1e5 * (result.k_eff - reference):+7.1f} pcm)"
    print(line)
