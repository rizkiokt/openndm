"""Shared fixtures for the OpenNDM test suite."""

from __future__ import annotations

import numpy as np
import pytest

import openndm

ALL_KERNELS = ["fdm", "nem", "sanm"]
NODAL_KERNELS = ["nem", "sanm"]

ONE_GROUP = {"D": 1.0, "absorption": 0.08, "nu_fission": 0.1}
"""One-group data for the analytic bare-cuboid verification case (V-1)."""

IAEA_XS = [
    (1.5, 0.4, 0.010, 0.080, 0.135, 0.020),
    (1.5, 0.4, 0.010, 0.085, 0.135, 0.020),
    (1.5, 0.4, 0.010, 0.130, 0.135, 0.020),
    (2.0, 0.3, 0.000, 0.010, 0.000, 0.040),
    (2.0, 0.3, 0.000, 0.055, 0.000, 0.040),
]
"""IAEA 2D PWR group constants as (D1, D2, Sa1, Sa2, nuSf2, Ss12).

One row per composition, in the order the radial map indexes them: fuel 1,
fuel 2, fuel 2 with a rod, reflector, reflector with a rod.
"""

IAEA_MAP = np.array(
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
"""IAEA quarter-core radial map, indexing ``IAEA_XS`` from one.

The symmetry lines halve the assemblies of row 0 and column 0, and 0 marks an
out-of-core position. Kept in step with ``benchmarks/common.IAEA_RADIAL_MAP``, which
``test_benchmarks.test_conftest_map_matches_the_benchmark_deck`` enforces.
"""

IAEA_WIDTHS = [10.0] + [20.0] * 8
"""IAEA assembly widths along x and along y, cm."""

IAEA_2D_BUCKLING = 0.8e-4
"""Axial buckling of the IAEA 2D PWR benchmark, cm^-2."""

IAEA_2D_REFERENCE = 1.029585
"""Published eigenvalue of the IAEA 2D PWR benchmark."""

IAEA_3D_REFERENCE = 1.02903
"""Published eigenvalue of the IAEA 3D PWR benchmark."""


def analytic_k(D, absorption, nu_fission, side, n_dimensions=3):
    """Analytic eigenvalue of a bare homogeneous cuboid with zero-flux faces."""
    buckling = n_dimensions * (np.pi / side) ** 2
    return nu_fission / (absorption + D * buckling)


def one_group_library(**overrides):
    """Single-composition, single-group library for the analytic case."""
    data = {**ONE_GROUP, **overrides}
    lib = openndm.XSLibrary(1, 1)
    lib.set_composition(
        0,
        D=[data["D"]],
        absorption=[data["absorption"]],
        nu_fission=[data["nu_fission"]],
        kappa_fission=[data["nu_fission"]],
        chi=[1.0],
        scatter=[[0.0]],
    )
    lib.finalize()
    return lib


def cuboid(n_per_side, side=100.0):
    """Bare cuboid geometry with zero flux on every face."""
    return openndm.Geometry.from_lattice(
        np.zeros((n_per_side,) * 3, dtype=int),
        pitch=side / n_per_side,
        boundaries=dict.fromkeys(
            ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"], "zero_flux"
        ),
    )


def iaea_library(buckling=0.0):
    """Two-group IAEA benchmark library.

    ``buckling`` in cm^-2 is added to the absorption as ``D * buckling``. The
    2D benchmark eigenvalue needs :data:`IAEA_2D_BUCKLING`.
    """
    lib = openndm.XSLibrary(2, len(IAEA_XS))
    for index, (d1, d2, a1, a2, f2, s12) in enumerate(IAEA_XS):
        lib.set_composition(
            index,
            D=[d1, d2],
            absorption=[a1 + d1 * buckling, a2 + d2 * buckling],
            nu_fission=[0.0, f2],
            kappa_fission=[0.0, f2],
            chi=[1.0, 0.0] if f2 > 0 else [0.0, 0.0],
            scatter=[[0.0, s12], [0.0, 0.0]],
        )
    lib.finalize()
    return lib


def chain_library(n_fast=7):
    """IAEA data with the fast group resolved into a chain of ``n_fast`` groups.

    A multi-group deck the two-group benchmarks cannot provide. The thermal
    group is kept exactly and the fast group becomes a down-scatter chain, each
    link carrying the same absorption and scattering ``n_fast`` times faster,
    so a neutron makes the same journey through a longer chain. The eigenvalue
    means nothing on its own; what this is for is the group coupling.
    """
    groups = n_fast + 1
    lib = openndm.XSLibrary(groups, len(IAEA_XS))
    for index, (d1, d2, a1, a2, f2, s12) in enumerate(IAEA_XS):
        scatter = np.zeros((groups, groups))
        for g in range(n_fast):
            scatter[g][g + 1] = n_fast * s12
        chi = np.zeros(groups)
        nu_fission = np.zeros(groups)
        if f2 > 0.0:
            chi[0] = 1.0
            nu_fission[-1] = f2
        lib.set_composition(
            index,
            D=[d1] * n_fast + [d2],
            absorption=[a1] * n_fast + [a2],
            nu_fission=nu_fission,
            kappa_fission=nu_fission,
            chi=chi,
            scatter=scatter,
        )
    lib.finalize(warn=False)
    return lib


def iaea_geometry(subdivide=1, planes=1, outer="vacuum"):
    """IAEA 2D core, optionally extruded and radially subdivided.

    ``outer`` is the condition on the outer reflector boundary. The benchmark
    specifies no incoming current.
    """
    core = np.where(IAEA_MAP == 0, openndm.INACTIVE, IAEA_MAP - 1)
    core = np.repeat(core[np.newaxis, :, :], planes, axis=0)
    return openndm.Geometry.from_lattice(
        core,
        pitch=20.0,
        dx=IAEA_WIDTHS,
        dy=IAEA_WIDTHS,
        subdivide=(subdivide, subdivide, 1),
        boundaries={
            "x_min": "reflective",
            "y_min": "reflective",
            "x_max": outer,
            "y_max": outer,
            "z_min": "reflective",
            "z_max": "reflective",
        },
        outside=outer,
    )


@pytest.fixture
def tight():
    """Settings tight enough that iteration error does not mask a bug."""
    return tight_settings()


def tight_settings() -> openndm.Settings:
    """The same settings as the ``tight`` fixture, for module-scoped callers.

    A module-scoped fixture cannot depend on a function-scoped one, and the
    mesh-converged reference in ``test_verification`` is far too expensive to
    rebuild per test.
    """
    return openndm.Settings(
        verbosity=0,
        k_tolerance=1.0e-11,
        fission_source_tolerance=1.0e-10,
        inner_tolerance=1.0e-9,
        max_inner=400,
        max_outer=3000,
    )


@pytest.fixture
def iaea_model(tight):
    return openndm.Model(iaea_geometry(), iaea_library(), tight)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: verification runs over a few seconds")
    config.addinivalue_line("markers", "openmc: requires OpenMC")
