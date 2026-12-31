#!/usr/bin/env python3
"""NEACRP rod ejection sensitivity studies, steady and transient.

One run is one case under one set of modelling choices. It searches the
critical boron, then takes any of the ejected rod worths, the final power and
the ejection transient from that state, and writes a JSON record.

A node holding a rod tip takes the inserted fraction of the rod increment,
NEACRP-L-335 Section 2.3. The specification applies that to the transport
cross section; ``--mix D`` applies it to the diffusion coefficient instead.

Run with ``python study.py A2 --worth --final --transient --output a2.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import neacrp_build as build
import neacrp_data as deck
import neacrp_reference as reference
import numpy as np
import run as steady
from common import solver_revision

import openndm

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

EJECTED_BANK = {"A1": 1, "A2": 1, "B1": 3, "B2": 3, "C1": 8, "C2": 8}
"""Ejected bank, NEACRP-L-335 Figures 3.1 to 3.6 against the deck's maps."""

WITHDRAWN = 228.0
"""Fully withdrawn position, steps."""

EJECTION_TIME = 0.1
"""Time the rod takes to leave the core, s. NEACRP-L-335 Section 3.2."""

ABSORBER_LENGTH = 362.159
"""Absorber length, cm. NEACRP-L-335 Section 2.1."""

DRIVER_DELTA = np.array(
    [
        [0.00697102, 0.0000879034, 0.0, 0.0, 0.0, -0.00119034],
        [-0.0113498, 0.00170043, 0.0, 0.0, 0.0, 0.0],
    ]
)
"""Driver increment in the reflector, :data:`neacrp_data.DELTA_FIELDS`.

NEACRP-L-335 Addendum Table 2.5.2. The driver never reaches the active core.
"""

BETA = 0.0076 * np.array([0.034, 0.200, 0.183, 0.404, 0.145, 0.034])
"""Delayed fractions, NEACRP-L-335 Table 2.2."""

DECAY = (0.0128, 0.0318, 0.1190, 0.3181, 1.4027, 3.9286)
"""Precursor decay constants, 1/s. NEACRP-L-335 Table 2.2."""

INVERSE_VELOCITY = (1.0 / 0.28e8, 1.0 / 0.44e6)
"""Inverse group velocities, s/cm. NEACRP-L-335 Table 2.1."""

FUEL_DENSITY = 10412.0 * (1.0 - 0.01248)
"""Pellet density less dishing, kg/m^3. NEACRP-L-335 Section 2.7."""

FINE_STEP = 0.005
"""Unrefined step while the rod leaves and the power peaks, s."""

COARSE_STEP = 0.05
"""Unrefined step afterwards, s."""

CLAD_DENSITY = 6600.0
"""Cladding density, kg/m^3. NEACRP-L-335 Section 2.7."""


@dataclass(frozen=True)
class Options:
    """Modelling choices of one run.

    Attributes
    ----------
    case : str
        NEACRP case, ``A1`` to ``C2``.
    kernel : str
        Nodal kernel.
    mesh : {'base', 'graded', 'inserted', 'even'}
        Deck layers; layers split evenly on each side of every rod tip;
        layers split evenly with the tips added as extra planes; or layers
        split evenly with no regard to the tips.
    split : int
        Subdivisions of each deck layer on every mesh but ``base``.
    rings : int
        Pellet rings.
    film : float
        Film coefficient, W/(m^2 K).
    channels : {'assembly', 'node'}
        Thermal channel per assembly or per radial node.
    mix : {'D', 'transport'}
        Quantity the rod increment is volume weighted in.
    driver : bool
        Give the rod above the absorber the driver's increment.
    fixed_coolant : bool
        Hold the coolant at its initial state through the transient.
    dhat_limit : float
        Cap on the coupling correction.
    radial : int
        Nodes per assembly side.
    coolant : {'average', 'upwind'}
        Coolant enthalpy of a layer: the mean of its inlet and outlet, as the
        solver has it, or its outlet value.
    """

    case: str
    kernel: str = "sanm"
    mesh: str = "base"
    split: int = 1
    rings: int = 10
    film: float = steady.FILM_COEFFICIENT
    channels: str = "assembly"
    mix: str = "D"
    driver: bool = False
    fixed_coolant: bool = False
    dhat_limit: float = 10.0
    radial: int = 2
    coolant: str = "average"


def tight_settings(**overrides: object) -> openndm.Settings:
    """Settings every study solve runs with, but for ``overrides``."""
    options = {
        "verbosity": 0,
        "k_tolerance": 1.0e-9,
        "fission_source_tolerance": 1.0e-8,
        "inner_tolerance": 1.0e-7,
        "max_outer": 2000,
    }
    return openndm.Settings(**{**options, **overrides})


def rod_tips(case: str) -> list[float]:
    """Heights every absorber tip starts or ends at, cm."""
    card = deck.CASES[case]
    positions = [*card["positions"], WITHDRAWN]
    return sorted({card["zero_position"] + card["step_size"] * p for p in positions})


def axial_planes(case: str, mesh: str, split: int) -> np.ndarray:
    """Axial plane heights of one mesh, cm, bottom to top."""
    edges = np.r_[0.0, np.cumsum(build.geometry_of(case)["dz"])]
    if mesh == "base":
        return edges
    regular = [np.linspace(lo, hi, split + 1) for lo, hi in pairwise(edges)]
    if mesh == "even":
        return np.unique(np.round(np.concatenate(regular), 9))
    tips = [tip for tip in rod_tips(case) if tip < edges[-1]]
    if mesh == "inserted":
        return np.unique(np.round(np.concatenate([*regular, tips]), 9))
    planes = [0.0]
    for lo, hi in pairwise(edges):
        for end in [*(tip for tip in tips if lo < tip < hi), hi]:
            start = planes[-1]
            count = int(np.ceil(split * (end - start) / (hi - lo) - 1.0e-9))
            planes.extend(np.linspace(start, end, count + 1)[1:])
    return np.array(planes)


def use_axial_mesh(case: str, planes: np.ndarray) -> None:
    """Rewrite the deck's axial mesh onto ``planes`` for this process."""
    name = f"{deck.CASES[case]['geometry']}_GEOMETRY"
    data = copy.deepcopy(getattr(deck, name))
    edges = np.r_[0.0, np.cumsum(data["dz"])]
    centres = 0.5 * (planes[:-1] + planes[1:])
    parent = np.searchsorted(edges, centres) - 1
    data["assignment"] = np.asarray(data["assignment"])[parent].tolist()
    data["dz"] = np.diff(planes).tolist()
    data["z_div"] = [1] * parent.size
    setattr(deck, name, data)


def use_radial_mesh(case: str, nodes: int) -> None:
    """Put ``nodes`` nodes on every assembly side for this process.

    Half assemblies on a symmetry line take half as many, but at least one.
    """
    name = f"{deck.CASES[case]['geometry']}_GEOMETRY"
    data = copy.deepcopy(getattr(deck, name))
    for axis in ("x", "y"):
        widths = data[f"d{axis}"]
        whole = max(widths)
        data[f"{axis}_div"] = [
            nodes if np.isclose(width, whole) else max(1, nodes // 2)
            for width in widths
        ]
    setattr(deck, name, data)


def printed_banks(case: str) -> np.ndarray:
    """Bank of every assembly, rows from low to high y, 0 without a rod."""
    return np.asarray(deck.CASES[case]["bank_map"], dtype=int)[::-1, :]


class UpwindChannel(openndm.ChannelModel):
    """A channel whose layers hold coolant at their outlet enthalpy.

    The solver's channel gives a layer the mean of its inlet and outlet. This
    one is the donor cell form of the same balance, first order in the layer
    height. It exists to measure that choice.
    """

    def _integrate(
        self,
        heat: np.ndarray,
        stored: ArrayLike = 0.0,
        carried: ArrayLike = 0.0,
    ) -> None:
        """Integrate a heat input per node, W, up every channel.

        Arguments are those of :class:`openndm.ChannelModel`.
        """
        per_channel = self._gather(heat)
        stored = np.broadcast_to(stored, per_channel.shape)
        source = per_channel + carried
        layers = np.empty_like(per_channel)
        inlet = self._inlet_enthalpy()
        entering = np.full(self._mass_flow.shape, inlet)
        for plane in range(per_channel.shape[1]):
            net = source[:, plane] - stored[:, plane] * entering
            entering = entering + net / (self._mass_flow + stored[:, plane])
            layers[:, plane] = entering
        self._outlet_enthalpy = entering
        self._enthalpy = self._scatter(layers, fill=inlet)
        (
            self._temperature,
            self._density,
            self._quality,
            self._void_fraction,
        ) = self._invert(self._enthalpy)


CHANNEL_MODELS = {"average": openndm.ChannelModel, "upwind": UpwindChannel}
"""Channel class of every ``Options.coolant``."""


class CoolantInventory:
    """Coolant mass of the heated channels, and the outflow the model omits.

    The channel model holds the mass flow constant. Continuity needs a channel
    whose coolant thins to expel the difference; :meth:`expelled_flow` is that
    difference, which measures the approximation and changes nothing.

    Parameters
    ----------
    mesh : openndm.Geometry
        Thermal mesh.
    fuelled : np.ndarray
        Whether each node holds fuel, ``(n_nodes,)``. A channel is heated if
        any of its nodes is; its axial reflectors count towards its mass.
    flow_area : float
        Coolant area of one channel, m^2.
    mass_flow : float
        Inlet flow of one channel, kg/s.
    """

    def __init__(
        self,
        mesh: openndm.Geometry,
        fuelled: np.ndarray,
        flow_area: float,
        mass_flow: float,
    ) -> None:
        k, j, i = lattice_indices(mesh)
        height_cm = np.asarray(mesh.dz)[k]
        column = j * mesh.shape[2] + i
        self._column = column
        self._heated = np.unique(column[fuelled])
        self.heated_nodes = np.isin(column, self._heated)
        self._coolant_volume = flow_area * 0.01 * height_cm
        self._mass_flow = mass_flow
        area = np.asarray(mesh.volumes) / height_cm
        _, first = np.unique(column, return_index=True)
        self._area = area[first][np.isin(column[first], self._heated)]

    def masses(self, density: np.ndarray) -> np.ndarray:
        """Coolant mass per heated channel, kg, from node densities, kg/m^3."""
        held = np.bincount(self._column, weights=density * self._coolant_volume)
        return held[self._heated]

    def expelled_flow(
        self, before: np.ndarray, after: np.ndarray, dt: float
    ) -> np.ndarray:
        """Omitted outflow over the inlet flow, ``(n_heated,)``.

        ``before`` and ``after`` are the :meth:`masses` around a step of
        ``dt`` seconds. Positive for a coolant that expands.
        """
        return (before - after) / (dt * self._mass_flow)

    def core_mean(self, values: np.ndarray) -> float:
        """Average over the heated channels, weighted by their area."""
        return float(np.average(values, weights=self._area))


class Channels:
    """A thermal solver on assemblies or on radial nodes, driven per node.

    Parameters
    ----------
    options : Options
    fine : openndm.Geometry
        Neutronics geometry.
    """

    def __init__(self, options: Options, fine: openndm.Geometry) -> None:
        case = options.case
        card = deck.CASES[case]
        pins = openndm.PinGeometry(
            fuel_radius=card["fuel_radius"],
            gap_thickness=card["gap_thickness"],
            clad_thickness=card["clad_thickness"],
            pin_pitch=card["pin_pitch"],
            n_pins=card["n_pins"],
            n_guide_tubes=card["n_guide_tubes"],
            guide_tube_radius=steady.GUIDE_TUBE_RADIUS,
        )
        self.conduction = openndm.PinConduction(
            pins,
            fuel_conductivity=openndm.neacrp_fuel_conductivity,
            clad_conductivity=openndm.neacrp_clad_conductivity,
            gap_conductance=steady.GAP_CONDUCTANCE,
            film_coefficient=options.film,
            n_rings=options.rings,
            doppler_weight=build.DOPPLER_WEIGHT,
            fuel_density=FUEL_DENSITY,
            clad_density=CLAD_DENSITY,
            fuel_heat_capacity=openndm.neacrp_fuel_heat_capacity,
            clad_heat_capacity=openndm.neacrp_clad_heat_capacity,
        )
        mesh = build.coarse_geometry(case)
        rows, columns = build.assembly_columns(case)
        assembly_rows, assembly_columns = rows, columns
        if options.channels == "node":
            mesh = build.build_geometry(case)
            rows, columns = np.arange(rows.size), np.arange(columns.size)
        k, j, i = lattice_indices(fine)
        mesh_map = np.asarray(mesh.lattice_to_node).reshape(mesh.shape)
        self._target = mesh_map[k, rows[j], columns[i]]
        self._n_mesh = mesh.n_nodes
        self._to_whole_assembly = whole_assembly_factor(case, mesh)
        self.channel = CHANNEL_MODELS[options.coolant](
            mesh,
            pins,
            mass_flow=card["mass_flow"],
            inlet_temperature=card["inlet_temperature"],
            pressure=build.PRESSURE,
            direct_heating=card["direct_heating"],
            conduction=self.conduction,
            two_phase=True,
        )
        self._fuelled = ~np.isin(mesh.compositions, build.REFLECTOR)
        self._volumes = np.asarray(mesh.volumes, dtype=float)
        self._fixed_coolant = options.fixed_coolant
        self._pin_state = None
        self.inventory = CoolantInventory(
            mesh, self._fuelled, pins.flow_area, card["mass_flow"]
        )
        self._layer, row, column = lattice_indices(mesh)
        if options.channels == "node":
            row, column = assembly_rows[row], assembly_columns[column]
        self._row, self._column = row, column
        banks = printed_banks(case)[row, column]
        self._ejected = banks == EJECTED_BANK[case]

    def set_heat_source(self, q: np.ndarray) -> None:
        gathered = np.bincount(self._target, weights=q, minlength=self._n_mesh)
        self.channel.set_heat_source(gathered * self._to_whole_assembly)

    def solve(self) -> None:
        self.channel.solve()
        self._pin_state = self.channel.pin_state

    def advance(self, dt: float) -> None:
        if not self._fixed_coolant:
            self.channel.advance(dt)
            self._pin_state = self.channel.pin_state
            return
        coolant = self.channel.get_temperatures()["moderator_temperature"]
        self._pin_state = self.conduction.step(
            self.channel.linear_heat_rate, coolant, self._pin_state, dt
        )

    def get_temperatures(self) -> dict[str, np.ndarray]:
        coolant = self.channel.get_temperatures()["moderator_temperature"]
        return {
            "moderator_temperature": coolant[self._target],
            "doppler_temperature": self._pin_state.doppler[self._target],
        }

    def get_densities(self) -> dict[str, np.ndarray]:
        density = self.channel.get_densities()["moderator_density"]
        return {"moderator_density": density[self._target]}

    def coolant_masses(self) -> np.ndarray:
        """Coolant in each heated channel now, kg, ``(n_heated,)``."""
        density = self.channel.get_densities()["moderator_density"]
        return self.inventory.masses(density)

    def enthalpy_profiles(self) -> tuple[np.ndarray, np.ndarray]:
        """Coolant enthalpy per layer, kJ/kg, two arrays of ``(n_layers,)``.

        The first averages every heated channel, the second the channels of
        the ejected assembly, both by area.
        """
        enthalpy = 0.001 * self.channel.enthalpy
        heated = self.inventory.heated_nodes
        return tuple(
            np.bincount(self._layer, weights=self._volumes * chosen * enthalpy)
            / np.bincount(self._layer, weights=self._volumes * chosen)
            for chosen in (heated, self._ejected)
        )

    def hottest_cladding(self) -> list:
        """Highest cladding surface temperature, C, its layer, row and column.

        Layers count from the bottom reflector, assemblies from low y and x.
        """
        surface = self._pin_state.clad_outer
        node = int(np.argmax(surface))
        place = (self._layer[node], self._row[node], self._column[node])
        return [float(surface[node]) - 273.15, *(int(index) for index in place)]

    def mean_doppler(self) -> float:
        """Fuel volume-average Doppler temperature, C."""
        weights = self._volumes * self._fuelled
        return float(np.average(self._pin_state.doppler, weights=weights)) - 273.15

    def peak_centreline(self) -> float:
        """Highest pellet centreline temperature, C."""
        return float(self._pin_state.centre.max()) - 273.15


def lattice_indices(geometry: openndm.Geometry) -> tuple[np.ndarray, ...]:
    """Lattice indices ``(k, j, i)`` of every node, each ``(n_nodes,)``."""
    mapping = np.asarray(geometry.lattice_to_node).reshape(geometry.shape)
    active = np.argwhere(mapping >= 0)
    order = np.argsort(mapping[mapping >= 0])
    return tuple(active[order].T)


def whole_assembly_factor(case: str, mesh: openndm.Geometry) -> np.ndarray:
    """Whole-assembly area over the area of each node of ``mesh``."""
    data = build.geometry_of(case)
    full = max(data["dx"]) * max(data["dy"])
    height = np.asarray(mesh.dz)[lattice_indices(mesh)[0]]
    return full * height / np.asarray(mesh.volumes)


class Core:
    """One NEACRP core under one set of options, with its thermal feedback.

    Every node carries its own composition, written directly from the local
    state and the rod insertion.

    Parameters
    ----------
    options : Options
    """

    def __init__(self, options: Options) -> None:
        self.options = options
        case = options.case
        deck_planes = axial_planes(case, "base", 1)
        planes = axial_planes(case, options.mesh, options.split)
        use_radial_mesh(case, options.radial)
        use_axial_mesh(case, planes)
        self.planes = planes
        self.card = deck.CASES[case]
        self.geometry, self.base = build.per_node_geometry(case)
        k, j, i = lattice_indices(self.geometry)
        self._low, self._high = planes[:-1][k], planes[1:][k]
        data = build.geometry_of(case)
        rows, columns = build.assembly_columns(case)
        self._bank = printed_banks(case)[rows[j], columns[i]]
        self.layer = k
        self.deck_layer = np.searchsorted(deck_planes, 0.5 * (self._low + self._high))
        self.assembly = rows[j] * len(data["x_div"]) + columns[i]
        self.column = j * self.geometry.shape[2] + i
        self.fuel_layers = int(np.sum((planes[1:] > 30.001) & (planes[1:] < 397.301)))
        self.widths = data["dz"]
        self.positions = np.array(self.card["positions"], dtype=float)
        self.ppm = deck.BORON_REFERENCE
        fuel, moderator, density = build.hzp_state()
        n = self.base.size
        self._state = (
            np.full(n, fuel),
            np.full(n, moderator),
            np.full(n, density),
        )
        self._set_up_increments()
        self.library = openndm.XSLibrary(deck.N_GROUPS, n)
        self.library.set_delayed(BETA, DECAY)
        for node in range(n):
            self.library.set_composition(node, inv_velocity=INVERSE_VELOCITY)
        self.write_library()
        self.settings = tight_settings(
            kernel=options.kernel, dhat_limit=options.dhat_limit
        )
        self.model = openndm.Model(self.geometry, self.library, self.settings)
        self.thermal = Channels(options, self.geometry)
        self.picard_iterations = 0

    def _set_up_increments(self) -> None:
        absorber = np.asarray(self.card["rod_delta"], dtype=float)[self.base].copy()
        reflector = np.isin(self.base, build.REFLECTOR)
        absorber[reflector, :, 2:4] = 0.0
        self._absorber = absorber
        self._driver = np.broadcast_to(DRIVER_DELTA, absorber.shape)

    @property
    def state(self) -> tuple[np.ndarray, ...]:
        """Doppler and moderator temperature, K, and density, g/cm^3, per node.

        Setting it leaves the library as it was until :meth:`write_library`.
        """
        return self._state

    @state.setter
    def state(self, fields: tuple[np.ndarray, ...]) -> None:
        self._state = fields

    @property
    def fuelled(self) -> np.ndarray:
        """Whether each node holds fuel, ``(n_nodes,)``."""
        return ~np.isin(self.base, build.REFLECTOR)

    def peaking(self, result: openndm.Result) -> dict:
        """Peaking factors of nodes and of whole assemblies.

        ``f_xy`` collapses the height, ``f_q`` keeps the layers of the mesh and
        ``f_q_deck_layers`` those of the deck.
        """
        volumes = np.asarray(self.geometry.volumes)
        n_assemblies = self.assembly.max() + 1
        regions = {
            "f_xy_node": self.column,
            "f_xy_assembly": self.assembly,
            "f_q_assembly": self.layer * n_assemblies + self.assembly,
            "f_q_deck_layers": self.deck_layer * n_assemblies + self.assembly,
        }
        power = np.asarray(result.power)
        return {
            name: peaking_factor(power, volumes, self.fuelled, region)
            for name, region in regions.items()
        }

    @property
    def ejected(self) -> int:
        """Index of the ejected bank into :attr:`positions`."""
        return EJECTED_BANK[self.options.case] - 1

    def inserted_fractions(self) -> tuple[np.ndarray, np.ndarray]:
        """Share of each node holding absorber and driver, ``(n_nodes,)`` each."""
        tips = self.card["zero_position"] + self.card["step_size"] * self.positions
        tip = np.r_[np.inf, tips][self._bank]
        top = tip + ABSORBER_LENGTH if self.options.driver else np.inf
        width = self._high - self._low
        rod = np.clip((self._high - tip) / width, 0.0, 1.0)
        driver = np.clip((self._high - top) / width, 0.0, 1.0)
        return rod - driver, driver

    def write_library(self) -> None:
        """Write every node's cross sections from the state and the rods."""
        values = build.expanded_nodes(self.base, self.ppm, *self._state)
        absorber, driver = (
            share.reshape(-1, 1, 1) for share in self.inserted_fractions()
        )
        increment = absorber * self._absorber + driver * self._driver
        rodded = values.copy()
        rodded[:, :, :4] += increment[:, :, :4]
        rodded[:, :, 5:] += increment[:, :, 4:]
        diffusion = 1.0 / (3.0 * rodded[:, :, 0])
        if self.options.mix == "D":
            bare = values[:, :, 0]
            diffusion = (
                (1.0 - absorber - driver)[:, :, 0] / bare
                + absorber[:, :, 0] / (bare + self._absorber[:, :, 0])
                + driver[:, :, 0] / (bare + self._driver[:, :, 0])
            ) / 3.0
        for node in range(self.base.size):
            row = rodded[node]
            self.library.set_composition(
                node,
                D=diffusion[node],
                absorption=row[:, 1],
                nu_fission=row[:, 2],
                kappa_fission=row[:, 3],
                chi=row[:, 4],
                scatter=row[:, 5:7],
            )
        self.library.finalize(warn=False)

    def apply_state(self, temperatures: dict, densities: dict) -> None:
        """Take one thermal state into the cross sections."""
        self._state = (
            temperatures["doppler_temperature"],
            temperatures["moderator_temperature"],
            densities["moderator_density"] / 1000.0,
        )
        self.write_library()

    def coupled(self, power: float = 1.0) -> openndm.Result:
        """Converged coupled state at a fraction of the case's own power."""
        outcome = self.model.solve_coupled(
            self.thermal,
            self.apply_state,
            total_power=2.0 * self.card["power"],
            percent=0.5 * power * self.card["percent"],
            tolerance=1.0e-6,
            max_iterations=150,
            relaxation=steady.RELAXATION,
            warm_start=True,
        )
        self.picard_iterations += outcome.iterations
        return outcome.result

    def frozen(self) -> openndm.Result:
        """Static solve at the thermal state the library already holds."""
        self.write_library()
        self.model.refresh()
        return self.model.solve()

    def search_boron(self, guess: float) -> openndm.BoronSearchResult:
        """Critical boron with converged feedback, ppm."""

        def apply_boron(library: openndm.XSLibrary, ppm: float) -> None:
            self.ppm = ppm
            self.write_library()

        search = self.model.search_boron(
            apply_boron,
            guess=guess,
            bracket=(0.0, 3000.0),
            tolerance=1.0e-7,
            evaluate_state=self.coupled,
        )
        self.ppm = search.boron
        return search

    def eject(self) -> None:
        self.positions[self.ejected] = WITHDRAWN

    def restore(self) -> None:
        self.positions[self.ejected] = self.card["positions"][self.ejected]


def peaking_factor(
    density: np.ndarray, volumes: np.ndarray, fuelled: np.ndarray, region: np.ndarray
) -> float:
    """Highest regional mean power density over that of all the fuel.

    Every argument has one entry per node; ``region`` numbers what a node
    belongs to. Nodes without fuel count in neither mean.
    """
    weights = volumes * fuelled
    volume = np.bincount(region, weights=weights)
    power = np.bincount(region, weights=weights * density)
    held = volume > 0.0
    return float((power[held] / volume[held]).max() * volume.sum() / power.sum())


def pcm(k_in: float, k_out: float) -> float:
    """Reactivity between two eigenvalues, pcm."""
    return 1.0e5 * (1.0 / k_in - 1.0 / k_out)


def final_power(core: Core, expected: float) -> dict:
    """Power at which the ejected core is critical at fixed boron."""
    p0, p1 = expected, 1.01 * expected
    k0, k1 = core.coupled(p0).k_eff, core.coupled(p1).k_eff
    for _ in range(20):
        p0, k0, p1 = p1, k1, p1 - (k1 - 1.0) * (p1 - p0) / (k1 - k0)
        k1 = core.coupled(p1).k_eff
        if abs(k1 - 1.0) < 2.0e-7:
            return {
                "power": p1,
                "k_eff": k1,
                "doppler_C": core.thermal.mean_doppler(),
                "centreline_C": core.thermal.peak_centreline(),
            }
    raise RuntimeError(f"the power search stopped at P={p1}, k={k1}")


def step_schedule(refine: float, burst: float, end: float) -> list[tuple]:
    """Step stages as ``(start, stop, step length, step count)``, s.

    Steps are ``5 ms / refine`` until ``burst`` and ``50 ms / refine`` after.
    """
    stages = []
    for start, stop, base_step in (
        (0.0, burst, FINE_STEP),
        (burst, end, COARSE_STEP),
    ):
        count = round((stop - start) * refine / base_step)
        stages.append((start, stop, (stop - start) / count, count))
    return stages


def transient_peaks(history: list[list], burst: float) -> dict:
    """Highest power overall, and the highest before the steps lengthen.

    The first long step can raise the power on its own, so the two maxima can
    lie at different times.
    """
    fine = [row for row in history if row[0] <= burst + 1.0e-9]
    highest = max(history, key=lambda row: row[1])
    early = max(fine, key=lambda row: row[1])
    return {
        "peak_power": highest[1],
        "peak_time_s": highest[0],
        "early_peak_power": early[1],
        "early_peak_time_s": early[0],
    }


def saturation_celsius() -> float:
    """Saturation temperature at the system pressure, C."""
    water = openndm.IF97Water()
    return float(water.saturation_temperature(build.PRESSURE)) - 273.15


def enthalpy_row(thermal: Channels, now: float) -> dict:
    """Enthalpy profiles at one time, kJ/kg, bottom to top."""
    core_mean, ejected = thermal.enthalpy_profiles()
    return {
        "time_s": now,
        "core_mean_kJ_kg": core_mean.round(4).tolist(),
        "ejected_assembly_kJ_kg": ejected.round(4).tolist(),
    }


def eject_in_time(
    core: Core, refine: float, update: bool, end: float = 5.0, burst: float = 0.2
) -> dict:
    """Follow the ejection from the critical state for ``end`` seconds.

    Steps follow :func:`step_schedule`. Rows of ``history`` hold the time, s,
    the power over the case's rated power, the mean Doppler temperature, C,
    and the iterations. Rows of ``coolant_history`` hold the time, s, the
    coolant mass over its initial value, and the core mean and largest
    magnitude of :meth:`CoolantInventory.expelled_flow`. Rows of
    ``cladding_history`` hold the time and :meth:`Channels.hottest_cladding`,
    and ``enthalpy_history`` the profiles of :meth:`Channels.enthalpy_profiles`
    every :data:`FINE_STEP` at most.
    """
    core.restore()
    core.write_library()
    core.model = openndm.Model(core.geometry, core.library, core.settings)
    initial = core.coupled()
    if abs(initial.k_eff - 1.0) > 1.0e-6:
        raise RuntimeError(f"the initial state is not critical: {initial.k_eff}")
    rated = 2.0 * core.card["power"]
    transient = core.model.start_coupled_transient(
        core.thermal,
        core.apply_state,
        total_power=rated,
        percent=0.5 * core.card["percent"],
        theta=1.0,
        max_step_iterations=20000,
        step_tolerance=1.0e-9,
        transient_nodal_update=update,
        nodal_update_interval=20 if update else 1,
    )
    reference_power = core.card["power"]
    start = core.card["positions"][core.ejected]
    history = [
        [0.0, core.card["percent"] / 100.0, core.thermal.mean_doppler(), 0]
    ]
    inventory = core.thermal.inventory
    initial_mass = held = core.thermal.coolant_masses()
    coolant_history = [[0.0, 1.0, 0.0, 0.0]]
    cladding_history = [[0.0, *core.thermal.hottest_cladding()]]
    enthalpy_history = [enthalpy_row(core.thermal, 0.0)]
    stages = step_schedule(refine, burst, end)
    clock = time.perf_counter()
    for begin, _, dt, count in stages:
        for index in range(1, count + 1):
            now = begin + index * dt
            travelled = min(now / EJECTION_TIME, 1.0)
            core.positions[core.ejected] = start + (WITHDRAWN - start) * travelled
            core.write_library()
            step = transient.step(dt)
            history.append(
                [
                    now,
                    step.power / reference_power,
                    core.thermal.mean_doppler(),
                    step.neutronics.iterations,
                ]
            )
            previous, held = held, core.thermal.coolant_masses()
            expelled = inventory.expelled_flow(previous, held, dt)
            coolant_history.append(
                [
                    now,
                    inventory.core_mean(held) / inventory.core_mean(initial_mass),
                    inventory.core_mean(expelled),
                    float(expelled[np.argmax(np.abs(expelled))]),
                ]
            )
            cladding_history.append([now, *core.thermal.hottest_cladding()])
            if now - enthalpy_history[-1]["time_s"] > FINE_STEP - 1.0e-9:
                enthalpy_history.append(enthalpy_row(core.thermal, now))
    hottest = max(cladding_history, key=lambda row: row[1])
    return {
        "refine": refine,
        "updated_coupling": update,
        "burst_s": burst,
        "steps_s": [[stop, dt] for _, stop, dt, _ in stages],
        **transient_peaks(history, burst),
        "end_power": history[-1][1],
        "end_doppler_C": history[-1][2],
        "peak_cladding_C": hottest[1],
        "peak_cladding_time_s": hottest[0],
        "saturation_C": saturation_celsius(),
        "iterations": int(sum(row[3] for row in history)),
        "wall_s": time.perf_counter() - clock,
        "history": history,
        "coolant_history": coolant_history,
        "cladding_history": cladding_history,
        "enthalpy_history": enthalpy_history,
    }


def run_case(options: Options, args: argparse.Namespace) -> dict:
    """Run everything the command line asked of one case."""
    clock = time.perf_counter()
    core = Core(options)
    expected = reference.INITIAL_STEADY_STATE[options.case]
    guess = expected["boron_ppm"] if args.boron is None else args.boron
    search = core.search_boron(guess)
    record = {
        "options": vars(options),
        "solver_revision": solver_revision(),
        "nodes": core.geometry.n_nodes,
        "fuel_layers": core.fuel_layers,
        "widths_cm": core.widths,
        "planes_cm": core.planes.tolist(),
        "rod_tips_cm": rod_tips(options.case),
        "boron_ppm": search.boron,
        "k_eff": search.result.k_eff,
        "f_q": search.result.f_q,
        "peaking": core.peaking(search.result),
        "doppler_C": core.thermal.mean_doppler(),
        "centreline_C": core.thermal.peak_centreline(),
        "threads": os.environ.get("OMP_NUM_THREADS"),
        "reference": expected,
    }
    record["steady_wall_s"] = time.perf_counter() - clock
    k_in = search.result.k_eff
    if args.worth:
        core.eject()
        record["frozen_worth_pcm"] = pcm(k_in, core.frozen().k_eff)
        core.write_library()
        record["at_power_worth_pcm"] = pcm(k_in, core.coupled().k_eff)
    if args.final:
        core.eject()
        core.write_library()
        ending = reference.FINAL_STEADY_STATE[options.case]
        record["final"] = {**final_power(core, ending["power"]), "reference": ending}
    record["transients"] = []
    for refine in args.refine if args.transient else ():
        for update in {"frozen": [False], "updated": [True]}.get(
            args.coupling, [False, True]
        ):
            record["transients"].append(
                eject_in_time(core, refine, update, burst=args.burst)
            )
    record["picard_iterations"] = core.picard_iterations
    record["wall_s"] = time.perf_counter() - clock
    return record


def summary(record: dict) -> str:
    """One line per quantity, for the log."""
    keys = ("boron_ppm", "f_q", "doppler_C", "centreline_C")
    lines = [f"{record['options']}  layers {record['fuel_layers']}"]
    lines.append("  ".join(f"{key} {record[key]:.4f}" for key in keys))
    lines.append("  ".join(f"{k} {v:.4f}" for k, v in record["peaking"].items()))
    for key in ("frozen_worth_pcm", "at_power_worth_pcm"):
        if key in record:
            lines.append(f"{key} {record[key]:.3f}")
    if "final" in record:
        final = record["final"]
        lines.append(f"final power {final['power']:.5f} {final['doppler_C']:.2f} C")
    for t in record["transients"]:
        lines.append(
            f"refine {t['refine']} updated {t['updated_coupling']} "
            f"peak {t['peak_power']:.5f} at {t['peak_time_s']:.4f} s, "
            f"to {t['burst_s']:g} s {t['early_peak_power']:.5f} "
            f"at {t['early_peak_time_s']:.4f} s, "
            f"5 s {t['end_power']:.5f} {t['end_doppler_C']:.2f} C, "
            f"cladding {t['peak_cladding_C']:.2f} C "
            f"at {t['peak_cladding_time_s']:.4f} s, "
            f"{t['iterations']} iterations, {t['wall_s']:.0f} s"
        )
    lines.append(f"wall {record['wall_s']:.0f} s")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=tuple(EJECTED_BANK))
    parser.add_argument("--kernel", default="sanm")
    parser.add_argument(
        "--mesh", choices=("base", "graded", "inserted", "even"), default="base"
    )
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--rings", type=int, default=10)
    parser.add_argument("--film", type=float, default=steady.FILM_COEFFICIENT)
    parser.add_argument("--channels", choices=("assembly", "node"), default="assembly")
    parser.add_argument("--mix", choices=("D", "transport"), default="D")
    parser.add_argument("--driver", action="store_true")
    parser.add_argument("--fixed-coolant", action="store_true")
    parser.add_argument("--dhat-limit", type=float, default=10.0)
    parser.add_argument("--radial", type=int, default=2)
    parser.add_argument("--coolant", choices=tuple(CHANNEL_MODELS), default="average")
    parser.add_argument("--boron", type=float, help="first guess, ppm")
    parser.add_argument("--worth", action="store_true")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--transient", action="store_true")
    parser.add_argument("--refine", type=float, nargs="+", default=[1.0])
    parser.add_argument("--burst", type=float, default=0.2)
    parser.add_argument(
        "--coupling", choices=("frozen", "updated", "both"), default="frozen"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    names = Options.__dataclass_fields__
    options = Options(**{name: getattr(args, name) for name in names})
    record = run_case(options, args)
    print(summary(record), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
