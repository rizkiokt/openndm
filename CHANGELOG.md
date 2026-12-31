# Changelog

All notable changes to OpenNDM are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html) (NFR-QA-5).

## [Unreleased]

### Added

- `analytic/mms.py`: a manufactured solution with upscattering and thin nodes.
- IAEA-3D assembly powers at 8x8 nodes.
- **Causes of the NEACRP zero power peaks** (`benchmarks/studies.md`): 2x2
  thermal channels, 32 layers and upwind coolant enthalpy, one at a time, with
  the cladding surface temperature and the axial enthalpy per step.
- `neacrp/worth_study.py`: frozen worths per kernel and mesh, with uniform
  thermal fields, and the importance-weighted ejection.
- C2 on 34 and 66 layers, and assembly peaking factors at full power.
- The failing tip meshes with flat axial leakage and with relaxed interior
  corrections, from a patched solver kept with the records.
- `openmc_slab/run.py`: P1 and P3 scattering in a two-region slab.
- `openmc_colorset/core.py`: a small core with a water reflector and vacuum
  boundary.
- The rodded colorset with 8.3 times the histories. `run.py --entropy pin`
  resolves the source entropy by pin.

## [0.6.0] - 2026-12-30

There is no 0.5.0 release.

### Added

- **A time series from a transient** (FR-KIN-6, #152). `Transient.history`
  and `CoupledTransient.history` hold one record per step, oldest first, and
  `CoupledTransientStep` gains `peak_temperatures` and `mean_temperatures`,
  one entry per field the thermal solver names.
  `write_statepoint(transient=...)` writes the series into the file's
  `transient` group, and `StatePoint.transient_steps`, `peak_temperatures`
  and `mean_temperatures` read it back. Dynamic reactivity and node fields at
  chosen times are still missing.
- **Nodal coupling updated inside a time step** (FR-KIN-2).
  `Settings.transient_nodal_update` re-solves the two-node problems with the
  time and delayed terms in them, instead of holding the static corrections.
  Off by default, so existing results do not move.
- **`RodSchedule`, bank positions against time** (FR-KIN-4, #145). Piecewise
  linear, applied before every step by `start_transient(rod_schedule=...)` and
  `start_coupled_transient`, with the cusping mixture re-weighted.
  `step_lengths` splits an interval so that steps end at the corners of the
  motion. The LMW deck uses it; its power history agrees to 4e-14.
- `ControlRods.check_position` checks a position without moving the bank.
- `Model.coupling_coefficients` returns the finite difference and corrected
  coupling of every surface, also after a solve that failed.
- **Sensitivity studies** (`benchmarks/studies.md`): NEACRP full-power states
  and ejections over mesh, film coefficient, channels and rod mixing; the A1
  ejection; IAEA-3D and BIBLIS-2D assembly powers against published maps; a
  rodded OpenMC colorset; failing nodal iterations; and timings.
- Study options and records: `--mesh even` in `neacrp/study.py`, the peak
  before the steps lengthen and the coolant outflow the constant mass flow
  omits. Records name the solver revision. New runs of B1 and C1 at 1.25 ms,
  B2 on 66 layers with 5 ms steps to 0.30 s and without rod-tip planes, and
  IAEA-3D with 4x4 nodes and 5 cm layers.
- `--unrodded` in `openmc_colorset/run.py`, the colorset with fuel in the
  absorber positions, and its records.
- Tests for the IAEA fuel assembly count, for the 2D assembly powers against
  ANL-7416, and for refined-mesh eigenvalues to 2 pcm in 2D and 15 pcm in 3D.

### Fixed

- **A time step that does not converge raises `ConvergenceError`.** It used to
  stop at `max_step_iterations` and return its last iterate, with only
  `TransientStep.converged` to show it. The transient stays at the start of
  the step, so it can be retried. The default `max_step_iterations` goes from
  50 to 20000. Steps that needed more than 50 iterations change; the others do
  not.
- **The IAEA-2D and IAEA-3D decks now solve the benchmark.** IAEA results from
  0.4.0 and earlier are superseded. The earlier entries below that "corrected"
  the core map and the rod orientation were wrong: they left a core of 201
  fuel assemblies instead of 177, and inserted the rods of the map over the
  upper 260 cm instead of the full height. The decks also had full-width
  assemblies on the symmetry lines, zero flux outer faces instead of no
  incoming current, no axial buckling in 2D and no partial rod in 3D. The
  errors cancelled to within 100 pcm. Inputs now follow KOMODO's `IAEA2D` and
  `IAEA3Ds`, checked against ANL-7416 Supplement 2. The solver is unchanged.

  | | 0.4.0 | now |
  |---|---|---|
  | IAEA-2D, NEM, 2×2 | -4.9 pcm | +0.2 pcm |
  | IAEA-2D, SANM, 2×2 | +0.4 pcm | +6.0 pcm |
  | IAEA-2D, converged | -6.3 pcm | -0.0 pcm |
  | IAEA-3D, NEM, 2×2, 10 cm layers | +36.9 pcm | +2.6 pcm |
  | IAEA-3D, SANM, 2×2, 10 cm layers | +44.2 pcm | +10.5 pcm |

  The 0.4.0 2D figures are against 1.02959, the new ones against 1.029585.
- **Pellet temperatures no longer depend on the ring count.** `PinConduction`
  took a temperature-dependent conductivity at each ring's outer boundary,
  which is first order in `n_rings` and left the pellet too cold. It now uses
  the integral mean over the ring, steady and transient. NEACRP with ten
  rings, difference from the published values:

  | | 0.4.0 | now |
  |---|---|---|
  | A2 critical boron | -0.8 ppm | -2.8 ppm |
  | B2 critical boron | +2.1 ppm | +0.3 ppm |
  | A2 mean Doppler | -1.2 K | +3.4 K |
  | A2 peak centreline | -8 K | +44 K |

  The closer 0.4.0 temperatures were a cancellation, not better agreement.
- **The coolant stores heat in a transient** (#146). `ChannelModel.advance`
  integrated it as in steady state, so directly deposited heat thinned the
  whole channel at once. A step now carries the coolant's heat capacity and
  its transit. Steady states do not move. NEACRP ejection peaks at 5 ms steps:

  | | before | now | PANTHER 1997, 1993 |
  |---|---|---|---|
  | A1 | 0.745 | 1.362 | 1.27, 1.18 |
  | B1 | 1.324 | 2.449 | 2.32, 2.44 |
  | C1 | 2.071 | 5.184 | 4.41, 4.77 |
  | A2 | 1.0801 | 1.0824 | 1.083, 1.080 |
- **SANM on very thin nodes.** The closed-form flux moments cancelled to two
  powers of `Sigma_r h^2 / D`, so the quadratic source moment was 0.2% off at
  1e-3 and had no correct digit at 1e-4. A power series now takes over below
  1. No benchmark moves: the IAEA and BIBLIS decks sit above that range.
- **The LMW time step was never the error.** The deck stopped every step at the
  default 50 iterations, unconverged, and the docs read the result as a first
  order time discretisation 3.4% off at 0.25 s. With converged steps the peak
  is 1.7247 at any step from 1 s to 0.0625 s, against 1.66 before, and
  Crank-Nicolson is second order there. The claims in the theory manual,
  status page, roadmap and the 0.3.0 entry below are superseded.
- `benchmarks/performance` takes the corrected map and is described as
  IAEA-derived. One of its shuffle swaps moved, because the old one would now
  put a reflector in the core.

## [0.4.0] - 2026-12-03

### Added

- **Loading pattern mutation by position label** (FR-OPT-7, #158).
  `Geometry.labels` is a letter-number grid, `A1` at the low-x, low-y corner,
  and `from_lattice(labels=...)` overrides it; `Geometry.position` resolves a
  label or an index. `Model.swap_assemblies`, `set_composition`,
  `set_rotation` and the new `rotate_assembly` take either, and move the whole
  axial column. A position inactive on any plane is refused with nothing
  changed, where `swap_assemblies` used to leave the planes it had already
  swapped.
- **`PinConduction.step`, transient pin conduction** (FR-MODE-7). Backward
  Euler with heat stored in each pellet ring and the cladding, given
  `fuel_density`, `clad_density`, `fuel_heat_capacity` and
  `clad_heat_capacity`. An unbounded step reproduces `solve` to 1e-12, a step
  conserves the stored energy to 1e-10, and a lumped pin converges on its
  analytic time constant at order 1.0. `PinState.surface_heat_rate` is the
  heat reaching the coolant, which in a transient is not the fission power.
- **`ChannelModel.advance`, a transient channel**, and the
  `TransientThermalSolver` protocol it satisfies. The coolant takes the heat
  leaving the cladding and stores none of its own. A step conserves energy
  between pins and coolant to 1e-12, and an unbounded step reproduces `solve`.
- **`Model.start_coupled_transient`, a transient with feedback** (FR-MODE-7).
  Each step advances the neutronics on the thermal state at its start, then
  the thermal solver on the power at its end, then calls `apply_state`.
  First order in the step: a 1.2 beta Doppler burst converges on point
  kinetics with feedback at order 1.0, peak power within 0.75% at 1 ms. A
  null transient from `solve_coupled` holds its power to 1e-10. Also
  `Transient.fission_power`, the node power of the current flux.

- **NFR-PERF-3 measured for the first time** (#154). `benchmarks/performance`
  now couples the NFR-PERF-1 problem to one channel per assembly: **0.42 s
  against < 5 s** in four Picard iterations, single-threaded and warm started,
  on an Intel Xeon at 2.10 GHz. The IAEA data carries no temperature
  dependence, so the deck branches it on a 5% absorption swing of its own; the
  time is the case the requirement names and the eigenvalue is not an IAEA
  number. NFR-PERF-4 is still blocked on adaptive time stepping.
- Eight documented module constants are now in their modules' `__all__`, and
  so on the API reference page.

### Changed

- **Invalid input to `Geometry`, `Settings` and `XSLibrary.extrapolation`
  raises `InputError`**, as the rest of the package does (#134). It was a bare
  `ValueError`. `InputError` derives from `OpenNDMError`, not `ValueError`, so
  code catching `ValueError` around these calls must catch `InputError`
  instead. Messages are unchanged.

### Fixed

- **`Result.power` is a power density, normalised to a volume-weighted mean of
  1** (#98). It was the power integrated over each node, which
  `absolute_power`, `radial_power` and `axial_power` then weighted by volume
  again. Uniform meshes are unchanged: analytic, IAEA-2D, IAEA-3D and
  BIBLIS-2D print the same digits. On NEACRP's uneven axial mesh A1's `f_q`
  goes from 4.03 to 3.09 against 2.87, and the coupled cases now hand the
  thermal-hydraulics the right power shape: A2's peak centreline temperature
  moves from +83 K to -8 K against the reference, F_Q from +9.1% to +3.8%,
  and the critical boron from -1.7 to -0.8 ppm.

### Documentation

- The theory manual gains the steady channel energy balance, the two-phase
  closure, steady pin conduction and the Doppler temperature (§12a–c),
  transient pin conduction (§13) and the transient with feedback (§14).
- Every public module, class and function carries a numpy-convention
  docstring with shapes and units, enforced by ruff's `D` rules, and every
  public signature is annotated.

## [0.3.0] - 2026-09-29

### Documentation

- The theory manual's equations are written in LaTeX, so Read the Docs renders
  them; most were plain text in code blocks. Status, roadmap, README, user
  guide and architecture notes brought up to date with the work since 0.2.0,
  and the benchmark figures re-measured after the one-node boundary problem.
  `Transient`, `TransientStep` and `SATURATION_REGION3_PRESSURE` now appear in
  the API reference.

### Fixed

- **`Model.refresh()` keeps the flux, so warm start survives a change to the
  model** (#82). It used to clear the flux, so every perturbed re-solve started
  cold whatever `warm_start` said. It now rebuilds `D̃` and keeps the flux and
  `D̂`; a cold solve discards both and is bit-identical to before. On the
  shuffled case in `benchmarks/performance` the warm solve drops from 20 outers
  to 18, **1.15×** against the 2× FR-OPT-3 asks for. Re-solving after a swap
  that changes nothing takes 2 outers instead of 104 on IAEA-2D. The eigenvalue
  is unchanged: warm and cold agree to 0.0002 pcm when both are converged
  tightly. `ControlRods.worth_curve` and `Model.sweep` now warm start as their
  defaults said they did; a worth curve moves by at most 1e-5 pcm.

  A retained adjoint solution is dropped on refresh, because it rests on the
  forward `D̂` of the old model. Keeping it put a warm adjoint solve 569 pcm
  off after swapping IAEA-2D's rodded centre with outer fuel.

- **Guide tubes no longer borrow the fuel pin's radius.** `PinGeometry` took
  a guide tube to be a fuel pin with the heat turned off, because KOMODO's
  `%THER` card gives one set of radii and a guide tube count and nothing else.
  NEACRP-L-335 Table 2.7 does give one: a guide tube is 12.259 mm across where
  a fuel pin is 9.517 mm, so it displaces 1.66 times the coolant.

  `guide_tube_radius` is optional and defaults to the cladding's outer radius,
  so a deck that does not measure them separately is unchanged bit for bit.
  With the NEACRP value the assembly flow area falls from 257.247 cm^2 to
  245.523 cm^2 (**-4.6%**) and the hydraulic diameter from 11.9087 mm to
  11.0895 mm (**-6.9%**).

  No result on `main` moves: nothing in the solver reads either quantity yet.
  They feed `mass_flux` and whatever film correlation eventually lands, which
  is when this would have started quietly biasing a heat transfer coefficient.

### Added

- **`Geometry.from_openmc` builds the core from an `openmc.RectLattice`**
  (FR-GEO-7, #42). The pitch and core map come from the lattice, so they can
  no longer drift from the OpenMC model. `openndm.gc.lattice_universes`
  returns the universes to tally over, in composition order, so the MGXS
  library and the map share one ordering. The IAEA quarter core built this
  way gives the hand-built eigenvalue exactly.

- **The NEACRP rod ejection benchmark, initial steady states**
  (`benchmarks/neacrp/`, #95, #97, #99). The deck is parsed from KOMODO's
  sample and checked against NEACRP-L-335. Against the published critical
  boron of NEA/NSC/DOC(93)25 Table 3.1: within **3.5 ppm** on the three hot
  zero power cases and **1.7 ppm** on the three coupled full power cases, with
  the core-average Doppler temperature within **0.7 K**. The peaking factors
  are reported but not verified; F_Q is 6 to 13% high and the reference's
  definition is not yet settled.

- **A boron search against a coupled state** (`Model.search_boron(
  evaluate_state=...)`, #96). Any callable returning a `Result` replaces the
  single static solve per candidate, so each concentration can be evaluated
  against a converged thermal-hydraulic state.

- **The NEACRP thermophysical correlations, cited and opt-in**
  (`openndm.neacrp_fuel_conductivity` and three companions). #70 shipped no
  conductivity correlation on purpose: the published ones are
  temperature-dependent and writing one from memory is the failure
  `benchmarks/README.md` records. The benchmark specification supplies them,
  so they can be transcribed from a source rather than invented.

  NEACRP-L-335 Section 2.7, "Participants of the benchmark should use the
  following reference relations":

  ```
  lambda_UO2        = 1.05 + 2150 / (T - 73.15)
  lambda_Zircaloy-4 = 7.51 + 2.09e-2 T - 1.45e-5 T^2 + 7.67e-9 T^3
  cp_UO2            = 162.3 + 0.3038 T - 2.391e-4 T^2 + 6.404e-8 T^3
  cp_Zircaloy-4     = 252.54 + 0.11474 T
  ```

  They drop straight into `PinConduction(fuel_conductivity=...,
  clad_conductivity=...)` and remain something a caller opts into, never a
  default. The fuel conductivity refuses its own pole at 73.15 K rather than
  returning a negative number. The two heat capacities have no consumer --
  steady conduction does not read a heat capacity -- and ship anyway because
  they are printed beside the other two and a later trip back to the
  specification is a worse outcome than four unused lines.

  The four relations sit in the page's image layer, not its text layer, so
  they were read from a render of the page rather than extracted.

  **Correction to the issue that asked for this.** It originally proposed the
  gap conductance correlation `0.044 P^2 + 0.68 P + 5561.0` from the 1991
  *draft*, NEACRP-A-1122. The final specification supersedes it with a
  constant, `k_gap = 1e4 W/m^2 K`, which `gap_conductance=1.0e4` already
  expresses. Draft and final also disagree on the radial power profile in the
  pin: the draft shapes it with `gamma = 1.05`, the final says flat.

- **Homogeneous equilibrium two-phase channel** (`ChannelModel(two_phase=True)`,
  FR-TH-5). The enthalpy integration does not change; only its inversion does.
  Above the saturated liquid enthalpy the coolant temperature stops at the
  boiling point and the surplus enthalpy becomes equilibrium quality, void
  fraction and a mixture density, reported through the existing
  `moderator_temperature` and `moderator_density` fields plus new `quality`
  and `void_fraction` accessors.

  **A channel that stays subcooled is bit-identical with and without it.** The
  subcooled nodes take the same code path they always did, so this extends the
  range of validity rather than changing the model. That is the check the
  issue asked for and it holds with `==`, not a tolerance.

  At unit slip the void fraction is the homogeneous relation and the mixture
  density it implies is exactly the inverse of the mass-weighted specific
  volume, verified to 1e-12. Quality and void are zero at and below the
  saturated liquid enthalpy and rise monotonically above it; the mixture
  density is bracketed by the two phase densities everywhere.

  `slip_ratio` is injectable for a caller wanting a drift-flux correction, and
  **no published slip correlation ships**, on the same grounds as the fuel
  conductivities. A channel driven past the saturated vapour enthalpy raises
  and says it has boiled dry, rather than reporting superheated steam it does
  not model. The backend must satisfy `SaturationProperties`, so a two-phase
  channel on `ConstantWater` is refused at construction.

- **IAPWS-IF97 region 2 and both sides of the saturation line** (FR-TH-3).
  `IF97Water` gains `vapour_specific_volume`, `vapour_density`,
  `vapour_enthalpy` and `vapour_specific_heat` for steam, `region23_pressure`
  for the B23 boundary, and `saturated_liquid_enthalpy`,
  `saturated_vapour_enthalpy`, `saturated_liquid_density`,
  `saturated_vapour_density` and `latent_heat` for the line itself. That is
  what a two-phase channel needs and what region 1 alone could not give.

  Verified against the release's own program-verification values: Table 15 for
  region 2, to the nine significant figures it prints, and the B23 point of
  Section 4. Cross-checked against the independent `iapws` package to 1e-9
  over 60 pressures along the saturation line.

  The 52 coefficients of Tables 10 and 11 were recovered from the R7-97(2012)
  PDF positionally, because the exponents are superscript glyphs that plain
  text extraction silently drops -- `× 10⁻²` comes out as `10`. Table 15 is
  what proves they came across intact.

  `SaturationProperties` is a **separate** runtime-checkable protocol rather
  than four more methods on `WaterProperties`. A single-phase channel never
  asks for these, and folding them in would make `ConstantWater` and every
  external adapter incomplete for no gain. A two-phase model tests
  `isinstance(water, SaturationProperties)` before it starts.

  **Region 3 is not implemented.** The saturation line is therefore reachable
  only up to `SATURATION_REGION3_PRESSURE`, 16.529 MPa, where it meets the B23
  boundary and both phases become region 3. A PWR at 15.5 MPa is below that
  and a BWR at 7 MPa far below. Above it the accessors raise and say why,
  rather than extrapolating regions 1 and 2 into a range they were not fitted
  for.

- **Coupled steady state with thermal-hydraulic feedback**
  (`Model.solve_coupled`, FR-MODE-6). Solve, hand the node power to a
  `ThermalSolver`, push the temperatures and densities back into the cross
  sections, repeat until the power stops moving. The feedback model stays in
  the caller's `apply_state`, the way `search_boron` keeps the boron model
  there: nothing in the driver reads a temperature or knows what a branch axis
  is. Returns a `CoupledResult` carrying the final `Result`, the node power in
  watts, the converged fields and the per-iteration history.

  A library with no temperature dependence returns the uncoupled eigenvalue to
  1e-12 in a single Picard iteration. On a test slab with a 5% Doppler swing
  the loop converges in 10 iterations and moves `k_eff` by -3590 pcm,
  monotonically in power. An exhausted iteration cap raises rather than
  returning an unconverged state.

- **`CompositionMapping`** (`openndm.CompositionMapping`, FR-TH-7), reducing a
  per-node field onto the compositions that carry it, weighted by volume or by
  anything else the caller supplies -- node power is the other useful choice,
  since the Doppler temperature that matters is where the fissions are. This
  is where the constraint that cross sections live per composition is made
  explicit rather than left implicit in the core map.

- **`XSLibrary.interpolate_by_composition`**, collapsing a branch grid with a
  *different state per composition*, which `interpolate` cannot do and which a
  coupled solve cannot do without. `out=` writes into an existing library in
  place, which is what `solve_coupled` needs: the solver holds a reference to
  its library, so replacing the object would strand it. The grid is
  interpolated once per distinct state row.

- **The user guide's thermal-hydraulics section, rewritten around what now
  exists.** It said "there is no built-in thermal-hydraulics model yet" and
  "there is no channel model yet", both untrue since the channel and pin
  models landed. It now covers the coupled steady state end to end, including
  the per-composition constraint and what `direct_heating` does and does not
  change.

- **Radial fuel pin conduction and the Doppler temperature**
  (`openndm.PinConduction`, FR-TH-2, FR-TH-4). A radial mesh across the pellet,
  then the pellet-to-clad gap, the cladding and the film in series. Attach one
  to a `ChannelModel` with `conduction=` and it reports `fuel_temperature`, the
  volume-average pellet temperature, and `doppler_temperature` alongside the
  coolant.

  The conduction equation is integrated exactly across each ring, so a constant
  conductivity reproduces the analytic parabola `T(r) = T_s + q'''(R^2 -
  r^2)/(4k)` at every ring boundary, to 4e-16 relative at ring counts from 1 to
  200. The volume average is integrated on `r^2`, on which that profile is
  linear, so it is exact as well and lands exactly midway between centre and
  surface. Gap, cladding and film each carry their closed-form drop to 1e-13.

  `doppler_weight` is the weight on the pellet surface, defaulting to the 0.7
  surface / 0.3 centre convention FR-TH-4 names. At 0.5 it reproduces the
  volume average exactly.

  **No conductivity correlation is written here.** Fuel and cladding
  conductivities, the gap conductance and the film coefficient are all
  injected, as a constant or a callable, the way `WaterProperties` backends
  are. The published correlations are temperature-dependent and a correlation
  written from memory is a failure this project has already paid for once. A
  callable is evaluated at each ring's outer boundary, which converges first
  order in the ring count -- 3.02 K, 1.49 K and 0.74 K at 25, 50 and 100 rings
  on a test correlation -- where a constant is exact at any count.

  This also closes the other half of the direct-heating check from #85: raising
  the fraction deposited straight in the coolant lowers the fuel temperature
  while the outlet temperature does not move.

- **Single-phase closed-channel coolant model** (`openndm.ChannelModel`,
  FR-TH-1, FR-TH-6). One channel per radial column of the core map, carrying a
  fixed mass flow at constant pressure, so the only conservation law left is
  energy. Enthalpy is integrated up the channel and inverted through the
  `WaterProperties` backend for temperature and density, reported per node as
  `moderator_temperature` and `moderator_density`. It is a `ThermalSolver`, so
  it drives `PicardCoupling` exactly as an external solver would.

  Against `ConstantWater` the channel has a closed-form answer and matches it
  to 1e-12 relative, for uniform power and for a cosine shape. Against
  `IF97Water` the enthalpy rise carries the power put in to 1e-9 relative, and
  the outlet temperature is identical at 5, 10 and 40 axial nodes.

  The fraction of heat deposited directly in the coolant does **not** change
  the outlet temperature: in steady state every watt reaches the coolant
  whichever route it takes. It splits the power between coolant and pin, and so
  sets `linear_heat_rate`, which is what a conduction model consumes.

  `PinGeometry` holds the fuel radius, gap, cladding, pitch and rod counts and
  derives the flow area, the heated and wetted perimeters and the hydraulic
  diameter. `absolute_power` turns `Result.power`, which is normalised to a
  mean of one, into watts per node.

- **The performance acceptance cases, run for the first time**
  (`benchmarks/performance/`, NFR-PERF-1 to NFR-PERF-7). The specification has
  stated numeric targets since the beginning and none of them had ever been
  measured. The deck names the hardware, governor, build type and compiler in
  its output, because a target without a machine is not a claim.

  On an AMD Ryzen 9 6900HX, 8 physical cores, Release with OpenMP: NFR-PERF-1
  181 ms against 1 s, NFR-PERF-2 1.9 s against 10 s, NFR-PERF-5 70 MB against
  500 MB, NFR-PERF-6 104 ms against 0.3 s. All four pass with at least a factor
  of five in hand.

  **Two fail, and both were previously carried as unmeasured `partial`.**

  NFR-PERF-7 asks for 60% parallel efficiency on eight threads and gets **32%**
  -- 1.79x on two threads, 2.36x on four, 2.55x on eight. Amdahl implies a 31%
  serial fraction, which is the price of the serial ILU0 triangular solves that
  FR-SOL-7 has been calling `partial` without a number. Measured on 16200 nodes
  at eight groups, and 25% at 28800 nodes, so it is not a small-problem
  artefact. The eigenvalue is bit-identical on every thread count, so FR-OPT-4
  holds.

  FR-OPT-3 asks for a 2x warm-start speedup on a shuffled loading pattern and
  gets **0.99x**. Warm start itself works, and dramatically -- re-solving an
  unchanged model takes 2 outers instead of 24 -- but every way of changing the
  model requires `Model.refresh()`, and `refresh()` clears the flux, so there
  is nothing left to start from. Skipping the refresh is 2x faster and 366 pcm
  wrong.

  NFR-PERF-3 and NFR-PERF-4 cannot be run: one needs the coupled steady state,
  the other names adaptive time stepping, and neither exists.

  Not wired into CI. Timing on a shared runner is noisy enough to turn a
  performance gate into a disabled performance gate; report first.

### Fixed

- **A state on the saturation line no longer fails the region checks.**
  Eq. (30) and Eq. (31) invert each other to about a part in 1e10 rather
  than exactly, so a state built as
  `(p, water.saturation_temperature(p))` -- which is what the library's
  own round trip produces -- landed a hair on the wrong side of the
  boundary and raised. Both phases are defined there, so the region checks
  now carry a 1e-9 relative slack and the boiling temperature is held
  inside region 1's range.

- **A boundary Dhat update outside the trusted band is now discarded rather
  than clamped**, which is what actually fixes the multi-group convergence the
  under-relaxation of #79 only partly addressed. Damping removed the two-cycle
  at one node per assembly; on a 2x2 radially refined eight-group core it did
  not, and no damping factor above 0.2 converged at all.

  The clamp was the cause. A one-node correction that lands outside
  `dhat_limit` has been asked for a current the coarse mesh cannot express as
  Dhat times a node flux, so saturating it at the limit replaces an
  untrustworthy number with a large wrong one. Discarding it keeps the value
  that face already had, which on the first update is the finite difference
  coupling -- the right thing to fall back to.

  With it the refined eight-group core converges in 25 outers undamped and 16
  damped, against not at all before. Interior faces still clamp, as PARCS and
  KOMODO do: their Dhat divides by the sum of two node fluxes and does not
  reach the band in the first place.

  Every eigenvalue, error and convergence order reported for #77 is unchanged.

- **The boundary Dhat update no longer oscillates on a multi-group deck.**
  The one-node boundary problem added in #77 writes a face current as `Dhat`
  times the node-average flux. In an intermediate group of a long down-scatter
  chain, at a zero flux face, the flux there is small next to the within-node
  source driving it, so that ratio is badly conditioned: the undamped update
  overshot, saturated against `dhat_limit` and settled into a two-cycle,
  alternating by 1e-4 in k forever instead of converging.

  `Settings.boundary_relaxation` damps the step and defaults to 0.5. On an
  eight-group deck both nodal kernels go from not converging in 3000 outers to
  converging in 18 and 20, which is what they took before #77. Interior faces
  are not damped: their `Dhat` divides by the sum of two node fluxes and is
  tied to a neighbour by continuity, so it does not have the same
  conditioning.

  Every eigenvalue, error and convergence order reported for #77 is unchanged,
  because damping alters the path to the fixed point and not the fixed point.

  This went unnoticed because **nothing in the test suite had more than two
  groups**. `conftest.chain_library` now builds an eight-group deck by
  resolving the IAEA fast group into a chain, and the suite solves it with all
  three kernels.

### Changed

- **The nonlinear nodal correction now covers boundary faces** (FR-SOL-4), and
  the transverse leakage of a boundary node is fitted linearly rather than by
  repeating its own average. Both nodal kernels gain roughly two orders of
  accuracy on every problem with an analytic answer.

  `Kernel` gains an optional `solve_boundary`, a one-node problem in which the
  node-average constraint and the boundary condition determine the within-node
  shape. SANM has one free coefficient and NEM two, the second closed by the
  coarse-mesh current at the node's interior face. Both are exactly determined,
  with none of the two-node problem's continuity rows.

  The leakage fit is the other half and neither works without it. A boundary
  node has only two of the three averages the quadratic needs; repeating its
  own asserts a mirror symmetry that only a reflective face actually has. It is
  now a linear fit through the two real averages on any other face, which is
  what KOMODO does. The one-node problem *on its own* made every
  three-dimensional case worse, because it made the boundary current depend on
  a leakage shape that had been wrong all along without anything reading it.

  | | before | after |
  |---|---|---|
  | 1D slab, SANM | 231 to 4.0 pcm | exact |
  | Reflected slab, SANM | 1.8e-5 | round-off on any mesh |
  | Bare cuboid, 32 per side | 3.45 pcm | 0.014 pcm |
  | Bare cuboid observed order | 2.0 | 4.2 |
  | Manufactured solution, 32 per side | 1.13e-4 | 4.2e-6 |
  | IAEA-2D, NEM, 2 nodes per assembly | -20.7 pcm | +1.4 pcm |
  | IAEA-2D, SANM, 1 node per assembly | +2.5 pcm | +27.8 pcm |

  That last row is the one regression and it is a lost cancellation, not lost
  accuracy: SANM's boundary error used to run against its coarse-mesh error on
  that one problem. The converged eigenvalue is unchanged at 1.029527, and both
  kernels still reach it.

  A node that spans the core along an axis keeps the finite difference coupling
  on both of its faces there: with no interior surface on that axis there is
  nothing to carry information into the one-node problem.

### Added

- **Water properties from IAPWS-IF97, behind a pluggable backend** (FR-TH-3,
  FR-TH-8), in `openndm.water`. Three backends, all satisfying the
  `WaterProperties` protocol:

  `IF97Water` implements region 1 (compressed liquid) and region 4 (the
  saturation line) from the coefficient tables of IAPWS R7-97(2012). Region 2
  (vapour) is not implemented, so the steam side of a BWR is not covered yet.

  `ConstantWater` has fixed density and specific heat. No physics, which is
  the point: a channel model run against it has a closed-form answer, so the
  channel model can be verified before the properties are trusted.

  `external_backend()` adapts the `iapws` package or CoolProp when one is
  installed, so property consistency with an external thermal-hydraulics code
  can be enforced. Neither is a dependency and neither is imported until it is
  asked for.

  **The coefficients are transcribed from the release, and the release's own
  program-verification values are asserted in the test suite** -- Tables 5, 35
  and 36, to the nine significant figures they are printed to. That is what
  makes a mistranscribed digit visible rather than plausible. As a second,
  independent check the built-in formulation agrees with the `iapws` package
  to 4e-16 over the PWR range.

  `temperature(pressure, enthalpy)` inverts the basic equation by Newton
  iteration rather than using the release's backward equation. The release
  permits those two to disagree by up to 25 mK; an inverse that is exact
  against the equation it inverts has no such gap and no second coefficient
  table to keep in step. It lands 6.5 to 16.8 mK from the backward equation's
  published values, inside that allowance.

  A state outside region 1, or a saturation state above the critical point, is
  an `InputError` rather than a quietly wrong number.

### Added

- **VTK export for 3D visualisation** (FR-OUT-6). `openndm.write_vtk` writes
  the serial XML unstructured grid ParaView reads, one hexahedral cell per
  active node on the real Cartesian mesh — non-uniform widths and whatever
  `subdivide` produced, not the lattice. Cell data is `power`, `flux_g1` to
  `flux_gG` and `composition`, with `k_eff` as field data.

  **An out-of-core position gets no cell**, rather than a cell carrying zero.
  In a plot those two are indistinguishable, which is exactly how a wrong core
  map goes unnoticed. A reflector node is not out of core and is written,
  powerless or not.

  No new dependency. The format is plain XML and is written directly, so the
  package still imports without VTK, the way FR-OMC-14 requires of OpenMC.

- `Geometry.dx` and `Geometry.dy`, alongside the existing `Geometry.dz`. All
  three are recorded by `from_lattice` and recovered from the node graph
  otherwise, so a caller needing the mesh gets the post-subdivision widths
  rather than reconstructing them from its own input.

- **Thermal-hydraulic coupling interface, Picard driver and field mapping**
  (FR-TH-6, FR-TH-7), in `openndm.thermal`. No physics: the shape of the
  coupling only, so that a v1.1 external solver attaches without touching the
  neutronics.

  `ThermalSolver` is a runtime-checkable protocol over `set_heat_source`,
  `solve`, `get_temperatures` and `get_densities`. Temperatures and densities
  are keyed by name rather than fixed, because the names are the axis names
  of a branch library and so feed `XSLibrary.interpolate` unchanged.

  `PicardCoupling` owns the loop, the under-relaxation and the convergence
  test, and reaches the thermal model only through the protocol. The
  neutronics step is a callable the caller supplies, the way `search_boron`
  takes the boron model. It raises `ConvergenceError` rather than returning an
  unconverged state.

  `AxialMapping` maps volume-conservatively in both directions. `distribute`
  keeps the total of an extensive field, `average` keeps the volume-weighted
  mean of an intensive one; they are separate methods rather than a flag
  because using one where the other belongs conserves nothing and looks
  plausible. Leading axes are free, so a whole core of channels maps in one
  call.

  The interface comes before the channel model deliberately: built the other
  way round, the channel model becomes the shape of the coupling.

- **Assembly rotation for discontinuity factors** (FR-OPT-7).
  `Geometry.from_lattice(rotation=...)` and `Geometry.set_rotation` turn a
  core position 0 to 3 quarter turns counter-clockwise, following KOMODO's
  `%ADF` `ROT` convention so a deck translates without re-deriving anything.

  Rotation belongs to the position rather than to the composition, because one
  assembly type is loaded at many positions in different orientations --
  KOMODO's own example rotates a checkerboard of positions through all four
  orientations of a single diagonally symmetric assembly. Every ADF lookup
  follows it, in the coupling coefficients and in the two-node problem alike,
  so all three kernels see it.

  `rotate_adf` and `rotated_face` expose the permutation for callers who would
  rather build a pre-rotated composition. `rotated_face` is the binding of the
  function the solver itself uses, not a second copy that could drift from it.

  An unrotated core is bit-identical to before.

### Fixed

- **A transient now sees a change in the diffusion coefficient.** A step
  refreshed the cached cross sections but not the coupling coefficients
  derived from them, and `Dtilde` is derived from `D`. Nothing else in the
  operator reads `D`, so changing it mid-transient had *no effect at all*:
  halving it across a whole core reproduced the unchanged power history bit
  for bit. `Dhat` is preserved across the rebuild, so the nodal correction
  stays frozen at its static value as documented.
- **`Model.refresh()` during a transient is refused** rather than emptying the
  flux the transient is advancing. The next step then read past the end of the
  emptied vector and returned plausible-looking power. The user guide
  documented that exact sequence; it does not any more. A step re-reads the
  cross sections, the compositions and the coupling by itself, so nothing
  needs refreshing between steps. A static `solve()` ends the transient and
  makes `refresh()` available again.

### Added

- **The BIBLIS-2D benchmark deck** (`benchmarks/biblis2d/`). A 9x9 quarter
  core over eight compositions, published `k_eff = 1.02511`. SANM lands 2.1
  pcm out at one node per assembly; at four nodes per assembly all three
  kernels agree with the published value to 0.1 pcm and FDM converges at
  second order.

  This deck was attempted once before and deliberately not shipped, because
  the map written from memory used five of eight compositions and could not
  be verified. It is now **generated by parsing the KOMODO sample deck**
  rather than transcribed -- `smpl/static/BIBLIS`, commit `b70d4ee`, MIT,
  the underlying data being the published BIBLIS PWR benchmark.

  The earlier attempt was wrong twice: the map, and the reference itself,
  which was taken as 1.02513 against the 1.02511 the source states. Tuning
  the one to reproduce the other would have fitted a wrong core to a wrong
  number and looked exactly like a pass. Nothing was tuned here.
- **LMW transient benchmark** (`benchmarks/lmw/`), the first deck to run
  control rod banks, the cusping correction, delayed precursors and
  theta-weighted integration together. Two banks move against each other over
  60 seconds at 3 steps per second, against a 5 cm axial mesh, so a rod tip
  sits inside a node four steps out of five.

  `data.py` is generated by parsing the KOMODO sample deck, not hand-written;
  the provenance is recorded in the module header. **The specification states
  the scenario and not the answer** — the published LMW reference is a power
  curve that is not in the file — so the power history is reported rather than
  scored, and the deck's tests assert the conventions it depends on and the
  shape it produces.

  The internal verification found that the mesh is converged and the time step
  is not: eight times the nodes moves the peak power by 0.06%, while the
  deck's own 0.25 s step sits about 3.4% below the extrapolated peak and
  converges first order. Crank-Nicolson is second order here, measured at
  2.05, but only for steps resolving the prompt time constant of about a
  millisecond; an operational transient runs two hundred times coarser, which
  is the stiff regime where the theta method loses an order. This is the first
  measurement of what the unimplemented exponential flux transformation costs.
- **`ControlRods.reweight`**, which re-weights a partially rodded node's
  mixture against a flux already in hand. `converge_cusping` reaches the same
  mixture by iterating static solves, which a transient cannot do: the static
  solve would discard the time-dependent flux and the precursors with it.

- **Square-root temperature feedback** (`DopplerFeedback`), completing
  FR-XS-7. `Sigma(T) = Sigma_0 [1 + gamma (sqrt(T) - sqrt(T_0))]`, applied to
  a chosen field, group set and composition set. Doppler broadening widens a
  capture resonance as the square root of temperature, so a per-Kelvin
  coefficient is a linearisation of this that parts company with it over the
  hundreds of Kelvin a transient covers. The LRA BWR specification defines
  its feedback in exactly this form.

  Base cross sections are snapshotted, so temperatures are absolute rather
  than incremental and the reference temperature restores the library
  bit-for-bit. A temperature that would drive a cross section negative raises
  rather than writing a physically impossible library. Verified against the
  analytic bare cuboid at temperature.

  A branch library generated from OpenMC carries the real temperature
  dependence and is strictly better where it exists; this is for the case
  where there is none.
- **Time-dependent solves** (`Model.start_transient`, `Transient.step`),
  completing FR-KIN-1 and most of FR-KIN-2. Theta-weighted integration with
  `0 < theta <= 1`, defaulting to fully implicit, on KOMODO's `%THET`
  convention.

  The analytic precursor solution is linear in the new fission source, so its
  implicit part folds into an effective fission spectrum and a step is a
  single fixed-source solve rather than an iteration between flux and
  precursors.

  The static eigenvalue is generally not one, so the fission source is
  divided by it for the whole transient. Without that criticality
  normalisation a core at k = 1.03 ramps from the first step and the ramp
  looks like physics.

  Verified against exact point kinetics in a leakage-free box, which needs no
  other code and no transcribed deck: the null transient is flat to 1 part in
  1e10, the prompt jump matches `beta/(beta - rho)` to 0.5%, the asymptotic
  period matches the inhour root to 0.2%, and the observed order in time is
  1.00 at theta=1 and 2.00 at theta=0.5.

  The order test found a defect worth recording. The explicit half of the
  scheme was evaluated against the *previous* step's cross sections, which
  puts an O(1) error into the one step where a perturbation lands -- O(dt)
  overall. It dragged Crank-Nicolson down to first order and left theta=1
  untouched, because theta=1 never reads that term. It also has to be
  measured inside the prompt layer: later the amplitude is set by the
  precursor equation, which is integrated exactly, and that masks the flux
  scheme's order entirely.

  Not implemented: the exponential transformation, adaptive time stepping,
  decay heat, and feedback (FR-MODE-7, which needs FR-TH). The nonlinear
  nodal coupling coefficients are held at their static values inside a step.
- **Delayed neutron precursor integration** (C++ `PrecursorState`), the first
  part of FR-KIN-1. The precursor equation is linear in the concentration
  once the fission source is known, so it is integrated in closed form across
  a step with the fission source taken linear, rather than with whatever
  scheme the flux uses. Two properties follow and are asserted: a genuinely
  linear fission source is reproduced exactly for any step size, and
  equilibrium is a fixed point for any step size -- a scheme that misses the
  second starts every transient with a jump that looks like physics.

  The decay integrals are evaluated by series below `lambda*dt = 1e-4`. Both
  closed forms are catastrophic cancellations there, and the second loses
  every significant digit long before the argument underflows, which would
  quietly corrupt the delayed source for a long-lived precursor group on a
  short step.

  Nothing is exposed to Python yet: there is no flux time integration for it
  to drive, and a public API for a component that cannot be used alone is one
  that has to change when it can. The equations are in `docs/theory.md` §9.
- **Rod worth curves** (`ControlRods.worth_curve`, `RodWorth`), completing
  FR-MODE-5. Integral and differential worth over a sequence of static
  solves, for one bank or a prepared multi-bank sequence so that overlap can
  be modelled. Worth is a reactivity difference, `1/k(p) - 1/k_ref`, signed
  so an inserted bank has positive worth; it agrees with worth computed from
  two direct solves to 0.01 pcm. Points warm start from each other, which is
  the case warm starting exists for, and the sweep restores the bank
  position it started from.

  This waited for cusping deliberately. Sampling worth between plane
  boundaries without it returned a staircase, so a differential curve would
  have been a sequence of spikes and flats -- an artefact of the axial mesh
  rather than a property of the reactor.
- **The control rod cusping correction** (`ControlRodBank(cusp=...)`,
  `ControlRods.converge_cusping`). A rod tip between plane boundaries leaves
  one node partly rodded; rounding it to whichever state covers its centre
  made `k_eff` a staircase in rod position, with a largest single step of
  1561 pcm on a ten-plane test core. The partial node now takes a homogenised
  mixture, written into a spare library composition each time the bank moves.

  `insert` weights that mixture by volume, which is the flat-flux limit and
  biased: the flux is depressed on the rodded side, so volume weighting
  over-counts the rodded absorption and puts `k_eff` low.
  `converge_cusping` iterates solve and re-weight to get flux-volume weights
  instead. Against a 0.5 cm reference mesh on which the tip always falls on a
  boundary, the largest error goes 784 -> 259 -> 55 pcm and the mean bias
  +165 -> -103 -> -13 pcm across no cusping, volume weighting and flux
  weighting. The remaining 55 pcm is the size of the coarse mesh's own
  discretisation error: at tip positions that *do* land on a boundary, where
  cusping does nothing, this core is already 11-42 pcm from the reference.

  KOMODO documents no cusping correction, so this has no counterpart in the
  reference implementation.

### Fixed

- **Writing a composition after `finalize()` was silently ignored by the
  solver.** `removal` is derived from absorption and the scattering matrix at
  finalize time and the kernels read it rather than recomputing it, so a
  mutated library solved with the *old* absorption while `composition()`
  reported the new one. The C++ contract was already right -- taking mutable
  access marks the library unfinalized -- and `Model.__init__` checked it, but
  `Model.refresh()` did not, and `refresh()` is exactly what the documentation
  tells you to call after changing cross sections. On an 8x8x8 test case the
  discarded change was worth 39000 pcm. `refresh()`, `solve()` and
  `solve_fixed_source()` now refuse a library that has been modified since it
  was finalized, and say to call `finalize()`.

### Added

- **Control rod banks** (`ControlRodBank`, `ControlRods`), addressing rods by
  bank and position rather than by editing compositions plane by plane
  (FR-MODE-5). A bank carries a radial column mask, a substitution from each
  unrodded composition to its rodded counterpart, and a position in steps on
  the convention KOMODO's `%CROD` card uses -- `zero_position` and
  `step_size`, with step 0 fully inserted -- so an existing deck translates
  without arithmetic. The unrodded core is snapshotted at construction, which
  makes positions absolute: moving a bank twice matches setting its final
  position once, and withdrawing restores exactly what was there before.
  Verified against `benchmarks/iaea3d`, which places the same rods by hand:
  with the tip on a plane boundary the bank builds that core node for node.

  A composition a bank reaches but cannot substitute raises rather than
  passing the node through unchanged, because an unsubstituted node is
  indistinguishable from a correctly withdrawn one.

  There is no cusping correction yet. A node is rodded when its centre lies
  above the tip, which is exact on a plane boundary and rounds to the nearest
  plane in between, so `k_eff` is a staircase in rod position -- largest
  single step about 1500 pcm on a ten-plane test core. Put the tip on a plane
  boundary where the answer matters, as `benchmarks/iaea3d` does.
- `Geometry.dz`, the axial node widths after subdivision, which a bank needs
  to place a tip at a continuous position.

## [0.2.0] - 2026-09-19

### Added

- **A roadmap** (`docs/roadmap.md`), recording what is planned and why in that
  order: control rod banks, then kinetics, then thermal hydraulics, with the
  independent items listed separately. `status.md` records what exists;
  nothing recorded what comes next.
- **The documentation builds as a Sphinx site** with an autodoc API reference
  (#3). CI builds it with warnings as errors against the installed extension,
  so an API page that renders empty fails the build rather than passing
  quietly. This completes NFR-QA-6.
- **A release pipeline** (#7): tag-triggered, using trusted publishing, and
  refusing to build unless the tag, `pyproject.toml` and `CMakeLists.txt`
  agree on the version. A conda-forge recipe ships alongside it. Nothing is
  published yet, because no tag has been cut.
- **A user guide** (`docs/user-guide.md`), covering the whole API from
  installation to troubleshooting, with every code snippet executed against
  the build.
- **Four worked notebooks** in `examples/`, each executed end to end with its
  outputs committed. `02_openmc_to_openndm.ipynb` is the workflow the package
  exists for: an OpenMC lattice run becomes a nodal core calculation with no
  format conversion in between, reproducing OpenMC's k_inf to 12 pcm.
- **C-1 OpenMC coupling validation** (`tests/validation/c1_homogeneous.py`),
  the first of the specification's §6.3 cases. A uniform infinite medium runs
  in OpenMC with continuous-energy physics and the multi-group cross sections
  from that same run are solved by OpenNDM, isolating the translation path
  from every other source of error. It agrees to 12 pcm, 1.2 sigma.
- Opt-in OpenMC integration tests (`tests/python/test_openmc_integration.py`)
  covering C-1 and C-2, skipped unless OpenMC, its executable and a nuclear
  data library are all available.
- `scattering_multiplicity` option on `from_mgxs_library`.
- **C-2 assembly discontinuity factor validation**
  (`tests/validation/c2_assembly_adf.py`). A single reflected assembly is an
  infinite lattice, so a homogeneous one must return factors of exactly 1.0
  and a pin lattice must return a thermal factor above 1.0, its surface being
  water. Measured 1.0 to 1.2 sigma and 1.045 thermal against 0.993 fast.
- **Discontinuity factor verification against the equivalence theorem**
  (`tests/python/test_discontinuity_factors.py`). With flux-volume
  homogenised cross sections and the factors implied by a reference solution,
  the coarse solve reproduces the reference eigenvalue and node-average fluxes
  to 0.00000 pcm, for any homogenised diffusion coefficient. Dropping the
  factors costs 3000 pcm on the same problem, which is the control. Until now
  this path was tested only for defaulting to 1.0 and surviving a round trip,
  neither of which says anything about whether the coupling coefficient built
  from a factor is right.
- **Analytic verification suite** (`tests/python/test_analytic.py`), the
  standard set a nodal diffusion code is verified against: a reflected slab
  closed by a transcendental criticality condition, an albedo boundary against
  its own analytic condition plus all three of its limits, and a method of
  manufactured solutions for the full multi-group operator (V-2).
- **First-order perturbation theory** against a direct re-solve (V-2's
  companion, V-4). Checking that the adjoint eigenvalue equals the forward one
  only confirms the operator was transposed; weighting a localised
  perturbation with the adjoint flux tests its *shape*, and the error must
  fall linearly with the perturbation rather than hitting a floor.
- **Symmetry invariance**: a diagonally symmetric core map must give a
  diagonally symmetric power, and rotating or mirroring a lopsided core must
  be a pure relabelling.
- `Model.surface_currents()` and `Model.neutron_balance()`. The node-wise
  balance is the standard internal consistency check for a nodal code, and
  closes to 3e-11 on all three kernels.

### Fixed

- **Subdividing an axis that had explicit node widths enlarged the core.**
  `Geometry.from_lattice` gives `dx`/`dy`/`dz` per lattice cell and
  `subdivide` splits each cell, but the explicit-width path repeated the
  parent width once per child instead of sharing it, scaling that axis by the
  subdivision factor. A 60 cm axial stack became a 120 cm one and `k_eff`
  moved 2751 pcm, with no error raised and nothing else out of place: the
  node count was right, the composition map was right, and the solution was
  a perfectly good answer to a core twice the intended height. The
  pitch-only path was always correct, which is why every shipped deck
  escaped -- `iaea3d` supplies an explicit `dz` but only ever subdivides
  radially, and `iaea2d` is uniform.

- **The V-3 coarse-mesh test measured against a reference that was not
  converged.** It compared SANM and NEM at one node per assembly to an FDM
  solve at eight nodes per assembly and called that the fine-mesh converged
  eigenvalue. FDM on the IAEA-2D map is still 19.6 pcm from its own limit at
  that mesh, approaching from below at second order, so the test charged
  FDM's discretisation error to whichever kernel was under test: SANM
  measures 22.2 pcm against that reference and 3.7 pcm against the limit, and
  the 25 pcm tolerance was 89% consumed by an artifact unrelated to SANM. The
  reference is now a Richardson extrapolation over two refinements, which
  borrows nothing from either nodal kernel, and SANM's tolerance drops to 10
  pcm. The extrapolated limit lands 1.1 pcm from the eigenvalue SANM and NEM
  converge to, so three kernels sharing no spatial machinery now agree on one
  answer with one of them arriving at a verified order; that is asserted in
  its own test. The same wrong number had been copied into the README and
  `docs/status.md`, where it made a boundary-face nodal correction look worth
  scheduling: the real headroom on a core problem is 2.6 pcm, not 18.

- **The critical boron search reported the wrong cause on failure.** An
  unreachable target and a callback that does nothing both surfaced as "k_eff
  is insensitive to boron", which sends the reader looking in the wrong place.
  The two are now distinguished, and the unreachable case names the range of
  k_eff that was actually attainable. Found while writing the notebooks.
- **`compute_adf` returned its groups in increasing-energy order**, while
  `from_mgxs_library` and the solver both put group 1 at the highest energy,
  so every discontinuity factor was applied to the wrong group. An
  `openmc.EnergyFilter` orders its bins by increasing energy and
  `MGXS.get_xs` by decreasing: two OpenMC APIs, two conventions, and only a
  physical argument distinguishes them. Found by C-2, and silent by nature —
  the values stayed plausible, symmetric across opposite faces and sensibly
  converged, with only their sense inverted.
- **The external source was missing from the two-node problem**, so a
  fixed-source solve with a nodal kernel reconstructed the within-node shape
  from the scattering and fission sources alone. Found by the manufactured
  solution, where it made SANM and NEM nine times *worse* than plain finite
  difference: a nodal kernel losing to FDM on a smooth problem is the
  signature of a term missing from its local problem. The external source is
  now expanded on the same quadratic basis as the transverse leakage, which
  puts both nodal kernels ahead of FDM and raises their observed order of
  accuracy above two. The eigenvalue path is untouched, since there is no
  external source in it.
- **(n,2n) and (n,3n) production was lost in translation**, worth 230 pcm on a
  UO2 and water mixture. OpenMC's `absorption` score excludes those reactions;
  the extra neutrons appear only as an excess in the `nu-scatter matrix` row
  sums. A diffusion operator built from a single scattering matrix cannot see
  them, because in-scatter and out-scatter are the same double sum and cancel
  identically. `from_mgxs_library` now subtracts the multiplicity excess from
  absorption, which is algebraically exact group by group, and warns when the
  library carries only one of the two matrices. Found by C-1; it fails
  silently, with the scattering orientation, the computed spectrum and the
  solver's internal consistency all looking correct.
- **`MGXS.get_xs` takes integer domain ids, not domain objects.**
  `Library.get_mgxs` takes the object, so passing it straight through is the
  natural mistake; real OpenMC raises a `TypeError` from inside its argument
  checking. The stand-in test doubles now enforce the same contract.

- **IAEA-2D core map.** The transcribed quarter-core map was asymmetric about
  the diagonal at one position pair, and was missing one cell of the
  peripheral fuel-1 band at `(5,5)`, which broke that band into two
  disconnected arcs. Restoring it moved `k_eff` by +75 pcm and brought the
  deck from 81 pcm below the published reference to 6 pcm below it. The map
  now carries two structural invariants — diagonal symmetry and an
  edge-connected fuel-1 band — asserted by `check_radial_map()` and enforced
  by the test suite, because neither violation had any symptom other than the
  eigenvalue.
- **IAEA-3D rod orientation.** The 80 cm in the benchmark specification is the
  height of the rod tips above the bottom of the active core, not an insertion
  depth measured down from the top. The deck had it inverted, putting rods in
  the upper 80 cm instead of the upper 260 cm, which left `k_eff` 1700 pcm
  high with no other visible symptom: the axial profile was still a plausible
  cosine and the power distribution still physical. A test now asserts the
  orientation directly against the node compositions.
- **IAEA-3D axial mesh.** The rod tip is now placed exactly on a plane
  boundary for any requested node height. Smearing it across a node was worth
  tens of pcm and showed up as an axial mesh that would not converge
  monotonically.

### Changed

- CI linters are pinned, the wheel job builds against `manylinux_2_28` because
  h5py ships nothing older, and the OpenMC coupling job runs on manual
  dispatch with an explicit nuclear data URL rather than a hard-coded one. See
  `tests/validation/README.md` for why that job cannot run on every push.
- Both IAEA decks now assert against their published eigenvalues rather than
  against recorded baselines. All three benchmarks meet the specification's
  100 pcm acceptance criterion for static problems.
- The V-3 verification adds a direct SANM-against-NEM comparison. The two
  kernels share only the transverse leakage fit and agree to 0.08 pcm on the
  IAEA map, which makes it the sharpest single check in the suite.

## [0.1.0] - 2026-09-07

First release. Covers milestones M0 and M1 of the specification, the M3 solver
kernels, and the M2 OpenMC ingestion path. `docs/status.md` maps every
requirement ID to its state.

### Added

**Geometry (FR-GEO-1..7)**

- 3D Cartesian node/surface connectivity graph with non-uniform mesh spacing,
  built from an `(nz, ny, nx)` composition map.
- Out-of-core lattice positions, radial subdivision with automatic
  discontinuity factor inheritance, and per-face zero-flux, vacuum, reflective
  and per-group albedo boundaries.
- Faces looking at an out-of-core position are distinguished from faces on the
  mesh edge, so a quarter-core map cannot inherit a reflective symmetry
  condition on its real outer boundary.

**Cross sections (FR-XS-1..9)**

- Arbitrary group count with full `G×G` scattering including upscattering,
  delayed neutron data for up to 8 precursor groups, per-face per-group
  discontinuity factors and per-value standard deviations.
- Branch-parameterised libraries over arbitrary state variables with
  multilinear interpolation and a configurable extrapolation policy.
- Load-time validation that fails on unphysical data but only warns on
  negative scattering transfers, which Monte Carlo noise produces routinely,
  and on a fissile composition with no kappa-fission, whose only symptom would
  otherwise be a silently zero power distribution.
- Versioned `xslib.h5` round-tripping.

**Solver (FR-SOL-1..8, FR-MODE-1..4, FR-MODE-8)**

- Three run-time-selectable kernels: finite difference, polynomial nodal (NEM,
  quartic expansion) and semi-analytic nodal (SANM, the default), coupled
  through a nonlinear two-node CMFD iteration with a quadratic transverse
  leakage fit.
- Power iteration with a Wielandt shift over ILU0-preconditioned BiCGSTAB
  inner solves, with the shift capped so the shifted operator cannot turn
  singular.
- Forward, adjoint and fixed-source modes; critical boron search; parametric
  sweeps; loading pattern mutation.

**Embedding (FR-OPT-1..7)**

- Fully in-memory workflow, zero-copy numpy result views, GIL released during
  the solve, warm start from a previous solution, and typed exceptions on
  every failure path.
- Bit-identical results regardless of thread count, through fixed-size chunked
  reductions.

**OpenMC interface (FR-OMC-1..11, FR-OMC-14)**

- `openndm.gc.from_mgxs_library`, `from_mgxs_file` and `from_statepoint`
  ingestion, with uncertainty propagation and a documented preference order
  between the `diffusion-coefficient` and `transport` sources of D.
- ADF tally instrumentation and surface-to-volume ratio extraction, using a
  thin track-length slab rather than a surface tally.
- B1 and P1 critical spectrum with a buckling search that stays inside the
  physical region, recording which convention was used.
- Adjoint-weighted kinetics parameters with a k-ratio fallback, pin form
  functions, and a branch driver with checkpointing, resume and job-array
  emission.
- OpenMC is an optional dependency; `import openndm` never pulls it in.

**Output (FR-OUT-1..3, FR-OUT-5, FR-OUT-7)**

- Versioned `statepoint.h5` on OpenMC's conventions, an `openndm.StatePoint`
  reader, node/radial/axial power distributions, `F_q` and `F_ΔH`, iteration
  history and matplotlib plotting helpers.

### Verified

- **V-1**: bare homogeneous cuboid against `k = νΣf / (Σa + D B²)`. All three
  kernels converge second order; 0.05 pcm at 64 nodes per side.
- **V-2**: observed spatial convergence order of every kernel.
- **V-3**: coarse-mesh SANM and NEM against refined FDM. On the IAEA-2D core
  map, SANM at one node per assembly lands 2.6 pcm from the mesh-converged
  eigenvalue, SANM and NEM agree with each other to 0.08 pcm, and all three
  kernels agree to within 25 pcm under refinement.
- **V-4**: adjoint and forward eigenvalues agree to under 1 pcm while the flux
  shapes differ.
- Infinite-medium `k_∞` reproduced exactly, and leakage-free fixed-source
  multiplication reproduced exactly.

### Known limitations

- The nonlinear nodal correction is applied on interior surfaces only.
  Boundary faces keep their finite difference coupling, which is what limits
  the nodal kernels to second order overall on the analytic case.
- Not implemented, and documented as such in `docs/status.md`: transients and
  kinetics (FR-KIN), thermal hydraulics (FR-TH), pin power reconstruction
  (FR-OUT-4), VTK export (FR-OUT-6), XML input and the standalone executable
  (FR-IN-2), and the KOMODO input reader (FR-IN-4).

### Deviations from the specification

Recorded with rationale in `docs/architecture.md`. The substantive ones:
pybind11 instead of a ctypes-called C API; a purpose-built 7-point sparse
structure instead of Eigen; numpy views through pybind11 instead of xtensor.

[Unreleased]: https://github.com/rizkiokt/openndm/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/rizkiokt/openndm/compare/v0.4.0...v0.6.0
[0.4.0]: https://github.com/rizkiokt/openndm/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/rizkiokt/openndm/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/rizkiokt/openndm/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/rizkiokt/openndm/releases/tag/v0.1.0
