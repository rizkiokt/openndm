# Sensitivity studies

What the results depend on, beyond the reference comparisons in
[`README.md`](README.md). The records are in `results/`. SANM unless stated.
"Held" and "updated" refer to the nodal coupling correction inside a time step,
`Settings.transient_nodal_update`. Records carry `solver_revision`, the last
commit that changed the solver; those without it were run at `9582815` or
earlier. C1 at 2.5 ms gives the same history at `9582815` and `f9ac4d0` to
3e-14.

## NEACRP at full power

`python neacrp/study.py A2 --worth --final --transient --coupling both`

These runs weight a partly rodded node by the rod's volume fraction, so they
differ slightly from `neacrp/run.py`. Layers count the fuelled part. The 34
and 66 layer meshes put a plane at every rod tip and split evenly between.

| case | layers | boron, ppm | mean Doppler, C | peak centreline, C | F_Q | frozen worth, pcm | at-power worth, pcm |
|---|---|---|---|---|---|---|---|
| A2 | 16 | 1157.22 | 550.69 | 1735.9 | 2.320 | 53.70 | 90.75 |
| A2 | 34 | 1158.86 | 549.02 | 1699.4 | 2.270 | 53.77 | 89.77 |
| A2 | 66 | 1158.54 | 548.99 | 1700.9 | 2.273 | 53.94 | 89.84 |
| B2 | 16 | 1185.98 | 548.06 | 1633.9 | 2.187 | 31.46 | 93.58 |
| B2 | 34 | 1186.08 | 546.63 | 1581.4 | 2.128 | 36.38 | 100.40 |
| B2 | 66 | 1185.80 | 546.60 | 1581.7 | 2.127 | 36.57 | 100.69 |
| C2 | 16 | 1157.22 | 550.69 | 1735.9 | 2.320 | 51.40 | 81.33 |
| C2 | 34 | 1158.86 | 549.02 | 1699.4 | 2.269 | 50.97 | 80.00 |
| C2 | 66 | 1158.54 | 548.99 | 1700.9 | 2.273 | 51.17 | 80.10 |

Peaking of whole assemblies in the initial states, against PANTHER 1993. The
last column averages over the deck's 16 layers before taking the maximum.

| case | layers | F_xy | 1993 | F_Q | F_Q, deck layers | 1993 |
|---|---|---|---|---|---|---|
| A2, C2 | 16 | 1.1967 | 1.198 | 2.297 | 2.297 | 2.221 |
| B2 | 16 | 1.1734 | 1.170 | 2.166 | 2.166 | 2.109 |
| C2 | 34 | 1.1976 | 1.198 | 2.244 | 2.211 | 2.221 |
| C2 | 66 | 1.1978 | 1.198 | 2.248 | 2.207 | 2.221 |

A2 is the same to every digit shown with 10, 20, 40 and 80 pellet rings.
Final power at fixed boron on 16 layers: A2 1.03722, B2 1.03932, C2 1.03335.

Ejection over 0.1 s, 5 ms steps to 0.2 s and then 50 ms, fully implicit:

| case | layers | peak, held | peak, updated | time, s | 5 s power, updated | 5 s Doppler, updated, C |
|---|---|---|---|---|---|---|
| A2 | 16 | 1.08660 | 1.08237 | 0.095 | 1.03598 | 559.81 |
| A2 | 34 | 1.08566 | 1.08207 | 0.100 | 1.03609 | 558.13 |
| A2 | 66 | 1.08594 | 1.08229 | 0.100 | 1.03613 | 558.11 |
| B2 | 16 | 1.06081 | 1.05821 | 0.250 | 1.03703 | 556.17 |
| B2 | 34 | 1.06659 | 1.06544 | 0.250 | 1.04037 | 555.55 |
| B2 | 66 | 1.06693 | 1.06572 | 0.250 | 1.04050 | 555.56 |
| C2 | 16 | 1.07815 | 1.07554 | 0.100 | 1.03216 | 558.78 |
| C2 | 34 | 1.07668 | 1.07467 | 0.100 | 1.03209 | 557.06 |
| C2 | 66 | 1.07696 | 1.07491 | 0.100 | 1.03214 | 557.04 |

PANTHER gives a peak of 1.080 at 0.100 s (1993) and 1.083 at 0.095 s (1997)
for A2, 1.063 at 0.120 s and 1.064 at 0.100 s for B2, and 1.071 at 0.100 s and
1.073 at 0.095 s for C2. Halving the steps
moves the 16 layer peaks of A2 and B2 by at most 9e-5. The B2 peak at 0.250 s
is the first 50 ms step and not physical: with 5 ms steps to 0.30 s on 66
layers (`--burst 0.30`) the peak is 1.06570 at 0.105 s. Records give both
maxima, `peak_power` over the whole history and `early_peak_power` before the
steps lengthen.

B2 with and without mesh planes at the rod tips, `--mesh graded` against
`--mesh even`. Peaks are to 0.2 s, updated, and all at 0.105 s:

| layers | tip planes | frozen worth, pcm | at-power worth, pcm | F_Q | peak | 5 s power |
|---|---|---|---|---|---|---|
| 16 | no | 31.46 | 93.58 | 2.187 | 1.05814 | 1.03703 |
| 32 | no | 36.37 | 99.96 | 2.137 | 1.06534 | 1.04016 |
| 34 | yes | 36.38 | 100.40 | 2.128 | 1.06541 | 1.04037 |
| 64 | no | 37.17 | 101.82 | 2.128 | 1.06668 | 1.04096 |
| 66 | yes | 36.56 | 100.69 | 2.127 | 1.06569 | 1.04050 |

Refinement alone recovers most of the change from 16 layers, so tip planes are
not required for it. They make the result settle: from 34 to 66 layers the
at-power worth moves by 0.3 pcm, and without them by 1.9 pcm from 32 to 64,
where the share of the tip node that is rodded changes from 0.79 to 0.58.

One change at a time, 16 layers, updated:

| case | change | boron, ppm | frozen worth, pcm | peak |
|---|---|---|---|---|
| A2 | none | 1157.22 | 53.70 | 1.08237 |
| A2 | film coefficient 2e4 W/(m^2 K), from 3e4 | 1152.89 | 54.37 | 1.08338 |
| A2 | film coefficient 5e4 W/(m^2 K) | 1160.73 | 53.17 | 1.08154 |
| A2 | a channel per node, 2x2 per assembly | 1154.44 | 54.34 | 1.08333 |
| A2 | rod mixed in the transport cross section, not in D | 1157.22 | 53.70 | 1.08237 |
| A2 | driver above the absorber | 1157.22 | 53.70 | 1.08237 |
| B2 | none | 1185.98 | 31.46 | 1.05821 |
| B2 | coolant held at its initial state | 1185.98 | | 1.06013 |

The driver never enters the model in A2: the absorber is 362 cm long and its
top is above the core for any bank withdrawn past about step 17. In A1, with
banks at step 0, it adds 0.04 ppm and 0.08 pcm of worth.

With the coolant held, the B2 power settles at 1.0480 after 5 s instead of
1.0370, and its peak is at 0.55 s.

### What sets the frozen worth

`python neacrp/worth_study.py fields kernels importance --case A2`

Frozen worth, pcm, with each kernel on the thermal fields SANM converges to at
its own critical boron on that mesh:

| case | radial | layers | tip planes | FDM | NEM | SANM |
|---|---|---|---|---|---|---|
| A2 | 2x2 | 16 | no | 33.40 | 60.37 | 53.71 |
| A2 | 4x4 | 16 | no | 45.50 | 61.16 | 53.69 |
| A2 | 2x2 | 32 | no | 32.55 | 53.62 | 53.95 |
| A2 | 4x4 | 32 | no | 44.42 | 54.35 | 53.94 |
| A2 | 2x2 | 64 | no | 33.00 | 53.41 | 54.36 |
| A2 | 2x2 | 34 | yes | 32.36 | 53.43 | 53.77 |
| A2 | 2x2 | 66 | yes | 32.69 | 53.00 | 53.94 |
| B2 | 2x2 | 16 | no | 40.12 | 40.07 | 31.46 |
| B2 | 4x4 | 16 | no | 36.05 | 39.68 | 31.48 |
| B2 | 2x2 | 32 | no | 43.96 | 37.49 | 36.37 |
| B2 | 2x2 | 64 | no | 45.30 | 37.68 | 37.17 |
| B2 | 2x2 | 34 | yes | 43.87 | 37.63 | 36.38 |
| B2 | 2x2 | 66 | yes | 44.46 | 37.07 | 36.57 |

Frozen worth, pcm, base mesh, SANM, with thermal fields replaced by their fuel
average at the same boron:

| case | converged | uniform Doppler | uniform moderator | both uniform |
|---|---|---|---|---|
| A2 | 53.71 | 37.68 | 138.02 | 90.62 |
| B2 | 31.46 | 15.42 | 113.09 | 56.02 |

Ejection with the thermal fields held, base mesh, 2.5 ms steps. Neutron
production over its initial value at 0.1 s, plain and weighted with the
initial fast adjoint flux:

| case | coupling | total | weighted |
|---|---|---|---|
| A2 | held | 1.0902 | 1.0793 |
| A2 | updated | 1.0858 | 1.0752 |
| B2 | held | 1.0624 | 1.0443 |
| B2 | updated | 1.0598 | 1.0420 |

## NEACRP ejections from zero power

`python neacrp/study.py A1 --transient --coupling updated --burst 1.0`

16 layers. `--burst 0.5` for C1.

| case | first steps, ms | peak | time, s | 5 s power | 5 s Doppler, C |
|---|---|---|---|---|---|
| A1 | 5 | 1.362 | 0.515 | 0.1990 | 326.08 |
| A1 | 2.5 | 1.336 | 0.528 | 0.1986 | 325.95 |
| A1 | 1.25 | 1.324 | 0.534 | 0.1984 | 325.88 |
| A1 | PANTHER 1993 | 1.18 | 0.560 | 0.196 | 324.30 |
| A1 | PANTHER 1997 | 1.27 | 0.538 | 0.197 | 324.90 |
| B1 | 5 | 2.449 | 0.505 | 0.3246 | 352.21 |
| B1 | 2.5 | 2.401 | 0.518 | 0.3241 | 352.01 |
| B1 | 1.25 | 2.378 | 0.524 | 0.3238 | 351.90 |
| B1 | PANTHER 1993 | 2.441 | 0.517 | 0.320 | 349.9 |
| B1 | PANTHER 1997 | 2.32 | 0.523 | 0.320 | |
| C1 | 5 | 5.184 | 0.235 | 0.1493 | 317.38 |
| C1 | 2.5 | 4.846 | 0.258 | 0.1491 | 317.25 |
| C1 | 1.25 | 4.696 | 0.266 | 0.1490 | 317.18 |
| C1 | PANTHER 1993 | 4.773 | 0.268 | 0.146 | 315.9 |
| C1 | PANTHER 1997 | 4.41 | 0.271 | 0.146 | |

PANTHER 1993 is Table 3.2 of NEA/NSC/DOC(93)25. The 1997 values are second
hand: Knight and Bryce as quoted in Table 5 of Imron, Ann. Nucl. Energy 133
(2019) 580, which rounds the C2 peak to 1.07. The third decimal of C2 is from
search extracts of the papers on the
[KANT](https://www.sciencedirect.com/science/article/pii/S1738573323000955) and
[ANCK](https://doi.org/10.1080/18811248.2007.9711323) codes, not from the
original.

- The observed order of the peak over the three steps is 1.07 for A1, 1.03 for
  B1 and 1.18 for C1. Extrapolated to zero step with it, the peaks are 1.313,
  2.356 and 4.58; assuming first order, 1.312, 2.355 and 4.55. C1 is not yet
  in the asymptotic range. At 1.25 ms the peaks are 0.8%, 0.9% and 2.6% above
  the first set.
- The constant mass flow omits the outflow of a thinning coolant. At 1.25 ms
  it reaches 1.2%, 2.0% and 1.6% of the inlet flow averaged over the heated
  channels of A1, B1 and C1, and 4.1%, 2.9% and 7.9% in the worst channel. At
  the A1 power peak it is 0.6% and 2.1%. These are the size of the omitted
  term, not of the error in the power. `coolant_history` holds them per step.
- **The coolant's heat capacity decides these peaks.** A coolant that stores no
  heat gives 0.745, 1.324 and 2.071 at 5 ms, and a coolant held at its initial
  state 1.642, 2.944 and 5.933. Directly deposited heat, 1.9% of the power,
  thins the coolant at once if nothing stores it.
- With 2x2 thermal channels per assembly, as PANTHER 1993 had, every peak falls
  towards PANTHER 1997, by 1.4%, 2.0% and 2.9%. 32 even layers raise A1 and
  C1 by 1.8% and 0.3% and lower B1 by 0.3%.
- The cladding surface stays below saturation, 344.8 C, in every run of the
  table below, and is under 291 C at the power peak. At full power it does not:
  it reaches 356 C in C2, so subcooled boiling is possible there.
- 40 pellet rings instead of 10 move the A1 peak by 0.1%.
- 4x4 nodes per assembly or 34 layers move the A1 worth by less than 1 pcm.
- The coupling must be updated. After the A1 ejection and without feedback the
  power grows at 28.01 1/s updated and 60.9 1/s held, against 27.98 1/s from
  the static solver.

One change at a time, 1.25 ms steps, updated. The excess is over the PANTHER
1997 peak of 1.27, 2.32 and 4.41:

| case | change | peak | excess, % | time, s | 5 s power | 5 s Doppler, C | highest cladding surface, C |
|---|---|---|---|---|---|---|---|
| A1 | none | 1.3242 | 4.3 | 0.534 | 0.1984 | 325.88 | |
| A1 | 2x2 channels | 1.3062 | 2.9 | 0.534 | 0.1959 | 325.37 | 317.4 |
| A1 | 32 even layers | 1.3485 | 6.2 | 0.534 | 0.1999 | 326.18 | 317.9 |
| B1 | none | 2.3780 | 2.5 | 0.524 | 0.3238 | 351.90 | |
| B1 | 2x2 channels | 2.3305 | 0.5 | 0.524 | 0.3174 | 350.59 | 309.1 |
| B1 | 32 even layers | 2.3717 | 2.2 | 0.529 | 0.3258 | 352.24 | 309.4 |
| C1 | none | 4.6961 | 6.5 | 0.266 | 0.1490 | 317.18 | 322.4 |
| C1 | 2x2 channels | 4.5602 | 3.4 | 0.265 | 0.1451 | 316.34 | 323.0 |
| C1 | 32 even layers | 4.7125 | 6.9 | 0.268 | 0.1501 | 317.37 | 322.5 |
| C1 | upwind coolant enthalpy | 4.6997 | 6.6 | 0.266 | 0.1415 | 315.93 | 322.2 |

Upwind enthalpy, `--coolant upwind`, gives a layer its outlet value instead of
the mean of inlet and outlet. The peak comes before the coolant heats up and
does not notice; the power at 5 s does. `enthalpy_history` holds the axial
profiles; they are smooth with either form, so the mean does not hide an
oscillation from layer to layer. `cladding_history` holds the hottest cladding
surface and its place at every step.

## Assembly power

`python assembly_power.py --problem iaea3d --subdivide 2 --dz 10`

Largest relative error in any assembly power, percent. IAEA-3D is against
ANL-7416 Supplement 2, solution 11-A1-1, Table 3.

| problem | nodes per assembly | layers, cm | FDM | NEM | SANM |
|---|---|---|---|---|---|
| IAEA-3D | 1x1 | 20 | 23.50 | 1.97 | 8.98 |
| IAEA-3D | 1x1 | 10 | 23.48 | 2.00 | 8.90 |
| IAEA-3D | 2x2 | 20 | 22.86 | 0.98 | 0.79 |
| IAEA-3D | 2x2 | 10 | 22.82 | 0.95 | 0.85 |
| IAEA-3D | 4x4 | 10 | 13.48 | 0.41 | 0.40 |
| IAEA-3D | 4x4 | 5 | 13.46 | 0.41 | 0.41 |
| IAEA-3D | 8x8 | 10 | 4.83 | 0.41 | 0.40 |
| BIBLIS-2D | deck mesh | | 22.94 | 0.89 | 0.25 |
| BIBLIS-2D | 2 per deck node | | 3.34 | 0.09 | 0.10 |
| BIBLIS-2D | 4 per deck node | | 0.75 | 0.10 | 0.10 |

The BIBLIS map was read from a reprint of Mueller and Weiss (1991), not the
original. It prints one assembly as both 1.081 and 1.088; the solver gives
1.0888. The table leaves that assembly out. Counting it as 1.081 makes the
converged error 0.72%.

The nodal kernels have settled at 0.4% by 4x4, so that is the difference
between the converged solution and the published map.

## Manufactured solution

`python analytic/mms.py --side 100 4 --nodes 4 8 16 32 64`

Two groups in a zero-flux cube, with 0.03 of the thermal removal of 0.08 1/cm
scattering back into the fast group. Relative L2 flux error on the finest
mesh, 64 nodes per side, and the order from 32:

| side, cm | kappa^2 at 64 nodes | FDM | NEM | SANM |
|---|---|---|---|---|
| 100 | 4.9e-02 to 4.9e-01 | 3.49e-05 (2.00) | 2.78e-07 (4.22) | 2.74e-07 (4.17) |
| 4 | 7.8e-05 to 7.8e-04 | 1.97e-04 (2.00) | 9.98e-08 (4.11) | 9.97e-08 (4.11) |
| 1 | 4.9e-06 to 4.9e-05 | 2.01e-04 (2.00) | 9.66e-08 (4.11) | 9.65e-08 (4.11) |
| 0.04 | 7.8e-09 to 7.8e-08 | 2.01e-04 (2.00) | 9.64e-08 (4.11) | 9.63e-08 (4.11) |

A thin node does not disturb SANM: its error is NEM's to 0.2% on every mesh
of the 0.04 cm cube. This problem is not a sharp test of the series, though.
With the closed forms in its place the error is the same down to kappa^2 of
about 1e-5, and 1.5 times larger at 32 nodes per side in the 0.04 cm cube.

## Colorset with absorber rods

`openmc_colorset/run.py`

A reflected 2x2 checkerboard of 9x9 pin assemblies, eight Ag-In-Cd rods in
assembly B. OpenNDM with SANM at 4x4 nodes per assembly, minus OpenMC
0.16.0 with ENDF/B-VIII.0, over six paired seeds of 20000 particles and 60
active batches. Intervals are 95%, Student. OpenMC gives assembly A 1.2989 of
the mean power and k = 1.13869.

| groups | constants from | factors | power of A, % | power of B, % | k, pcm |
|---|---|---|---|---|---|
| 2 | colorset | none | -0.99 ± 0.07 | +1.83 ± 0.14 | -277 ± 86 |
| 2 | colorset | ADF | +1.51 ± 0.09 | -2.79 ± 0.16 | +641 ± 95 |
| 2 | isolated | none | +1.13 ± 0.08 | -2.09 ± 0.14 | +441 ± 79 |
| 2 | isolated | ADF | +3.56 ± 0.12 | -6.60 ± 0.20 | +1359 ± 90 |
| 8 | colorset | none | -2.55 ± 0.07 | +4.73 ± 0.15 | -831 ± 90 |
| 8 | colorset | ADF | +0.13 ± 0.11 | -0.24 ± 0.20 | +127 ± 100 |
| 8 | isolated | none | -1.99 ± 0.07 | +3.68 ± 0.14 | -887 ± 79 |
| 8 | isolated | ADF | +0.68 ± 0.11 | -1.26 ± 0.20 | +80 ± 90 |

Two groups with discontinuity factors is the worst choice here, and eight
groups with them the best.

### More histories

`openmc_colorset/run.py transport ... --particles 100000 --batches 150 --entropy pin`

The same six seeds with 100 active batches of 100000 particles after 50
inactive, 8.3 times the histories. OpenMC gives assembly A 1.2982 of the mean
power and k = 1.13899.

| groups | constants from | factors | power of A, % | power of B, % | k, pcm |
|---|---|---|---|---|---|
| 2 | colorset | none | -0.94 ± 0.02 | +1.74 ± 0.04 | -322 ± 39 |
| 2 | colorset | ADF | +1.58 ± 0.02 | -2.92 ± 0.04 | +606 ± 38 |
| 2 | isolated | none | +1.15 ± 0.03 | -2.13 ± 0.05 | +400 ± 49 |
| 2 | isolated | ADF | +3.62 ± 0.03 | -6.69 ± 0.05 | +1328 ± 48 |
| 8 | colorset | none | -2.50 ± 0.02 | +4.62 ± 0.03 | -882 ± 38 |
| 8 | colorset | ADF | +0.22 ± 0.02 | -0.40 ± 0.04 | +89 ± 38 |
| 8 | isolated | none | -1.96 ± 0.02 | +3.62 ± 0.04 | -919 ± 51 |
| 8 | isolated | ADF | +0.74 ± 0.02 | -1.37 ± 0.04 | +59 ± 52 |

Every value agrees with the shorter runs within their intervals, which shrink
by 3 to 6 times for power and about 2 times for k. Eight groups with ADFs and colorset constants are now
resolved from zero, +0.22 ± 0.02%. Isolated constants raise the power of A by
2.04 ± 0.03 points in two groups and 0.52 ± 0.02 in eight, with ADFs.

The source entropy on a mesh of one cell per pin is level in all 18 runs: the
means of the two halves of the active batches differ by less than 0.001. At
4x4 nodes the nodal solutions are within 1.4 pcm and 0.004% of 16x16.

### Without the rods

`openmc_colorset/run.py transport ... --unrodded`

The eight rods replaced by assembly B's own fuel, with everything else the
same, 600 K data and seeds included. The assembly A runs are shared with the
rodded case. OpenMC gives assembly A 1.0632 of the mean power and
k = 1.37257.

| groups | constants from | factors | power of A, % | power of B, % | k, pcm |
|---|---|---|---|---|---|
| 2 | colorset | none | +0.37 ± 0.15 | -0.41 ± 0.16 | -27 ± 126 |
| 2 | colorset | ADF | +0.28 ± 0.16 | -0.32 ± 0.18 | -30 ± 126 |
| 2 | isolated | none | +0.41 ± 0.18 | -0.46 ± 0.20 | +6 ± 132 |
| 2 | isolated | ADF | +0.32 ± 0.20 | -0.37 ± 0.23 | +3 ± 134 |
| 8 | colorset | none | +0.04 ± 0.17 | -0.05 ± 0.20 | -39 ± 120 |
| 8 | colorset | ADF | -0.06 ± 0.20 | +0.07 ± 0.22 | -42 ± 121 |
| 8 | isolated | none | +0.07 ± 0.17 | -0.08 ± 0.20 | -9 ± 132 |
| 8 | isolated | ADF | -0.03 ± 0.20 | +0.04 ± 0.23 | -13 ± 134 |

Change in the power of A from colorset to isolated constants at fixed ADFs,
paired by seed, percentage points:

| groups | rodded | unrodded |
|---|---|---|
| 2 | +2.056 ± 0.049 | +0.044 ± 0.053 |
| 8 | +0.549 ± 0.020 | +0.029 ± 0.037 |

The environmental effect comes from the rods and not from the 600 K data.

## Small core with a water reflector

`openmc_colorset/core.py`

Twelve A and nine rodded B assemblies of the colorset, a ring of water one
assembly wide, vacuum outside, in two dimensions. Six seeds of 100000
particles and 80 active batches; OpenMC gives k = 0.95935. Fuel constants
come from the long runs of the isolated assemblies, or from the core itself.
Water constants and reflector factors come from an assembly of A beside
water. SANM at 8x8 nodes per assembly; in eight groups 4x4 is still 100 pcm
off, and 16x16 is within 2 pcm.

Assembly power, percent from OpenMC. Columns give the assembly type and its
offset from the centre, in assemblies; A01 is next to the centre. The 95%
intervals are at most 0.14:

| groups | constants | factors | B00 | A01 | B02 | B11 | A12 | RMS | k, pcm |
|---|---|---|---|---|---|---|---|---|---|
| | OpenMC | | 0.9448 | 1.3949 | 0.6613 | 0.7677 | 1.0950 | | |
| 2 | two-step | none | +0.6 | -3.2 | -1.1 | +2.6 | +1.4 | 2.1 | +3741 ± 25 |
| 2 | two-step | fuel | -3.8 | +1.8 | -7.6 | -2.9 | +2.6 | 4.0 | +4475 ± 27 |
| 2 | two-step | all | +4.8 | +9.1 | -9.3 | +1.0 | -3.9 | 6.3 | +2511 ± 22 |
| 2 | core | none | +3.2 | -5.4 | +2.3 | +5.2 | +0.5 | 3.5 | +3259 ± 23 |
| 2 | core | all | +7.5 | +6.5 | -6.0 | +3.7 | -4.4 | 5.3 | +1926 ± 19 |
| 8 | two-step | none | +5.3 | -4.1 | +3.2 | +5.6 | -0.9 | 3.6 | +133 ± 23 |
| 8 | two-step | fuel | +0.2 | +1.0 | -3.7 | -0.4 | +0.6 | 1.7 | +883 ± 27 |
| 8 | two-step | all | +2.9 | +3.3 | -4.2 | +1.1 | -1.5 | 2.6 | +342 ± 24 |
| 8 | core | none | +6.2 | -4.6 | +4.2 | +6.4 | -1.3 | 4.2 | +288 ± 21 |
| 8 | core | all | +3.8 | +2.9 | -3.3 | +1.8 | -1.9 | 2.5 | +466 ± 20 |

- Two groups miss k by 1900 to 4500 pcm. Eight groups bring that to 130 to
  880 pcm.
- The smallest k error, eight groups without factors, comes with powers 5.6%
  off, so part of it is cancellation.
- The best powers, 1.7% RMS, need the assembly factors in eight groups. The
  reflector factors lower the k error but not the power error.
- The water is hard on its own. Next to one A assembly, two groups are 6600
  pcm high without factors and 2700 with them; eight groups 1400 and 300.
  Raising the fast diffusion coefficient of the two-group core by 30% takes
  its k error from 3700 to 700 pcm, which points at fast leakage.

## Slab with anisotropic scattering

`openmc_slab/run.py`

Two homogeneous fuel and water mixtures, 10 cm each, reflected. Continuous
energy OpenMC with six seeds of 100000 particles and 60 active batches. The
multigroup solutions use the constants of the same run: discrete ordinates,
exact in space, 16 directions a side, with scattering to P3; and diffusion.
Differences are from the OpenMC run, intervals 95%, Student. The third column
is paired and nearly free of the sampling error.

| groups | scattering | power of A, % | from P3, points | k, pcm |
|---|---|---|---|---|
| 2 | P0, transport corrected | +1.34 ± 0.09 | +0.114 ± 0.001 | +43 ± 21 |
| 2 | P0 | +3.80 ± 0.09 | +2.573 ± 0.031 | +105 ± 21 |
| 2 | P1 | +1.21 ± 0.09 | -0.012 ± 0.000 | +39 ± 21 |
| 2 | P3 | +1.22 ± 0.09 |  | +40 ± 21 |
| 2 | diffusion | +1.25 ± 0.09 | +0.030 ± 0.001 | +40 ± 21 |
| 8 | P0, transport corrected | +0.39 ± 0.12 | +0.188 ± 0.001 | +11 ± 21 |
| 8 | P0 | +2.01 ± 0.12 | +1.802 ± 0.020 | +50 ± 21 |
| 8 | P1 | +0.17 ± 0.12 | -0.033 ± 0.000 | +5 ± 21 |
| 8 | P3 | +0.21 ± 0.12 |  | +6 ± 21 |
| 8 | diffusion | +0.23 ± 0.12 | +0.027 ± 0.001 | +7 ± 21 |

P1 is within 0.03 points of P3. Diffusion is 0.03 above P3 in both group
structures, whereas isotropic scattering with the transport correction is 0.11
and 0.19 above it. The error of the correction is thus larger than that of
diffusion, and the two are not separated when it is taken as the transport
reference. The gain from two to eight groups is 1.02 points with either P3 or
diffusion.

Multigroup OpenMC on the eight-group constants of the first seed agrees with
the discrete ordinates k to -7 ± 12 pcm for P1 and -1 ± 14 pcm for P3, one sigma.

## Nodal iterations that fail

`python neacrp/coupling_study.py B2 --kernel nem --boron 1186.4`

Largest `|dhat| / dtilde` between fuelled nodes, tip planes added to the deck
mesh without redistributing the layers. Cold start, 2000 outers at most.

| case | thinnest layer, cm | limit 10 | limit 1 | ratio in the fuel, limit 10 |
|---|---|---|---|---|
| A2, 16 layers, NEM, control | 7.70 | converges, 49 outers | converges, 39 | 0.65 |
| A2, 34 even layers, NEM, control | 3.85 | converges, 54 | converges, 54 | 0.44 |
| A2, 34 layers, NEM | 1.58 | stalls at 6.5e-4 | stalls at 2.9e-3 | 0.44 |
| B2, 18 layers, NEM | 3.13 | breaks down at outer 18 | never settles | 0.7, then 10 |
| A2, 66 layers, SANM | 0.35 | stalls at 0.05 | stalls at 0.02 | 10 at outer 30 |

- A2 on 34 layers has the same ratio as the control that converges, so the
  size of the correction is not what stalls it.
- B2 starts to grow at the 3.13 cm layers around the rod tip, at 277 to
  304 cm, between outers 10 and 15 and before any face is limited.
- A2 on 66 layers reaches the limit at the 0.345 cm layer, 356 cm.
- The largest ratio overall is usually in the bottom reflector, in the runs
  that converge as well.
- Lowering the limit to 1 rescues none of the three.

Two changes to the iteration, tried on the same meshes with a patched solver,
`results/b7_iteration_study.patch`. Flat leakage drops the quadratic axial
shape. Relaxation takes that share of each new interior correction. Outers to
converge, or how it failed:

| case | mesh | as is | flat axial leakage | relaxed 0.5 | 0.2 | 0.1 | flat, relaxed 0.5 |
|---|---|---|---|---|---|---|---|
| A2, NEM | 34, tips added | stalls | breaks down, 139 | 51 | 54 | 103 | 45 |
| B2, NEM | 18, tips added | breaks down, 19 | 94 | 48 | 58 | 109 | 48 |
| A2, SANM | 66, tips added | stalls | stalls | 56 | 63 | 123 | 47 |
| A2, NEM | 34, redistributed | 54 | 45 | 51 | 57 | 105 | 51 |
| B2, NEM | 16, deck | 47 | 48 | 38 | 58 | 102 | 47 |

The third is from the hot zero power fields, the rest from the coupled ones.
Taking half of each new correction makes all three converge in about 50
outers, and leaves the eigenvalue of the meshes that already did within
0.01 pcm. The failure is thus an unstable iteration and not a missing
solution. The leakage shape alone does not explain it.

## Timing

`python timing.py --threads 1`

Median of five runs, each in its own process, on an idle AMD Ryzen 9 6900HX
(8 physical cores, `powersave`), Release build. Wall time is the solve
without start-up.

| case | iterations | 1 thread, s | 8 threads, s | peak memory, MB |
|---|---|---|---|---|
| IAEA-3D, SANM, 2x2, 10 cm layers | 230 outers | 5.39 | 2.37 | 58 |
| LMW, 60 s at 0.25 s, held | 369214 | 131.8 | 98.2 | 55 |
| NEACRP A2 boron search | 58 thermal | 11.9 | 7.6 | 60 |
| NEACRP A2 ejection, 5 s, updated | 53276 | 73.9 | 60.9 | 64 |

Eight threads buy 2.3 times on the static solve and 1.2 to 1.6 on the rest.
The ejection was timed again at 0.6.0, the others at an earlier revision. The
`wall_s` of the other records was taken with several jobs running and is
not a timing.
