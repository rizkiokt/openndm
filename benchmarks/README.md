# OpenNDM benchmark decks

Each directory holds a runnable deck. Run one with `python run.py` from its
own directory.

| Deck | Type | Reference | Result | Status |
|---|---|---|---|---|
| `analytic/` | 1-group bare cuboid, 3D | Exact: `k = νΣf / (Σa + D B²)` | Nodal 0.01 pcm at 32 nodes/side, FDM 0.86 pcm at 64 | **Verified** |
| `iaea2d/` | 2-group PWR, quarter core, 2D | Published `k_eff = 1.029585` | NEM +0.2, SANM +6.0 pcm at 2×2 nodes per assembly | **Verified** |
| `iaea3d/` | 2-group PWR, quarter core, 3D | Published `k_eff = 1.02903` | NEM +2.6, SANM +10.5 pcm at 2×2 nodes per assembly, 10 cm layers | **Verified** |
| `biblis2d/` | 2-group PWR, quarter core, 2D, 8 compositions | Published `k_eff = 1.02511` | SANM −1.4 pcm at one node per assembly | **Verified** |
| `lmw/` | 2-group PWR rod transient, 3D | None in the specification | Power history, converged in mesh, not in time step | **Reported, not compared** |
| `neacrp/` | 2-group PWR rod ejection, 3D, 11 compositions, coupled | Published critical boron, NEA/NSC/DOC(93)25 Table 3.1 | Boron within **3.5 ppm** cold and **2.8 ppm** coupled; Doppler within **3.4 K** | **Verified on boron and temperature; peaking open** |

The specification's acceptance criterion is 100 pcm on `k_eff` for a static
benchmark with a published solution. All four static decks meet it, though
IAEA-3D with NEM needs more than one 20 cm node per assembly to. LMW is a
transient and has no reference in the specification the deck was parsed from;
what it is good for, and what it is not, is set out below.

Every deck runs through `common.benchmark_settings`, which is tighter than the
library defaults so that the reported eigenvalue is limited by the spatial
discretisation rather than by the iteration. At the library defaults these
decks sit about 0.4 pcm off their converged values, enough to blur a
comparison quoted to five decimal places.

## analytic — exact reference

The only reference here that needs no other code and no transcription: the
eigenvalue of a bare homogeneous cuboid with zero-flux faces is known in
closed form. It fixes the spatial discretisation, the boundary treatment and
the eigenvalue iteration together.

```
nodes/side                     FDM                     NEM                    SANM
         4  1.20755774 (+217.04 pcm)  1.20643446 (+104.71 pcm)  1.20643571 (+104.83 pcm)
         8  1.20593766 ( +55.03 pcm)  1.20543889 (  +5.15 pcm)  1.20543890 (  +5.15 pcm)
        16  1.20552544 ( +13.81 pcm)  1.20539000 (  +0.26 pcm)  1.20539000 (  +0.26 pcm)
        32  1.20542193 (  +3.45 pcm)  1.20538753 (  +0.01 pcm)  1.20538753 (  +0.01 pcm)
        64  1.20539603 (  +0.86 pcm)  1.20538740 (  +0.00 pcm)  1.20538740 (  +0.00 pcm)
```

FDM converges at exactly second order, the error falling by 4× per
refinement. NEM and SANM agree with each other to 1e-8 throughout and
converge at **fourth** order, the error falling by about 20× per refinement:
at 32 nodes per side they are 0.01 pcm out where FDM is 3.45.

This problem is the one that pins the boundary treatment, because its entire
remaining error used to live there. While boundary faces kept a finite
difference coupling the nodal kernels ran at third order and were only about
4× better than FDM. The one-node boundary problem and the linear transverse
leakage fit at boundary nodes are what removed that term.

## iaea2d — published reference 1.029585

ANL-7416 Supplement 2, Problem 11-A2. The assemblies on the two symmetry lines
are half as wide, the outer reflector faces have no incoming current, and
every region carries an axial buckling of 0.8e-4 cm^-2.

```
nodes/asm  nodes                       FDM                     NEM                    SANM
        1     69   1.032077 ( +249.2 pcm) 1.028810 (  -77.5 pcm) 1.030073 (  +48.8 pcm)
        2    276   1.029373 (  -21.2 pcm) 1.029587 (   +0.2 pcm) 1.029645 (   +6.0 pcm)
        4   1104   1.029127 (  -45.8 pcm) 1.029585 (   -0.0 pcm) 1.029586 (   +0.1 pcm)
        8   4416   1.029390 (  -19.5 pcm) 1.029585 (   -0.0 pcm) 1.029585 (   -0.0 pcm)
       16  17664   1.029528 (   -5.7 pcm) 1.029585 (   -0.0 pcm) 1.029585 (   -0.0 pcm)
```

**SANM and NEM converge on the published eigenvalue** from four nodes per
assembly onward. The two kernels share only the transverse leakage fit: NEM
closes its two-node problem with quartic polynomials, two moment equations and
the coarse-mesh outer-face currents, while SANM uses analytic basis functions
and the node-average constraint alone.

**Every assembly power is within 0.05% of ANL-7416** at four nodes per
assembly, the centre at 0.7456. The reference is the extrapolated thermal flux
of solution 11-A2-1, renormalised: every fuel has the same fission cross
section, so the two are proportional. One node per assembly is not
enough for the powers: the largest error there is 2.0% with NEM and 9.3% with
SANM.

**FDM is non-monotone, and that is not a defect.** It starts 249 pcm high at
20 cm, crosses the converged value, and approaches it from below at second
order. ANL-7416's own mesh-centred finite difference does the same, and its
9x9 value of 1.03208 is the 1.032077 above.

## iaea3d — published reference 1.02903

ANL-7416 Supplement 2, Problem 11.

```
 radial     dz   nodes                       FDM                     NEM                    SANM
      1   20.0    1311   1.031663 ( +263.3 pcm) 1.028000 ( -103.0 pcm) 1.029714 (  +68.4 pcm)
      1   10.0    2484   1.031630 ( +260.0 pcm) 1.028281 (  -74.9 pcm) 1.029550 (  +52.0 pcm)
      1    5.0    4830   1.031617 ( +258.7 pcm) 1.028294 (  -73.6 pcm) 1.029546 (  +51.6 pcm)
      2   20.0    5244   1.028858 (  -17.2 pcm) 1.028778 (  -25.2 pcm) 1.029298 (  +26.8 pcm)
      2   10.0    9936   1.028825 (  -20.5 pcm) 1.029056 (   +2.6 pcm) 1.029135 (  +10.5 pcm)
      2    5.0   19320   1.028812 (  -21.8 pcm) 1.029070 (   +4.0 pcm) 1.029131 (  +10.1 pcm)
      4   10.0   39744   1.028574 (  -45.6 pcm) 1.029051 (   +2.1 pcm) 1.029073 (   +4.3 pcm)
```

NEM on the coarsest mesh, one 20 cm node per assembly, is 103.0 pcm out and
misses the 100 pcm criterion. 10 cm layers bring it inside.

| z, cm | contents |
|---|---|
| 0 to 20 | reflector |
| 20 to 280 | the radial map; its rodded assemblies are rodded all the way down |
| 280 to 360 | the same, plus the partial rod at `[2, 2]` |
| 360 to 380 | reflector, rodded above every rod |

**The axial mesh puts the partial rod's tip exactly on a plane boundary.**
Smearing a rod tip across a node is worth tens of pcm and shows up as an axial
mesh that refuses to converge monotonically. `axial_mesh()` chooses the plane
counts above and below the tip separately, for any requested node height.

## The IAEA core was wrong until after 0.4.0

IAEA results from 0.4.0 and earlier are superseded. Those decks solved a
different core, wrong in every input except the cross sections:

| | through 0.4.0 | specification |
|---|---|---|
| Fuel assemblies, full core | 201 | 177 |
| Assemblies on the symmetry lines | full width | half width |
| Outer reflector faces | zero flux | no incoming current |
| 2D axial buckling | none | 0.8e-4 cm^-2 |
| 3D rods in the map | upper 260 cm | full height |
| 3D partial rod at `[2, 2]` | absent | upper 80 cm |

The errors cancelled. The 2D eigenvalue converged 6 pcm from the reference and
the 3D one within 45 pcm, so both passed a 100 pcm criterion.
The map had been adjusted until it was symmetric, had an unbroken fuel-1 band
and gave the right eigenvalue, and the 3D rods were inverted for the same
reason. Neither was checked against the specification.

The deck is now taken from KOMODO's `IAEA2D` and `IAEA3Ds` and checked against
ANL-7416. Three tests would have caught the old one: the 177 assemblies, the
published assembly powers, and limits of 2 pcm in 2D and 15 pcm in 3D on
refined meshes.

## BIBLIS-2D — published reference 1.02511

A 9x9 quarter core of 23.1226 cm assemblies over eight compositions, with
half-width assemblies on the two symmetry faces. The deck's assembly
divisions make the node mesh uniform at 11.5613 cm, so it runs at 17x17.

```
nodes/asm  nodes                       FDM                     NEM                    SANM
        1    514   1.028516 ( +340.6 pcm) 1.024993 (  -11.7 pcm) 1.025096 (   -1.4 pcm)
        2   2056   1.025826 (  +71.6 pcm) 1.025105 (   -0.5 pcm) 1.025109 (   -0.1 pcm)
        4   8224   1.025243 (  +13.3 pcm) 1.025110 (   -0.0 pcm) 1.025110 (   -0.0 pcm)
```

All three kernels converge on the published eigenvalue, the nodal ones to
0.05 pcm, and FDM gets there at second order — the error falls by roughly a
factor of five per refinement. SANM is 1.4 pcm out at one node per assembly.

### This deck was attempted once before and not shipped

The first attempt was written from memory. It was wrong twice over, and the
record is worth keeping because it is the case for not fitting.

The map used five of the eight defined compositions, and put fuel where the
reflector belongs. Relabelling the peripheral band moved the eigenvalue from
+253 pcm to -194 pcm without fixing the unused compositions, so neither
reading was right. All three kernels agreed with each other throughout, so
the solver was never implicated — the deck was wrong.

**And the reference was wrong too.** It was written against 1.02513. The
source deck states 1.02511.

So searching for a map that reproduced 1.02513 would have fitted a wrong
core to a wrong number, and the result would have been indistinguishable
from a pass. An 8x8 map over eight compositions has far too many degrees of
freedom for that search to mean anything. The IAEA-2D map was fitted that way
and was wrong, as set out above.

What closed it was the specification, not more effort: the deck is now
parsed from its source rather than transcribed, and lands 2.1 pcm out on the
first run with nothing tuned.

### Provenance

`biblis_data.py` is generated, not hand-written, from the KOMODO sample deck:

| | |
|---|---|
| Source | `smpl/static/BIBLIS` in [imronuke/KOMODO](https://github.com/imronuke/KOMODO) |
| Commit | `b70d4ee262dcbd2547993302f6f86bef6d4dca00` |
| sha256 | `0f1e275579fd13a22b944fd33207e3fe0bf442696715bc0260d3b8ac11442c6f` |
| Licence | MIT |

KOMODO is a machine-readable transcription; the underlying data is the
published BIBLIS PWR benchmark. Two conventions had to be resolved when
reading it, both checked by tests rather than assumed:

**The map is printed north row first.** Its y indices run south to north and
the half-width assembly is the last y entry, so the printed order is
reversed on the way in. Getting this wrong puts the half-width assemblies on
the outer faces instead of the symmetry cuts, which changes the core size
without changing the node count.

**Boundary codes are 0 zero flux, 1 zero incoming current, 2 reflective.**
The deck's `1 2 2 1 2 2` makes east and south the outer faces, west and
north the symmetry cuts, and both axial faces reflective, which is what
makes the problem two-dimensional.

## lmw — a scenario without an answer

The LMW operational transient is the first deck that runs rod banks, the
cusping correction, delayed precursors and θ-weighted integration at once.
Two banks move against each other over 60 seconds: bank 2 withdraws from 100
steps at t = 0, bank 1 inserts from 180 steps at t = 7.5 s, both at 3 steps
per second. One step is 1 cm against a 5 cm axial mesh, so a rod tip sits
inside a node four steps out of five and cusping is active almost throughout.

The data is parsed from the KOMODO sample deck; see `lmw/lmw_data.py` for the
provenance. **The deck states the scenario in full and does not state its
answer.** The published LMW reference is a power-versus-time curve, and that
is not in the file. So this deck is not a comparison, and the numbers below
are reported rather than scored. The temptation is to write the reference
curve down from memory and call the agreement verification; the BIBLIS record
below is what that looks like when it goes wrong.

Steady state at the initial bank positions, SANM, one node per 10 cm:
`k_eff = 0.999553`, which is 45 pcm from critical — an operating core, as the
scenario requires.

Power relative to the steady state, SANM, θ = 0.5, banks placed at each
interval's midpoint:

```
      dt         5s        10s        20s        26s        30s        45s        60s
  1.0000   1.069233   1.212338   1.519106   1.504421   1.371651   0.676743   0.411153
  0.5000   1.091074   1.263382   1.608773   1.555924   1.385818   0.652353   0.401617
  0.2500   1.106658   1.297768   1.662396   1.581240   1.389587   0.641001   0.397705
  0.1250   1.116069   1.317963   1.691344   1.593226   1.390426   0.635640   0.396002
  0.0625   1.121255   1.328937   1.706300   1.598944   1.390572   0.633043   0.395213
```

The shape is the one the scenario is built to produce: the power rises while
only bank 2 is moving, peaks near 20 s as bank 1 overtakes it, and ends below
where it started, with the banks worth −299 pcm net.

### The time step is the error, and the mesh is not

Eight times the nodes — 4 680 to 37 440 — moves `k_eff` by 1 pcm and the peak
by 0.06%:

```
 sub   nodes     k_eff        5s       10s       20s       30s       45s       60s
   1    4680  0.999553  1.106658  1.297768  1.662396  1.389587  0.641001  0.397705
   2   37440  0.999563  1.107148  1.299033  1.663423  1.385590  0.635054  0.392932
```

The time step is a different matter. The successive differences at the peak
are 0.0897, 0.0536, 0.0289, 0.0150 — halving, which is **first order** — so
the extrapolated peak is about 1.721 and the deck's own 0.25 s step sits
about 3.4% below it.

This is not a defect in the scheme. θ = 1/2 is second order, and measured at
2.05 on this core when the step resolves the prompt time constant of about a
millisecond. An operational transient runs two hundred times coarser than
that, which is the stiff regime where the θ method loses an order; §11.1 of
`docs/theory.md` has the measurement. It is the quantitative case for the
exponential flux transformation, which is the piece of FR-KIN-2 that is not
implemented, and this is the first number that says what its absence costs.

Two approximations sit underneath and are smaller than the above: the
nonlinear coupling coefficient D-hat is frozen at its static value for the whole
transient, and the cusping mixture is re-weighted against the previous step's
flux rather than the current one. Turning the flux weighting off entirely, or
switching from SANM to FDM, changes the observed convergence not at all.

## performance — the acceptance cases, measured for the first time

`performance/run.py` runs the NFR-PERF targets and reports each against the
number the specification states. It is not a correctness deck and has no
reference eigenvalue; it is not run in CI, because timing on a shared runner is
noisy enough to turn a performance gate into a disabled performance gate.

The core is IAEA-derived: the IAEA radial map and two-group data, on a uniform
pitch with zero flux outer faces and no partial rod.

A target without a machine is not a claim, so the deck names the hardware,
the governor, the build type and the compiler in its output. On an AMD Ryzen
9 6900HX (8 physical cores, `powersave`, Release, OpenMP, g++):

| case | target | measured | verdict |
|---|---|---|---|
| NFR-PERF-1 | < 1 s | 108 ms, 1656 nodes, 2 groups | pass |
| NFR-PERF-2 | < 10 s | 2.5 s, 6624 nodes, 8 groups | pass |
| NFR-PERF-3 | < 5 s | 0.32 s, five Picard iterations | pass |
| NFR-PERF-5 | < 500 MB | 52 MB peak RSS | pass |
| NFR-PERF-6 | < 0.3 s | 98 ms | pass |
| FR-OPT-3 | >= 2x from warm start | 1.09x | **fail** |
| NFR-PERF-7 | >= 60% on 8 threads | 31.8% | **fail** |
| NFR-PERF-4 | < 5 min | no adaptive time stepping exists | blocked |

Measured on 0.4.0 with the corrected map, on a desktop with other processes
running, so the times are upper bounds.

### The two that fail

**Parallel efficiency is 32%, not 60%.** The curve is 1.59x on two threads,
2.22x on four and 2.54x on eight. Amdahl on the eight-thread figure implies a
**31% serial fraction**, which is the cost FR-SOL-7 is marked `partial` for:
the ILU0 triangular solves are serial. The eigenvalue is bit-identical on
every thread count, so FR-OPT-4 holds.

NFR-PERF-7 applies above 1e5 nodes x groups and the NFR-PERF-2 problem is only
52992, so the scaling case is deliberately larger than it: 14904 nodes at eight
groups, 119232. At 26496 nodes it is 23%, so the figure is not a small-problem
artefact.

**Warm start saves two outers of 21 on a shuffled loading pattern.**
`Model.refresh()` keeps the flux, so the solve starts an order of magnitude
closer, but the outer error falls only by about 0.65 per iteration.

Skipping the `refresh()` is not an option: the solver keeps the cross sections
of the old loading pattern and the answer is **675 pcm wrong**. It converges
and looks plausible.

### The eight-group library is synthetic

NFR-PERF-2 asks for the NFR-PERF-1 problem at eight groups and no eight-group
data exists for this core. The deck keeps the IAEA thermal group exactly and
resolves its fast group into seven, each carrying the same absorption and
scattering seven times faster, so a neutron makes the same journey through a
longer chain. **The eigenvalue it produces means nothing on its own.** What
the library is for is an 8x8 scattering matrix and eight group sweeps per
outer, so that the solve costs what an eight-group solve costs.

It has earned its keep twice over as a correctness deck regardless: it was the
first deck in this repository with more than two groups, and it found the two
boundary-Dhat convergence defects fixed in #79 and #80.

### The Doppler feedback of NFR-PERF-3 is synthetic too

NFR-PERF-3 asks for a coupled steady state on the NFR-PERF-1 problem, and the
IAEA data is a single state point with no temperature dependence to branch on.
A library like that converges the Picard loop in one iteration, which times
nothing. So the deck gives it a fuel temperature axis of its own, absorption
rising 5% between 560 K and 1500 K, which is worth a few thousand pcm on this
core — the order a PWR carries. Each assembly column becomes one closed channel
at 90 kg/s, and a gigawatt over the map's 52 fuel positions is about 19 MW
each: about 39 K of rise on an average channel. **The
eigenvalue the loop lands on is not an IAEA number.** What the case is for is a
Picard loop of full solves, channel-and-conduction solves and cross section
interpolations, so that it costs what a coupled steady state costs.

Cross sections live per composition, so the feedback is resolved onto the four
the core map carries rather than onto all 1656 nodes. That is a property of the
IAEA map, not of the coupling, and it means the deck times the iteration count
of a nearly uniform feedback. A core with per-assembly branch data would do the
same number of solves against more interpolation work.

## Adding a deck

A deck is a directory with a `run.py` that imports shared data from
`benchmarks/common.py`, prints one summary line per kernel through
`common.report`, and states its reference value as a module constant. Add a
regression test in `tests/python/test_benchmarks.py` asserting against that
reference with an explicit tolerance. If a deck does not reproduce its
reference, say so in the table above with the number you actually get, rather
than quietly loosening the tolerance.

**Give any generated data module a name of its own** -- `biblis_data.py`,
`lmw_data.py` -- rather than `data.py`. Each deck puts its own directory on
`sys.path`, so two decks sharing a module name means the second one silently
imports the first one's data. Both of these were called `data.py` until they
existed at the same time, at which point the second deck to be imported got
the first deck's core map. `tests/python/test_benchmarks.py` already loads
each `run.py` under a unique name for the same reason.


## neacrp — published reference, first coupled comparison

The NEACRP 3-D LWR core transient benchmark, initial steady state. Six cases
over two geometries: A and B are quarter cores with rotational symmetry, C is
a half core. This deck runs the three hot zero power cases, where the coolant
carries no heat and the coupling has nothing to do, so the geometry, the cross
section expansion, the rod banks and the boron search are tested on their own.

```
case   critical boron, ppm      F_xy            F_Q
       OpenNDM  reference        OpenNDM  ref    OpenNDM  ref
A1       565.0      567.7   -2.7   2.005  1.909   3.086  2.874
B1      1251.4     1254.6   -3.2   1.335  1.276   2.064  1.932
C1      1131.8     1135.3   -3.5   1.549  1.445   2.399  2.187
```

**The boron is the result worth having.** Within 3.5 ppm on every case, all
three the same sign and much the same size, across two different geometries.
For comparison the NODAL3 code reports a maximum deviation of 10.1 ppm against
the same reference. A systematic -3 ppm says a small consistent difference in
the model, not a mistake in it.

**The peaking factors are not verified.** F_xy is 4.6 to 7.2 percent high and
F_Q 6.9 to 9.7 percent high, consistently across the three cases. Two things
are unresolved and neither has been chased:

NEACRP-L-335 Section 4 asks for B3, "maximum power peaking factor", which is
F_Q. It does not define F_xy; that column comes from the results document. The
row above states an inferred correspondence to the radial peaking OpenNDM
calls F_dH, not a verified one.

The reference runs 4 radial nodes per assembly, as this deck does, so the mesh
is not the difference. A peaking factor reported per assembly rather than per
node would be lower by about the right amount, but that is a guess and it has
not been checked against the source.

**This deck found a power normalisation bug** (#98). `Result.power` used to be
the power integrated over each node, while `absolute_power`, `radial_power`
and `axial_power` treated it as a density and weighted it by volume a second
time. Every earlier deck has a uniform mesh, where the two agree. This one's
axial layers run from 7.7 cm to 30 cm, so `Result.f_q` read 4.03 for A1, and
the thermal-hydraulics was handed a power shape skewed towards the thick
layers. `Result.power` is now a density with a volume-weighted mean of 1.

## neacrp at full power — the coupled comparison

A2, B2 and C2 run the same boron search against a converged thermal-hydraulic
state rather than an isolated solve. These are what exercise the coupling.

```
case   critical boron, ppm     F_xy          T_Doppler, C    T_centre peak, C
       OpenNDM  reference       OpenNDM  ref   OpenNDM  ref     OpenNDM  ref
A2      1157.8     1160.6  -2.8   1.206 1.198    549.5 546.1     1715.6 1671.9
B2      1189.7     1189.4  +0.3   1.194 1.170    547.0 543.7     1607.7 1576.6
C2      1157.8     1160.6  -2.8   1.206 1.198    549.5 546.1     1715.6 1671.9
```

**Boron within 2.8 ppm and the core-average Doppler temperature within 3.4 K**
on every case. The coupled cases are closer than the cold ones, which is the
right way round: at hot zero power the boron carries the whole reactivity
balance alone, while at full power the temperature feedback the deck models
takes part of it.

**C2 reproduces A2 to every digit shown.** That is what the reference says
should happen -- Table 3.1 gives the two identical boron, F_xy, F_Q, T_Dop and
T_centre, differing only in rod worth -- and it is worth more than it looks.
C2 is a half core of 7956 nodes with eight banks and A2 a quarter core of 3978
with seven. Two meshes, two symmetry treatments, one answer.

### Two corrections the run forced, both found by a crash

**Assemblies on a symmetry face were running far too cold.** They are modelled
as a half or a quarter of themselves and carry that fraction of the power, but
the channel model gives every channel one assembly's mass flow and one
assembly's pins. Scaling each channel's power up to a whole assembly's worth
fixes it: power and flow scale together, so a half assembly at half power
against half the flow sees the same enthalpy rise and the same per-pin linear
heat rate as a whole one. Boron went from +21.6 ppm to -1.7 and the average
Doppler temperature from -28.1 K to +0.7.

**The coupled loop oscillates undamped at full power.** Correcting the
symmetry assemblies made them hot enough to reach saturation transiently, and
void feedback on the coolant density is a steep enough reactivity term that an
undamped iteration will not settle. The deck runs at `relaxation=0.4`, which
changes the path to the fixed point and not the fixed point. The converged
state does not boil anywhere, so the answer is single phase as a PWR should
be; `two_phase=True` is left on because it costs nothing when nothing boils
and it is what let the iteration survive the excursion.

### What is still open

**F_Q is 2.2 to 3.4 percent high** at full power and 6.9 to 9.7 percent cold,
and the definition is not settled -- see the section above.

**The peak centreline temperature is 31 to 44 K high.** It was 8 to 16 K low
while the pellet conductivity was taken at each ring's outer boundary. Ten
rings then made the hottest pellet about 50 K too cold, which hid the
difference. The film coefficient, 3.0e4 W/(m^2 K), is the one input the
specification does not give, and it has not been adjusted to improve any of
these numbers.

The coupled deck solves its inner systems to 1e-7 rather than the default
1e-5. At 1e-5 the node power carries about 2e-4 of solver noise, above the
1e-6 coupling tolerance, and A2 cycles without converging at 1100 ppm.

**Rod worth is absent.** Table 3.1 gives it for all six cases, and it needs the
ejected assembly identified from Figures 3.1 to 3.6, which are images in the
specification.
