# OpenNDM theory manual

Every equation the code currently solves, with its discretisation written out
(NFR-QA-7). This covers what is implemented; see
[`status.md`](status.md) for what is not.

Notation: $G$ energy groups indexed $g$, nodes indexed $i$, surfaces indexed
$s$. A surface has a normal direction and two sides, lo and hi, with the
normal pointing from lo to hi.

---

## 1. The continuous problem

Multi-group neutron diffusion at steady state:

$$ -\nabla\cdot D_g \nabla\phi_g + \Sigma_{r,g}\,\phi_g
   = \sum_{g'\neq g} \Sigma_{s,g'\to g}\,\phi_{g'}
   + \frac{\chi_g}{k} \sum_{g'} \nu\Sigma_{f,g'}\,\phi_{g'} $$

with the removal cross section

$$ \Sigma_{r,g} = \Sigma_{a,g} + \sum_{g'\neq g} \Sigma_{s,g\to g'} $$

Within-group scattering never leaves the node and so appears on neither side.
$\Sigma_r$ is cached at library finalisation.

---

## 2. Coarse mesh finite difference

### 2.1 Node balance

Integrating over node $i$ gives, for each group,

$$ \sum_{s\in\text{faces}(i)} \pm J_s A_s + \Sigma_{r,g} V_i\,\phi_{i,g}
   = \sum_{g'\neq g} \Sigma_{s,g'\to g} V_i\,\phi_{i,g'}
   + \frac{\chi_g}{k} \sum_{g'} \nu\Sigma_{f,g'} V_i\,\phi_{i,g'} $$

with $+$ on the node's high faces and $-$ on its low faces, so the sum is the
net leakage out of the node.

### 2.2 Interface current

The coarse-mesh current across an interior surface is written

$$ J_s = -\tilde{D}_s\left(\phi_\text{hi} - \phi_\text{lo}\right)
   - \hat{D}_s\left(\phi_\text{hi} + \phi_\text{lo}\right) $$

$\tilde{D}$ is the finite difference coupling and $\hat{D}$ is the correction
the nodal kernel supplies. With $\hat{D} = 0$ this is exactly finite
differences.

### 2.3 Discontinuity factors

Let $f_\text{lo}$ and $f_\text{hi}$ be the discontinuity factors of the two
nodes on their shared face. Continuity of current and of *factor-weighted*
surface flux,

$$ f_\text{lo}\,\phi_{s,\text{lo}} = f_\text{hi}\,\phi_{s,\text{hi}}, \qquad
   J = \frac{2 D_\text{lo}\left(\phi_\text{lo} - \phi_{s,\text{lo}}\right)}{h_\text{lo}}
     = \frac{2 D_\text{hi}\left(\phi_{s,\text{hi}} - \phi_\text{hi}\right)}{h_\text{hi}} $$

eliminates the surface fluxes to give

$$ J = \Lambda\left(f_\text{lo}\,\phi_\text{lo} - f_\text{hi}\,\phi_\text{hi}\right),
   \qquad
   \Lambda = \frac{2 D_\text{lo} D_\text{hi}}
                  {f_\text{lo} h_\text{lo} D_\text{hi} + f_\text{hi} h_\text{hi} D_\text{lo}} $$

Matching this to the canonical form above gives the coupling and the initial
correction, before any nodal update:

$$ \tilde{D}_s = \frac{\Lambda\left(f_\text{lo} + f_\text{hi}\right)}{2}, \qquad
   \hat{D}_s = \frac{\Lambda\left(f_\text{hi} - f_\text{lo}\right)}{2} $$

So the discontinuity factors are folded into the coupling before the nonlinear
iteration starts, and the finite difference kernel already honours them.

### 2.4 Boundary faces

Write the boundary condition as $J_\text{out} = \gamma f \phi_s$ with the
node's outward normal, where $\gamma$ follows from the condition:

| Condition | $\gamma$ |
|---|---|
| reflective | $0$ |
| vacuum (Marshak, $J_\text{in} = 0$) | $1/2$ |
| albedo $\beta = J^-/J^+$ | $\dfrac{1 - \beta}{2(1 + \beta)}$ |
| zero flux | $\to \infty$ |

Combining with $J = 2D(\phi - \phi_s)/h$:

$$ \tilde{D}_\text{bc} = \frac{2 D \gamma f}{2 D + \gamma f h} $$

and in the zero-flux limit $\tilde{D}_\text{bc} = 2D/h$, where the
discontinuity factor drops out because the surface flux is zero either way.
The boundary contributes $+A\tilde{D}_\text{bc}$ to the node's diagonal.

$\hat{D}$ **is** updated on boundary faces, from the one-node problem of §3.6.
The same $\gamma$ serves both: the finite difference coupling above and the
boundary condition the nodal kernel imposes are the one relation, so they
cannot drift apart.

---

### 2.5 Rotated assemblies

A composition's discontinuity factors are generated for one orientation of the
assembly. The same assembly loaded at a position turned a quarter turn
presents different faces to its neighbours, so the factor the lattice reads on
a face is not the one stored against that face index (FR-OPT-7).

Faces are numbered $0$ to $5$ in the order $-x, +x, -y, +y, -z, +z$. A quarter
turn counter-clockwise about $+z$ carries the assembly's $+x$ face onto the
lattice's $+y$ direction, $+y$ onto $-x$, $-x$ onto $-y$ and $-y$ onto $+x$,
so the factor the lattice reads on face $m$ is the one the unrotated assembly
carried on face $\sigma(m)$, with

$$ \sigma(0) = 3, \quad \sigma(1) = 2, \quad \sigma(2) = 0, \quad
   \sigma(3) = 1, \quad \sigma(4) = 4, \quad \sigma(5) = 5 $$

The axial faces are fixed points because they do not move. Writing
$f^\text{lib}$ for the factors stored in the library and $r \in \{0, 1, 2, 3\}$
for the quarter turns applied to the assembly sitting at that position,

$$ f_{m,g} = f^\text{lib}_{\sigma^r(m),\,g} $$

and §2.3 and §2.4 read every factor through this map: on an interior surface
along axis $a$ the lo node contributes $f^\text{lib}$ at
$\sigma^{r_\text{lo}}(2a + 1)$ and the hi node at $\sigma^{r_\text{hi}}(2a)$,
and a boundary face $m$ contributes at $\sigma^{r}(m)$.

On the radial faces $\sigma$ is the 4-cycle $0 \to 3 \to 1 \to 2 \to 0$, so
$\sigma^4$ is the identity and $\sigma^2$ swaps each opposite pair. Rotation is
a permutation and nothing else: it is exactly invertible, it adds no arithmetic
to the coupling of §2.3, and it leaves a radially symmetric set unchanged. It
belongs to the position rather than to the composition, because one assembly
type is loaded at many positions in different orientations.

---

## 3. Transverse-integrated nodal kernels

### 3.1 The one-dimensional equation

Integrating the diffusion equation over the cross-section normal to axis $u$
and dividing by the transverse area gives, per node and group,

$$ -D\,\frac{d^2\phi}{du^2} + \Sigma_r\,\phi = Q(u) - L(u) $$

where $Q$ collects scattering and fission from the other groups and $L$ is the
transverse leakage,

$$ L(u) = \sum_{b\neq u} \frac{J_b(\text{high}) - J_b(\text{low})}{h_b} $$

evaluated from the coarse-mesh currents.

Map the node onto $\xi \in [-1/2, 1/2]$ with $u = h(\xi + 1/2)$ and use the
basis

$$ P_0 = 1, \qquad P_1 = 2\xi, \qquad P_2 = 6\xi^2 - \tfrac{1}{2} $$

all of which except $P_0$ integrate to zero over the node.

### 3.2 Transverse leakage fit

The leakage shape in node $i$ is the quadratic through the node-average
leakages of $i-1$, $i$, $i+1$:

$$ L(\xi) = L_i + l_1 P_1(\xi) + l_2 P_2(\xi) $$

with $l_1$, $l_2$ chosen so that the polynomial, extended over the neighbours,
reproduces their averages. With $a = h_{i-1}/h_i$, $b = h_{i+1}/h_i$,
$t = 1/2 + a$ and $s = 1/2 + b$:

$$ \begin{bmatrix}
     -(1+a) & (2t^3 - t/2)/a \\
     1+b    & (2s^3 - s/2)/b
   \end{bmatrix}
   \begin{bmatrix} l_1 \\ l_2 \end{bmatrix}
   =
   \begin{bmatrix} L_{i-1} - L_i \\ L_{i+1} - L_i \end{bmatrix} $$

At a core boundary one of the three averages does not exist, and what is put
in its place matters more than it looks.

**Reflective face.** The solution is mirror-symmetric about the face, so the
ghost node genuinely has $h_{i-1} = h_i$ and $L_{i-1} = L_i$. The quadratic
fit is kept and it is exact.

**Any other face.** There is no third average and nothing to invent one from,
so the quadratic drops to the linear fit through the two averages that do
exist:

$$ l_1 = \frac{L_{i+1} - L_i}{1 + h_{i+1}/h_i}, \qquad l_2 = 0 $$

with the mirrored form at a low-side face. This is what KOMODO does, and the
alternative — repeating the boundary node's own average, as though the face
were reflective when it is not — asserts a symmetry the solution does not
have. It costs more than the missing quadratic term does: on the bare cuboid
the observed order of both nodal kernels falls from 4 to 3, on the
manufactured solution the error at 32 nodes per side is 27 times larger, and
on a vacuum-bounded absorber box the nodal kernels track the finite
difference answer instead of converging away from it.

### 3.3 In-group fission

The fission source contains the group's own flux. Moving that term to the left
gives the effective removal

$$ \Sigma_{r,\text{eff}} = \Sigma_{r,g} - \frac{\chi_g\,\nu\Sigma_{f,g}}{k} $$

which can be negative in a strongly multiplying group. Both kernels handle
that; SANM switches to a trigonometric basis.

### 3.4 SANM

With $\kappa^2 = \Sigma_{r,\text{eff}} h^2 / D$ and the source projected onto
the quadratic basis as $S = (h^2/D)(Q - L) = s_0 + s_1 P_1 + s_2 P_2$, the
equation becomes

$$ -\phi'' + \kappa^2 \phi = S(\xi) $$

Write $P_1 = 2\xi$, $P_2 = 6\xi^2 - \tfrac{1}{2}$, and let
$\overline{\cosh}$ be the node average of $\cosh(\kappa\xi)$. The general
solution with node average $\bar\phi$ is

$$ \phi = \bar\phi\,E + A\,O + s_0 G_0 + s_1 G_1 + s_2 G_2 $$

$$ E = \frac{\cosh(\kappa\xi)}{\overline{\cosh}}, \qquad
   O = \frac{\sinh(\kappa\xi)}{\kappa}, \qquad
   G_0 = \frac{1 - E}{\kappa^2}, \qquad
   G_1 = \frac{P_1 - 2\,O}{\kappa^2}, \qquad
   G_2 = \frac{P_2 + 12\,G_0}{\kappa^2} $$

$E$ and $O$ solve the homogeneous equation and each $G_i$ solves it with
source $P_i$ ($P_0 = 1$, $P_2'' = 12$). $E$ averages to one and the others to
zero, so the node-average constraint is already met. For $\kappa^2 < 0$, a
strongly multiplying group, the hyperbolic functions become $\cos$ and $\sin$
of $\sqrt{-\kappa^2}\,\xi$.

That leaves exactly **one free coefficient per node**. A two-node problem
therefore has two unknowns, $A_\text{lo}$ and $A_\text{hi}$, closed by
factor-weighted flux continuity and current continuity at the interface:

$$ f_\text{lo}\,\phi_\text{lo}(+\tfrac{1}{2}) = f_\text{hi}\,\phi_\text{hi}(-\tfrac{1}{2}),
   \qquad
   -\frac{D_\text{lo}}{h_\text{lo}}\,\phi_\text{lo}'(+\tfrac{1}{2})
   = -\frac{D_\text{hi}}{h_\text{hi}}\,\phi_\text{hi}'(-\tfrac{1}{2}) $$

That is a 2×2 solve per surface per group. No outer boundary condition is
needed: the outer faces enter through the node averages, which the coarse-mesh
solution already knows.

The source $Q$ needs the *shapes* of the other groups, so the two-node problem
sweeps Gauss-Seidel over groups, projecting each group's current expansion
onto $\{P_0, P_1, P_2\}$ in closed form. With $s = \sinh(\kappa/2)/\kappa$ and
$c = \cosh(\kappa/2)$:

$$ \begin{aligned}
   \int O\,P_1\,d\xi   &= \frac{2(c - 2s)}{\kappa^2}, &
   \int E\,P_2\,d\xi   &= 1 - \frac{6(c - 2s)}{\kappa^2 s}, \\
   \int G_1 P_1\,d\xi  &= \frac{1}{\kappa^2}
                          \left(\frac{1}{3} - 2\int O\,P_1\,d\xi\right), &
   \int G_0 P_2\,d\xi  &= -\frac{1}{\kappa^2}\int E\,P_2\,d\xi, \\
   \int G_2 P_2\,d\xi  &= \frac{1}{\kappa^2}
                          \left(\frac{1}{5} + 12\int G_0 P_2\,d\xi\right)
   \end{aligned} $$

All five functions are finite at $\kappa^2 = 0$, but these closed forms cancel
to two powers of $\kappa^2$ there. For $|\kappa^2| < 1$ the face values and
moments are summed from their power series in $\kappa^2$ instead, twelve terms,
which reach round-off. $\kappa^2 = \Sigma_r h^2/D$ falls with the square of the
node width, so thin nodes are where this matters.

### 3.5 NEM

The flux is a quartic:

$$ \phi(\xi) = \bar\phi + a_1 f_1 + a_2 f_2 + a_3 f_3 + a_4 f_4 $$

$$ f_1 = 2\xi, \qquad f_2 = 6\xi^2 - \tfrac{1}{2}, \qquad
   f_3 = \xi^3 - \tfrac{\xi}{4}, \qquad f_4 = \xi^4 - 0.3\,\xi^2 + 0.0125 $$

All four integrate to zero, and $f_3$, $f_4$ additionally vanish at both
faces, so the surface fluxes are $\phi(\pm 1/2) = \bar\phi \pm a_1 + a_2$.

The weighted residual (moment) equations, taking $f_1$ and $f_2$ as weights,
give after evaluating the integrals

$$ \begin{aligned}
   -\frac{D}{h^2}\,a_3 + \Sigma_{r,\text{eff}}\left(\frac{a_1}{3} - \frac{a_3}{60}\right)
     &= \frac{q_1}{3} \\
   -\frac{D}{h^2}\,0.4\,a_4 + \Sigma_{r,\text{eff}}\left(\frac{a_2}{5} - \frac{a_4}{350}\right)
     &= \frac{q_2}{5}
   \end{aligned} $$

which express $a_1$ and $a_2$ linearly in $a_3$ and $a_4$:

$$ \begin{aligned}
   a_1 &= \frac{q_1}{\Sigma_{r,\text{eff}}}
          + a_3\left(\frac{3D}{\Sigma_{r,\text{eff}} h^2} + \frac{1}{20}\right) \\
   a_2 &= \frac{q_2}{\Sigma_{r,\text{eff}}}
          + a_4\left(\frac{2D}{\Sigma_{r,\text{eff}} h^2} + \frac{1}{70}\right)
   \end{aligned} $$

Two free coefficients per node remain, four for a two-node problem. Unlike
SANM the node-average constraint is already built into the basis, so the two
interface conditions are not enough; the two outer faces are closed with the
coarse-mesh net currents. That is a 4×4 solve per surface per group.

The moment equations divide by $\Sigma_{r,\text{eff}}$, so it is floored at
$10^{-10}$ in magnitude rather than allowed to blow the coefficients up.

### 3.6 The one-node boundary problem

A boundary face has no second node to be continuous with, so the two-node
problem of §3.4 and §3.5 does not apply to it. The one-node problem replaces
it. The node-average constraint and the boundary condition of §2.4 between
them determine the within-node shape, and the current that shape produces at
the face is what the nonlinear update matches.

For SANM the boundary condition fixes $A$, the only free coefficient. Writing the face at $\xi = s/2$, with $s = +1$ for a
high face and $-1$ for a low one, $J_\text{out} = \gamma f \phi(s/2)$ gives

$$ A = -s\,\frac{\gamma f K_\phi + s\,(D/h)\,K_{\phi'}}
               {(D/h)\,O'(\tfrac{1}{2}) + \gamma f\,O(\tfrac{1}{2})} $$

where $K_\phi$ and $K_{\phi'}$ are the parts of the face flux and its
derivative that do not involve $A$. In the zero-flux limit the condition
degenerates to $\phi(s/2) = 0$ and $A = -s K_\phi / O(\tfrac{1}{2})$,
with $D$ dropping out.

For NEM the two free coefficients $a_3, a_4$ need two equations: the boundary
condition, and the coarse-mesh net current at the node's other face. That is
the same row NEM already uses at the outer faces of a two-node problem.

Both are exactly determined, with no continuity rows and no iteration between
two nodes. A node whose other face along the same axis is also a boundary
keeps the finite difference coupling: it spans the core in that direction, and
there is no interior surface to carry information into it.

The consequence is that a problem whose exact solution lies in the kernel's
basis is now reproduced exactly rather than nearly. A one-dimensional slab,
homogeneous or reflected, is a cosine and a hyperbolic sine, both of which the
SANM basis spans; with the boundary faces closed this way and the transverse
leakage identically zero, SANM returns the analytic eigenvalue to round-off on
any mesh, five nodes included.

### 3.7 The nonlinear update

Whichever kernel is used, the two-node problem returns the interface current
$J_\text{nodal}$. The corrected coupling coefficient is whatever makes the
coarse-mesh system reproduce it:

$$ \hat{D}_s = -\frac{J_\text{nodal} + \tilde{D}_s\left(\phi_\text{hi} - \phi_\text{lo}\right)}
                     {\phi_\text{hi} + \phi_\text{lo}} $$

clamped to $|\hat{D}| \le \texttt{dhat\_limit}\cdot\tilde{D}$. Without a clamp
a large correction costs the coarse-mesh matrix its diagonal dominance; PARCS
and KOMODO clamp for the same reason.

Boundary faces are treated differently. Their $\hat{D}$ is the one-node face
current divided by a single node flux, and in an intermediate group of a
down-scatter chain at a zero-flux face that flux is small next to the source
driving it, so the ratio is badly conditioned. Two things follow:

- the step is under-relaxed by `Settings.boundary_relaxation` (default 0.5);
- an update that lands outside the band is **discarded** rather than clamped,
  keeping the value the face already had. Saturating it at the limit replaces
  an untrustworthy number with a large wrong one; discarding it on the first
  update falls back to the finite difference coupling.

Interior faces are neither damped nor discarded: their $\hat{D}$ divides by
the sum of two node fluxes and is tied to a neighbour by continuity, so it does
not have the same conditioning.

At convergence the coarse-mesh currents equal the nodal currents at every
interior surface, so the coarse-mesh solution carries the nodal accuracy while
the linear algebra stays a 7-point stencil.

---

## 4. Eigenvalue iteration

### 4.1 Power iteration with a Wielandt shift

Write the system as $A\phi = \frac{1}{k} F\phi$. The shifted form is

$$ \left(A - \frac{F}{k_s}\right)\phi^{m+1}
   = \left(\frac{1}{k^m} - \frac{1}{k_s}\right) F\phi^m $$

with $k_s = k + \text{shift}$. The eigenvalue update follows from requiring
consistency at the fixed point:

$$ \frac{1}{k^{m+1}} = \frac{1}{k_s}
   + \left(\frac{1}{k^m} - \frac{1}{k_s}\right)
     \frac{\langle F\phi^m \rangle}{\langle F\phi^{m+1} \rangle} $$

At convergence $\phi^{m+1} = \phi^m$ and this collapses to
$k^{m+1} = k^m$, so the shift changes the iteration path and nothing else.

**The shift must not be lagged.** The term $-F/k_s$ couples every group to
every other through $\chi_g\,\nu\Sigma_{f,g'}$. Where $\chi$ and
$\nu\Sigma_f$ occupy different groups, as in any two-group LWR library, that
coupling is *entirely* off the group diagonal: a single Gauss-Seidel sweep over
groups then adds the shift to one group's source and removes it again through
the eigenvalue term, leaving the flux update algebraically identical to the
unshifted one. The group sweep therefore repeats until the flux settles. On
the IAEA-2D core, SANM at one node per assembly, this is the difference between
468 and 88 outer iterations.

**The shift must be capped.** Where $\chi$ and $\nu\Sigma_f$ *do* share a
group, as in a one-group model, the shift subtracts directly from the diagonal
and a tight shift cancels removal outright. The system computes

$$ \frac{1}{k_s} \le \min_{i,g}\; 0.75\,
   \frac{\Sigma_{r,g} V_i}{\chi_g\,\nu\Sigma_{f,g} V_i} $$

and never exceeds it, which keeps the acceleration where it helps and backs
off where it would produce a singular operator.

### 4.2 Inner solves

Within group $g$, the system is a 7-point stencil on the node adjacency graph.
The right-hand side is

$$ b_g = \sum_{g'\neq g} \Sigma_{s,g'\to g}\,\phi_{g'}
   + \chi_g\left(\frac{1}{k_s}\sum_{g'\neq g} \nu\Sigma_{f,g'}\,\phi_{g'}
   + \lambda S\right), \qquad
   \lambda = \frac{1}{k} - \frac{1}{k_s} $$

with $S$ the fission source held fixed across the outer iteration. Each
group's system is solved by BiCGSTAB preconditioned by a zero-fill incomplete
LU using the same sparsity pattern. A zero pivot degrades that row to Jacobi
rather than failing, so a decoupled node surfaces as non-convergence and not as
a crash.

### 4.3 Determinism

Every inner product and norm sums the vector in fixed-size chunks of 512,
combining the chunk partials in index order. The reduction tree is therefore
identical for any thread count, and results are bit-identical on 1, 2, 4 and 8
threads (FR-OPT-4). Floating-point addition is not associative, so a naive
`omp reduction` would not have this property.

A cold solve discards the nonlinear correction along with the flux, so the
same model solved twice retraces the same iteration path rather than
depending on what the object happened to hold. Warm starting (FR-OPT-3) opts
out of that deliberately, and an adjoint run is the one case that must keep
the $\hat{D}$ a forward solve converged.

`Model.refresh()` rebuilds $\tilde{D}$ from the new diffusion coefficients and
keeps $\hat{D}$ and the flux, so a warm start survives a change to the model.
The retained $\hat{D}$ is the correction for the old model; the first nodal
update replaces it. Keeping it rather than resetting it to the
discontinuity-factor value saves outers: 18 against 22 on the shuffled case in
`benchmarks/performance`, 2 against 15 on a swap that changes nothing.

---

## 5. Adjoint

The adjoint operator is the transpose. Concretely:

- the scattering matrix is transposed, $\Sigma_{s,g\to g'}$ in place of
  $\Sigma_{s,g'\to g}$;
- the emission spectrum and the production cross section exchange roles, so
  the fission term becomes $\nu\Sigma_{f,g} \sum_{g'} \chi_{g'}\,\phi^\dagger_{g'}$;
- the two off-diagonal leakage entries of each interior surface are swapped,
  which is what transposes the $\hat{D}$ asymmetry.

Everything downstream, including the power iteration, is unchanged, so the
adjoint returns the same eigenvalue with a different flux shape. The nodal
kernels solve the *forward* transverse-integrated problem, so the nonlinear
update is not re-run for an adjoint solve: the coupling coefficients converged
by the forward solve are kept, and the transpose of the corrected forward
operator is exactly the corrected adjoint operator.

---

## 6. Fixed source

For subcritical multiplication the eigenvalue is fixed at one and the external
source $S_\text{ext}$ is added:

$$ A\phi - F\phi = S_\text{ext} V $$

assembled by taking the shifted operator at $1/k_s = 1$, which puts the
in-group fission term on the diagonal, and leaving the off-group fission on the
right-hand side. In a leakage-free box with a uniform source this reproduces
$\phi = S / (\Sigma_a - \nu\Sigma_f)$ exactly.

Because the in-group fission term sits on the diagonal here rather than in
the source, one Gauss-Seidel sweep over groups is exact unless the library
upscatters — the opposite of the shifted eigenvalue case in §4.1, where the
shift is entirely off the group diagonal and the sweep has to repeat.

The kernels see $S_\text{ext}$ through the same quadratic expansion as the
transverse leakage. For NEM only its first and second moments reach the
unknowns: a flat source cannot change a shape whose node average the
coarse-mesh solution has already fixed.

A single-node delta source is a different matter. The two-node closure
overshoots against a discontinuity that steep, and SANM can undershoot
slightly negative in the tail. That is a property of nodal methods rather than
of this implementation, and it is what `Settings.dhat_limit` exists to bound.

---

## 6a. Scattering multiplicity

OpenMC's `absorption` score counts fission and capture. It does **not** count
(n,2n) or (n,3n): those destroy one neutron and create several, and the extra
neutrons appear only in the row sums of the `nu-scatter matrix`, as an excess
over the plain `scatter matrix`.

The operator in §2 cannot see that production. Summing the group balance over
$g$, the in-scatter and out-scatter terms are the same double sum with the
indices relabelled, so they cancel identically:

$$ \sum_g \sum_{g'\neq g} \Sigma_{s,g\to g'}\,\phi_g
   = \sum_g \sum_{g'\neq g} \Sigma_{s,g'\to g}\,\phi_{g'} $$

leaving $k = \sum \nu\Sigma_f\phi \,/ \sum \Sigma_a\phi$ with the (n,xn)
neutrons nowhere in it, whichever scattering matrix was supplied.

The fix is exact rather than a correction factor. The true balance with
multiplicity is

$$ \Sigma_{a,g}\,\phi_g + \Sigma^\text{tot}_{s,g}\,\phi_g
   = \sum_{g'} \nu\Sigma_{s,g'\to g}\,\phi_{g'} + \frac{\chi_g}{k} F $$

and moving the self-scatter term across gives a removal cross section
$\Sigma_a + \Sigma_s^\text{tot} - \nu\Sigma_{s,g\to g}$. Supplying the
nu-weighted matrix to §2 instead forms
$\Sigma_a + \nu\Sigma_s^\text{tot} - \nu\Sigma_{s,g\to g}$. The two differ by
exactly the multiplicity excess $\nu\Sigma_s^\text{tot} - \Sigma_s^\text{tot}$,
so subtracting that excess from the absorption cross section reproduces the
correct operator **group by group**, not merely in the global balance.

`openndm.gc.from_mgxs_library` does this by default when the library carries
both matrices, and warns when it cannot. On a homogenised UO2 and water
mixture the effect is 230 pcm, and the eigenvalue is the only symptom: the
scattering orientation, the computed spectrum and the solver's internal
consistency all look perfect without it. See `tests/validation/README.md`.

---

## 7. Critical spectrum and buckling search

For a homogeneous medium with buckling $B^2$:

$$ \left(\Sigma_{t,g} + D_g(B^2)\,B^2\right)\phi_g
   - \sum_{g'} \Sigma_{s0,g'\to g}\,\phi_{g'}
   = \frac{\chi_g}{k} \sum_{g'} \nu\Sigma_{f,g'}\,\phi_{g'} $$

The fission source is rank one, so $k(B^2)$ is available in closed form:

$$ k(B^2) = \nu\Sigma_f^{T} M(B^2)^{-1} \chi, \qquad
   M = \operatorname{diag}\!\left(\Sigma_t + D B^2\right) - \Sigma_{s0}^{T} $$

and the search reduces to a scalar root find. The two conventions differ only
in $D$:

- **P1**: $D_g = 1 / (3\Sigma_{tr,g})$, independent of buckling.
- **B1**: $D_g = \gamma_g / (3\Sigma_{tr,g})$ with, for
  $x_g = B^2/\Sigma_{t,g}^2$,

$$ \alpha_g = \begin{cases}
     \dfrac{\arctan\sqrt{x_g}}{\sqrt{x_g}} & x_g > 0 \\[1.5ex]
     \dfrac{\operatorname{artanh}\sqrt{-x_g}}{\sqrt{-x_g}} & x_g < 0
   \end{cases}
   \qquad
   \gamma_g = \frac{x_g}{3\left(1/\alpha_g - 1\right)} $$

$\alpha \approx 1 - x/3$ for small $x$, so $\gamma \to 1$ and B1 reduces to P1
as $B \to 0$. This is verified directly in the test suite.

The root is bracketed outward from zero on whichever side reduces $k$ toward
the target: positive for a medium supercritical at infinite dilution, negative
otherwise. On the negative side the physical region is bounded — far enough
below zero the leakage term cancels removal and the flux solution changes sign
— so the search walks *inward* until the residual is defined before expanding
outward.

---

## 8. Derived quantities

Node power is the density $p_i = \sum_g \kappa\Sigma_{f,g}\,\phi_{i,g}$,
normalised so that $\sum_i p_i V_i / \sum_i V_i = 1$ over the nodes that
carry power. Radial and axial profiles are volume-weighted collapses of that
onto the lattice, each normalised to a volume-weighted mean of one. $F_q$ is
the peak node power density over the core average and $F_{\Delta H}$ the peak
radial power, on any mesh.

Flux is normalised so the volume-averaged total flux over all groups is one,
which makes results comparable between meshes and between runs.

---

## 9. Delayed neutron precursors

For precursor group $d$ in node $i$,

$$ \frac{dC_{d,i}}{dt} = \beta_d F_i(t) - \lambda_d C_{d,i}, \qquad
   F_i = \sum_g \nu\Sigma_{f,g,i}\,\phi_{g,i} $$

This is linear in $C$ once $F$ is known, so it is integrated in **closed
form** across a step rather than with the scheme used for the flux. Taking
$F$ linear across the step, $F(s) = F_0 + (F_1-F_0)s/\Delta t$, the integrating
factor gives exactly

$$ C_d(\Delta t) = C_d(0)\,e^{-\lambda_d \Delta t}
   + \beta_d\left[F_0 I_0 + \frac{F_1-F_0}{\Delta t} I_1\right] $$

$$ I_0 = \int_0^{\Delta t}\! e^{-\lambda(\Delta t-s)}\,ds
      = \frac{1-e^{-\lambda \Delta t}}{\lambda}, \qquad
   I_1 = \int_0^{\Delta t}\! s\,e^{-\lambda(\Delta t-s)}\,ds
      = \frac{\Delta t - I_0}{\lambda} $$

Two consequences are worth stating because they are what the tests check.

**A linear fission source is reproduced exactly**, for any step size. The
scheme's only approximation is the shape of $F$ within the step, so its error
is entirely the error in that assumption — there is no separate time
discretisation error in the precursor equation itself.

**Equilibrium is a fixed point.** Setting $F_0 = F_1 = F$ and
$C_d(0) = \beta_d F/\lambda_d$ returns the same value, again for any step
size, since $e^{-x} + (1-e^{-x}) = 1$. A reactor at steady state therefore
stays there. A scheme that misses this starts every transient with a jump
that looks like physics.

### 9.1 Evaluating the integrals

Both closed forms are catastrophic cancellations as $\lambda \Delta t \to 0$:
$I_0$ loses digits, and $I_1$, being a difference of two nearly equal
quantities divided by a small number, loses all of them well before
$\lambda\Delta t$ underflows. Their limits are $\Delta t$ and
$\Delta t^2/2$, and below $\lambda\Delta t = 10^{-4}$ they are evaluated by
series

$$ I_0 \simeq \Delta t\left(1 - \frac{x}{2} + \frac{x^2}{6}
     - \frac{x^3}{24}\right), \qquad
   I_1 \simeq \Delta t^2\left(\frac{1}{2} - \frac{x}{3} + \frac{x^2}{8}
     - \frac{x^3}{30}\right), \qquad x = \lambda\Delta t $$

which is why a precursor group with a very long half-life and a short step
does not quietly poison the delayed source.

### 9.2 The delayed source

$$ S^{\text{delayed}}_{g,i} = \sum_d \lambda_d C_{d,i}\, \chi^d_g $$

with $\chi^d$ the delayed spectrum of group $d$ (FR-XS-3). A library without
one puts every delayed neutron in the top group, which is right for a
one-group problem and wrong for any real multi-group library.

## 10. Time integration

The flux is advanced by a $\theta$-weighted scheme (FR-KIN-2). Writing the
time derivative as $R(\phi)$ — leakage, removal, scattering, prompt fission
and the delayed source — and dividing through by $\theta$,

$$ T\left(\phi^{n+1} - \phi^n\right) = R^{n+1}
   + \frac{1-\theta}{\theta} R^n, \qquad
   T_{g,i} = \frac{V_i}{v_g\,\theta\,\Delta t} $$

so each step is a fixed-source solve on the static operator with $T$ added to
the diagonal. $\theta = 1$ is fully implicit, $\theta = 1/2$ Crank-Nicolson.

**$R^n$ is evaluated against the cross sections this step runs with, not the
ones the previous step ended with.** A perturbation applied between steps
belongs to the interval that follows it, so the operator either half of the
scheme sees is the new one; only the flux and the precursors come from the
previous step. Using the stale operator instead injects a local $O(1)$ error
at the step where the perturbation lands — one step, so $O(\Delta t)$
overall, which drags Crank-Nicolson down to first order while leaving
$\theta = 1$ untouched, because it never reads this term. Half the scheme
then looks correct, which is what makes the error worth stating here.

### 10.1 Folding the precursors into the fission spectrum

The analytic precursor solution of §9 is *linear* in the new fission source,

$$ C_d^{n+1} = \underbrace{C_d^n e^{-\lambda_d \Delta t}
   + \beta_d \tilde F^n\!\left(I_0 - \frac{I_1}{\Delta t}\right)}_{\text{known}}
   + \beta_d \tilde F^{n+1} \frac{I_1}{\Delta t} $$

so the part of the delayed source that depends on the new flux is
proportional to $\tilde F^{n+1}$ and merges into the fission term:

$$ \chi^{\text{eff}}_g = \chi^p_g (1-\beta)
   + \sum_d \lambda_d \chi^d_g \beta_d \frac{I_1}{\Delta t} $$

The step is then a single fixed-source solve with an effective emission
spectrum, rather than an iteration between the flux and the precursors.

### 10.2 Criticality normalisation

A static solve generally returns $k \neq 1$. The fission source is divided by
that eigenvalue for the whole transient, which makes the initial state
exactly critical. Without it a core at $k = 1.03$ ramps from the first step,
and the ramp looks like physics rather than like an inconsistent initial
condition. The prompt spectrum follows from the total and delayed ones,

$$ \chi^p_g = \frac{\chi_g - \sum_d \beta_d \chi^d_g}{1 - \beta} $$

so that $\chi^p(1-\beta) + \sum_d \beta_d \chi^d = \chi$ exactly and the
null transient closes.

### 10.3 The coupling correction inside a step

By default $\widehat{D}$ is held at the value the static solve left. FDM has
nothing to hold; for the nodal kernels the error grows with how far the flux
shape moves from the static one.

`Settings.transient_nodal_update` solves the two-node problems of §3 inside
the step instead. They are the static ones at the initial eigenvalue $k_0$
with an external source, the density of everything the transient adds:

$$ q_{i,g} = \frac{1}{V_i}\left[ S_{i,g} - T_{i,g}\,\phi_{i,g}
   + \left(\chi^\text{eff}_g - \chi_g\right)\frac{F_i}{k_0} \right] $$

$S$ is the part of the step's source known from the previous step, $T$ the
time removal, $\chi^\text{eff}$ the spectrum of §10.1 and $F$ the fission
production. The node balance is then the one the coarse mesh solves, and $q$
vanishes at steady state, so a null transient stays null. For $\theta < 1$
the correction is also brought onto the new cross sections before the
explicit half is evaluated.

$\widehat{D}$ is updated every `nodal_update_interval` iterations, and a step
is accepted only on an iteration that updated it. The interval does not move
the answer; 20 is several times faster than 1.

### 10.4 What is not done

Adaptive time stepping (FR-KIN-3) and the exponential
transformation (FR-KIN-2) are not implemented.

## 10a. Square-root temperature feedback

Doppler broadening of a capture resonance widens it as the square root of the
fuel temperature, so the resonance-integral change follows

$$ \Sigma(T) = \Sigma_0\left[1 + \gamma\left(\sqrt{T} -
   \sqrt{T_0}\right)\right] $$

A per-Kelvin coefficient is a linearisation of this about $T_0$, and over the
hundreds of Kelvin a transient covers the two part company. The LRA BWR
specification defines its feedback in exactly the form above, so running it
as specified requires the law rather than the linearisation.

Cross sections live per composition rather than per node, so a temperature
*distribution* needs one composition per region that can hold its own
temperature.

## 11. Verification of the time integration

A leakage-free box reduces the spatial solve to exact point kinetics, which
gives closed-form answers to check against — no other code and no
transcribed deck.

| Check | Result |
|---|---|
| Null transient | Power constant to 1 part in $10^{10}$ over 2 s, both $\theta$ |
| Prompt jump | $\beta/(\beta-\rho)$ to 0.5% |
| Asymptotic period | Inhour root to 0.2% |
| Observed order, $\theta = 1$ | 1.00 |
| Observed order, $\theta = 1/2$ | 2.00 |

The order has to be measured **inside the prompt layer**. Later on the
amplitude is set by the precursor equation, which is integrated in closed
form, and that masks the order of the flux scheme entirely: both weightings
look second order there. Measuring in the wrong window is how an error of
this kind stays hidden.

### 11.1 The order an operational transient actually sees

The prompt time constant is $\Lambda / (\beta - \rho)$, of order a millisecond,
and an operational transient runs at a quarter of a second, some two hundred
times larger. The order survives that. Measured on the LMW core with a smooth
0.4% ramp of the thermal absorption of one fuel over 2 s, the ramp taken at
each step's midpoint, from the power at the end of the ramp:

| $\Delta t$, s | change on halving, $\theta = 1/2$ | order |
|---|---|---|
| 0.5 to 0.25 | -3.0% | |
| 0.25 to 0.125 | -0.62% | 2.3 |
| 0.125 to 0.0625 | -0.13% | 2.2 |
| 0.0625 to 0.03125 | -0.03% | 2.0 |

Two conditions apply, and missing either looks like a loss of order.

- **Every step must meet `step_tolerance`.** These steps take 1800 to 4300
  iterations. Capped at 50 the same runs change by 4 to 14% per halving, at an
  apparent order that stays below one. A step that reaches
  `max_step_iterations` raises `ConvergenceError`.
- **A changing cross section belongs at the step's midpoint** for
  $\theta = 1/2$, because the step holds one operator over the interval. At
  the end of the interval the same ramp is first order.

An earlier version of this section reported that the method itself drops to
first order at these steps. It measured capped steps.

---

## 12. Water properties

IAPWS-IF97 from IAPWS R7-97(2012): region 1 (compressed liquid), region 2
(vapour) and region 4 (the saturation line). Region 1 is a fundamental
equation for the specific Gibbs free energy in dimensionless form,

$$ \gamma(\pi, \tau) = \sum_i n_i\,(7.1 - \pi)^{I_i}\,(\tau - 1.222)^{J_i},
   \qquad \pi = \frac{p}{16.53\ \text{MPa}}, \quad \tau = \frac{1386\ \text{K}}{T} $$

from which

$$ v = \frac{RT}{p}\,\pi\gamma_\pi, \qquad h = RT\,\tau\gamma_\tau, \qquad
   c_p = -R\,\tau^2\gamma_{\tau\tau}, \qquad R = 461.526\ \text{J/(kg K)} $$

Both $7.1 - \pi$ and $\tau - 1.222$ are strictly positive everywhere in region
1 — $\pi$ reaches 6.05 at 100 MPa and $\tau$ falls to 2.224 at 623.15 K — so
the negative exponents in the table need no special handling.

Region 2 splits the Gibbs energy into an ideal-gas part and a residual,

$$ \gamma = \ln\pi + \sum_i n^o_i\,\tau^{J^o_i}
   + \sum_i n_i\,\pi^{I_i}\,(\tau - 0.5)^{J_i},
   \qquad \pi = \frac{p}{1\ \text{MPa}}, \quad \tau = \frac{540\ \text{K}}{T} $$

with $v$, $h$ and $c_p$ following from the same derivatives as region 1.
Region 4 gives the saturation pressure and temperature explicitly, and the
saturated liquid and vapour states are region 1 and region 2 evaluated on that
line. Region 3 is not implemented, which bounds the saturation line at
16.529 MPa, where it meets the B23 boundary; above that the saturation
accessors refuse rather than extrapolate.

### Why the inverse is iterated rather than tabulated

The release gives a backward equation `T(p,h)` with its own 20 coefficients,
whose purpose is to avoid iteration. It is not used here. The release permits
it to differ from the basic equation by up to 25 mK, and it is a second table
that has to be kept consistent with the first.

Instead `T(p,h)` is a Newton iteration on the basic equation, whose derivative
is the specific heat the same equation already provides. Enthalpy rises
monotonically with temperature throughout region 1, so there is one root and
it is reached in a few steps. The result is exact against the equation it
inverts, which is a stronger guarantee than 25 mK, and against the backward
equation's own published test values it lands 6.5 to 16.8 mK away — inside the
allowance, as it must be.

The iteration is clipped to the saturation temperature at that pressure rather
than to region 1's flat upper bound, because the ceiling is where water stops
being liquid and that depends on pressure.

---

## 12a. Channel energy balance

`ChannelModel` is one closed channel per radial lattice position carrying
nodes (FR-TH-1). The mass flow $\dot m$ is fixed and the pressure $p$ is
constant, there being no momentum equation, so the only conservation law left
is energy. Channels run bottom to top. Enthalpies are J/kg, powers W, flows
kg/s, pressures Pa and temperatures K; node heights come from the mesh in cm
and enter as metres.

With $q_k$ the power raised in the $k$-th node of a channel, steady energy
conservation at constant flow puts the enthalpy leaving it at

$$ h_\text{out} = h_\text{in} + \frac{1}{\dot m}\sum_k q_k, \qquad
   h_\text{in} = h(p, T_\text{in}) $$

and the node-average enthalpy at the mid-height value

$$ h_k = h_\text{in} + \frac{1}{\dot m}
   \left(\sum_{j<k} q_j + \tfrac{1}{2}q_k\right) $$

The integral up the channel is a cumulative sum, and the enthalpy is linear in
the power raised below, so the half-node term is a node's exact average rather
than a midpoint approximation to it. A plane a column does not reach raises no
power and contributes nothing.

In steady state every watt reaches the coolant whatever route it takes, so the
directly deposited fraction $f$ does not enter the enthalpy rise. It divides
the power between coolant and pin, and so sets the linear heat rate the
conduction model consumes,

$$ q'_k = (1 - f)\,\frac{q_k}{N_p\,\Delta z_k} $$

with $N_p$ the heated pins in the channel and $\Delta z_k$ the node height.
The mass flux the model reports is $G = \dot m / A_f$, the free flow area $A_f$
being the lattice cells the rods occupy less the rods themselves, pins and
guide tubes counted separately. No heat transfer or friction correlation is
evaluated: the film coefficient is injected, as §12c describes.

### 12a.1 Enthalpy inversion

Temperature and density are not advanced themselves. They follow from the
enthalpy,

$$ T_k = T(p, h_k), \qquad \rho_k = \rho(p, T_k) $$

so the model is exact to the properties it is given. $T(p, h)$ is the Newton
inversion of §12.

---

## 12b. Two-phase closure

With `two_phase` the enthalpy integration above is unchanged and only its
inversion differs (FR-TH-5). Writing $h_f$ and $h_g$ for the saturated liquid
and vapour enthalpies at $p$, a node with $h_k \le h_f$ takes the single-phase
path of §12a.1 untouched, so a channel that never reaches saturation gives
bit-identical answers either way. Above $h_f$ the temperature stops at the
boiling point and the surplus becomes quality,

$$ T_k = T_\text{sat}(p), \qquad x_k = \frac{h_k - h_f}{h_g - h_f} $$

which is the equilibrium quality: there is no subcooled boiling model, so $x$
is zero at and below $h_f$. Void follows from quality at a slip ratio $S$,

$$ \alpha_k = \left[1 + \frac{1 - x_k}{x_k}\,
   \frac{\rho_g}{\rho_f}\,S\right]^{-1} $$

and the mixture density is the void-weighted mean of the two saturated
densities,

$$ \rho_k = \alpha_k \rho_g + (1 - \alpha_k)\,\rho_f $$

At $S = 1$ these two are the homogeneous equilibrium model, and together they
are exactly the inverse of the mass-weighted specific volume,
$\rho_k^{-1} = x_k v_g + (1 - x_k) v_f$. Any other $S$ is a correlation the
caller is choosing rather than a model this code owns.

A node reaching $h_k > h_g$ is refused rather than extrapolated. Superheated
steam is not modelled, so a channel that boils dry is an input error.

---

## 12c. Steady pin conduction

`PinConduction.solve` is one-dimensional radial conduction from the pellet
centreline out to the bulk coolant, across four resistances in series
(FR-TH-2): the pellet, the pellet-to-cladding gap, the cladding and the film.
Only the pellet generates heat, so the outer three each carry the whole linear
heat rate $q'$ and are single resistances with no internal mesh. With $R$ the
pellet radius, $r_{ci}$ and $r_{co}$ the cladding radii, $h_\text{gap}$ the
gap conductance, $h_\text{film}$ the film coefficient and $T_b$ the bulk
coolant temperature, the march runs inwards from the coolant:

$$ T_{co} = T_b + \frac{q'}{2\pi r_{co} h_\text{film}}, \qquad
   T_{ci} = T_{co} + \frac{q' \ln(r_{co}/r_{ci})}{2\pi k_c(T_{co})}, \qquad
   T_N = T_{ci} + \frac{q'}{2\pi R\,h_\text{gap}} $$

$T_N$ is the pellet surface. The gap conductance is referred to the pellet
outer surface and the film coefficient to the cladding outer surface, which is
what the two areas say.

The pellet is split into $N$ rings of equal thickness,
$r_0 = 0 < r_1 < \dots < r_N = R$, and carries a uniform volumetric source
$q''' = q' / (\pi R^2)$. Conduction across one ring integrates exactly,

$$ \int_{T_{i+1}}^{T_i} k_f(T)\,dT = \frac{q'''\,(r_{i+1}^2 - r_i^2)}{4} $$

which is the ring relation of §13 in its steady limit: nothing is stored, and
with a ring source of $q'''$ the logarithmic term of that relation vanishes.
At constant conductivity it reproduces the analytic parabola
$T(r) = T_N + q'''(R^2 - r^2)/4k_f$ at every ring boundary for any ring count.

The integral is taken with a three-point Gauss rule, exact for a conductivity
of degree five in temperature, and Newton's method finds $T_i$; the derivative
is $k_f(T_i)$. The steady profile then does not depend on the ring count.
Evaluating $k_f$ at $T_{i+1}$ instead, as 0.4.0 did, is first order in the
ring count and biased low, because the conductivity of UO2 falls with
temperature. The cladding conductivity is still taken at the outer surface.

The volume-average pellet temperature integrates on $r^2$, the pellet volume
element being proportional to $\mathrm{d}(r^2)$:

$$ \bar T = \frac{1}{R^2}\sum_{i=0}^{N-1}
   \frac{T_i + T_{i+1}}{2}\left(r_{i+1}^2 - r_i^2\right) $$

That choice of variable makes the sum exact for a profile linear in $r^2$,
which is what constant conductivity gives.

The steady pin and the steady coolant are not iterated against each other. The
enthalpy rise of §12a does not depend on the pin temperatures, so one pass up
the channel fixes $T_b$ and one conduction march follows it. The transient
does iterate, because there the coolant receives the heat leaving the cladding
rather than the fission power (§13).

### 12c.1 The Doppler temperature

Cross sections are interpolated on one effective fuel temperature (FR-TH-4), a
weighted mean of the pellet surface and centreline:

$$ T_D = w\,T_N + (1 - w)\,T_0 $$

The default $w = 0.7$ is the usual 0.7 surface, 0.3 centre convention, which
weights the surface above the volume average because resonance absorption is
concentrated near the pellet rim. $w = 1/2$ is the volume average exactly for
a parabolic profile: both are $T_N + q'''R^2 / 8k_f$.

---

## 12d. Steady coupling by Picard iteration

The coupled steady state (FR-TH-7, FR-MODE-6) is a fixed point of the
neutronics solve against the thermal solve, found by Picard iteration on the
node power. Write $P_i$ for the power of node $i$ in W and $n$ for the number
of nodes. $P^{(0)}$ is the power of a solve on the library as it stands when
the loop starts, and iteration $m \to m+1$ is

1. the thermal solver takes $P^{(m)}$ as its heat source and is advanced to
   its own steady state, returning the fields of §12a to §12c.1;
2. those fields are written into the cross sections;
3. the neutronics problem is re-solved on the new library, giving the relative
   power density $p$ of §8, which becomes a power in watts by volume
   weighting,

$$ \tilde P_i = Q\,\frac{p_i V_i}{\sum_j p_j V_j}, \qquad
   Q = P_\text{full}\,\frac{\text{percent}}{100} $$

4. and the power carried into the next iteration is under-relaxed,

$$ P^{(m+1)} = P^{(m)} + \omega\left(\tilde P - P^{(m)}\right), \qquad
   \omega \in (0, 1] $$

The renormalisation in step 3 means the power handed back always sums to the
requested thermal power whatever the eigenvalue is, so the loop finds the
thermal state of a core held at that power rather than a critical state.
$\omega = 1$ passes the new power straight through. The physical loop has
negative gain — more power raises the fuel temperature, which lowers
reactivity and the power again — so it is stable unrelaxed on a lightly
coupled core, and $\omega < 1$ trades iterations for stability once the
reactivity change per watt is large enough for the unrelaxed map to overshoot.

The convergence test is on the power before relaxation,

$$ \varepsilon^{(m)} =
   \frac{\max_i \left| \tilde P_i - P^{(m)}_i \right|}
        {\frac{1}{n}\sum_i \left| P^{(m)}_i \right|} $$

with the loop stopping at $\varepsilon^{(m)}$ below a tolerance, default
$10^{-5}$. Normalising by the mean of the field rather than node by node keeps
a node carrying almost no power from dominating the criterion, for the same
reason the outer iteration normalises its fission source before comparing it
(FR-SOL-6). Comparing $\tilde P$ with $P^{(m)}$ rather than with $P^{(m+1)}$
keeps the test independent of $\omega$, so a heavily under-relaxed loop cannot
mistake a small step for convergence. Exhausting the iteration cap raises
rather than returning the unconverged state.

---

## 13. Transient pin conduction

`PinConduction.step` advances the radial heat equation by one backward Euler
step. The pellet keeps the ring mesh of the steady model of §12c, with radii
$r_0 = 0 < r_1 < \dots < r_N = R$, and each ring stores heat at its mean
boundary temperature $\bar T_i = (T_i + T_{i+1})/2$. Over a step $\Delta t$
the effective source in ring $i$ is uniform:

$$ s_i = q''' - \rho_f c_{p,f}\,\frac{\bar T_i - \bar T_i^{\,n}}{\Delta t} $$

With a uniform source and an inflow $Q_i = \sum_{m<i} s_m \pi (r_{m+1}^2 -
r_m^2)$ per unit length at its inner radius, conduction across the ring
integrates exactly:

$$ T_i - T_{i+1} = \frac{s_i (r_{i+1}^2 - r_i^2)}{4k_i} +
   \frac{Q_i - s_i \pi r_i^2}{2\pi k_i}\ln\frac{r_{i+1}}{r_i} $$

In steady state $s_i = q'''$, the logarithmic term vanishes, and the march of
the steady model is recovered exactly; an infinite step lands on it.

The gap stores nothing. The cladding is one lumped heat capacity at the mean
of its two surfaces, so the heat reaching the coolant is

$$ Q_c = Q_N - \rho_c c_{p,c} A_c \frac{\bar T_c - \bar T_c^{\,n}}{\Delta t} $$

and the cladding drop uses the mean of the heat entering and leaving it,
$(Q_N + Q_c)\ln(r_{co}/r_{ci}) / (4\pi k_c)$. The film carries $Q_c$.

The pellet conductivity is the integral mean over each ring, as in the steady
model, the cladding conductivity is taken at its outer surface, and heat
capacities at the ring mean. All are iterated with the
temperatures until the change falls below $10^{-9}$ K. At constant properties
the step conserves the discrete stored energy
$\sum_i \rho_f c_{p,f} \pi(r_{i+1}^2 - r_i^2)\bar T_i + \rho_c c_{p,c} A_c \bar T_c$
exactly.

`ChannelModel.advance` heats the coolant with $Q_c$ per unit pin length, plus
the directly deposited fraction of the fission power, and stores heat in the
coolant itself. At constant mass flow $\dot m$ the node average enthalpy
$\bar h$ of a node holding a mass $M = \rho^n A\,\Delta z$ of coolant obeys

$$ M \frac{\bar h - \bar h^{\,n}}{\Delta t} + \dot m\,(h_{out} - h_{in}) = Q $$

With $\bar h = (h_{in} + h_{out})/2$, as in steady state (§12a), this gives
each node's enthalpy from the one below:

$$ \bar h - h_{in} = \frac{Q + (M/\Delta t)(\bar h^{\,n} - h_{in})}
   {2\dot m + M/\Delta t} $$

An infinite step is the steady channel exactly. Mass is not conserved between
nodes when the density changes, since the flow is held constant along the
channel. The density is the one at the start of the step. A sharp front
overshoots by a few percent of the rise when the coolant crosses much less than
a node per step. The film couples the pin and the coolant, and the two are
iterated until the coolant temperature changes by less than $10^{-9}$ K.

Checked against the exact front that leaves the inlet when a uniform channel is
heated uniformly. The mean error falls by half each time the step and the mesh
are halved.

The storage matters in a fast ejection. Without it, directly deposited heat
thins the coolant along the whole channel at once, and the NEACRP zero power
bursts turn over early at about half their published peak. See
`benchmarks/studies.md`.

---

## 14. Transient with feedback

`CoupledTransient.step` advances one step $t_n \to t_{n+1}$ in three parts:

1. The neutronic step of §10, on the cross sections the thermal state at
   $t_n$ implies.
2. The node power at $t_{n+1}$, $P_i = s\sum_g \kappa\Sigma_{f,g}\phi_g V_i$,
   handed to the thermal solver, which advances to $t_{n+1}$. The scale $s$
   is fixed at the start, so the initial state carries `total_power`.
3. The thermal state at $t_{n+1}$ written into the library through
   `apply_state`, ready for the next step.

The feedback is lagged by one step, so the scheme is first order in
$\Delta t$ whatever $\theta$ is. Iterating the three parts within a step
would remove the lag, but the neutronic step advances the precursors in
place and has no way back.

Verified on a prompt-supercritical insertion of $1.2\beta$ in a
leakage-free box with an adiabatic fuel lump and square-root Doppler
feedback, which is point kinetics with feedback exactly. Against an RK4
integration of the three ODEs, the peak power error is 3.0%, 1.5% and 0.75%
at 4, 2 and 1 ms, and the final temperature error 3.0, 1.5 and 0.76 K.

---

## 15. Control rod cusping

A bank's tip height $z_t$ is continuous, but a composition belongs to a whole
node. On an axial mesh with plane edges $z_k$, the tip falls inside the one
plane with $z_k < z_t < z_{k+1}$, which leaves that node part rodded and part
not. Rods enter from the top, so the rodded share of the node is

$$ \alpha = \frac{z_{k+1} - z_t}{z_{k+1} - z_k} $$

Nodes wholly above the tip take the bank's rodded composition and nodes wholly
below keep their unrodded one.

Without a correction the partial node is rounded to whichever state covers its
centre, which makes $k_\text{eff}$ a staircase in rod position: on a ten-plane
test core the largest single step is about 1561 pcm.

### 15.1 The homogenised mixture

With a spare composition reserved for it, the partial node instead carries a
mixture of the unrodded composition $a$ and the rodded composition $b$,
rewritten whenever the bank moves. Per group $g$ the weights are flux-volume
weights,

$$ w^\text{un}_g = \frac{(1 - \alpha)\,\phi^\text{un}_g}
     {(1 - \alpha)\,\phi^\text{un}_g + \alpha\,\phi^\text{rod}_g},
   \qquad w^\text{rod}_g = 1 - w^\text{un}_g $$

and each field is mixed on them,

$$ x_g = w^\text{un}_g\,a_{x,g} + w^\text{rod}_g\,b_{x,g}, \qquad
   x \in \left\{ D,\ \Sigma_a,\ \nu\Sigma_f,\ \kappa\Sigma_f,\ 1/v \right\} $$

A scattering matrix is mixed by row, that is, on the weight of the group the
transfer leaves, $\Sigma_{s,g\to g'} = w^\text{un}_g\,a_{s,g\to g'} +
w^\text{rod}_g\,b_{s,g\to g'}$. Where the two halves carry the same flux the
weights collapse to the volumes $1 - \alpha$ and $\alpha$, and that flat-flux
limit is what is written when no flux is in hand yet.

The fission spectrum is not a flux-weighted quantity but a spectrum of the
fission source, so it follows the source each half makes:

$$ \chi_g = \frac{S^\text{un}\,a_{\chi,g} + S^\text{rod}\,b_{\chi,g}}
                 {S^\text{un} + S^\text{rod}}, \qquad
   S^\text{un} = \sum_g w^\text{un}_g\,a_{\nu\Sigma_f,g}, \quad
   S^\text{rod} = \sum_g w^\text{rod}_g\,b_{\nu\Sigma_f,g} $$

falling back to the field mix above where neither half fissions.

### 15.2 The flux in the two halves

The weights need a flux per half node and the coarse mesh carries one average
per node, so each half is represented by the average of the tip node and the
neighbour on its own side:

$$ \phi^\text{un}_g =
     \tfrac{1}{2}\left(\bar\phi_{g,k-1} + \bar\phi_{g,k}\right), \qquad
   \phi^\text{rod}_g =
     \tfrac{1}{2}\left(\bar\phi_{g,k} + \bar\phi_{g,k+1}\right) $$

Every column of a bank shares one tip height and one axial mesh, so all of its
partial nodes with the same unrodded composition share one mixture, and the
two fluxes above are averaged over those columns. A column is left out of that
average where the node below or above the tip plane lies outside the core, and
at the bottom or top of the mesh the missing neighbour is replaced by the tip
node itself.

### 15.3 The iteration

The weights depend on the flux and the flux on the weights, so the correction
iterates static solves: solve, re-weight, re-finalise the library, solve again,
stopping when the largest relative change in a mixed absorption cross section
falls below a tolerance (default $10^{-6}$) or after a cap on sweeps
(default 8).

Volume weighting alone is biased, because the flux is depressed on the rodded
side and volume weighting therefore over-counts the rodded absorption and puts
$k_\text{eff}$ low. Measured against a 0.5 cm reference mesh on which the tip
always falls on a plane boundary, the ten-plane core above carries a $-103$ pcm
mean bias and up to 259 pcm of error volume-weighted, against $-13$ pcm and
55 pcm flux-weighted. The latter is the size of the coarse mesh's own
discretisation error: at tip positions that do land on a plane boundary, and
which cusping does not touch, this core is already 11 to 42 pcm from the
reference. The full comparison is in the
[user guide](user-guide.md#partial-insertion-and-the-cusping-correction).

A transient cannot run this iteration, because a static solve would discard the
time-dependent flux and the precursors with it. It re-weights with the previous
step's flux instead, which lags the correction by one step rather than dropping
it.

---

## References

The formulations above follow the standard nodal literature:

- Smith, K.S., *Assembly homogenization techniques for light water reactor
  analysis* — discontinuity factors and the two-node problem.
- Lawrence, R.D., *Progress in nodal methods for the solution of the neutron
  diffusion and transport equations* — transverse integration and the
  polynomial and analytic kernels.
- Downar, T. et al., PARCS theory manual — the nonlinear coupling coefficient
  and its clamping.
- Imron, M., *Development and verification of open reactor simulator ADPRES*
  (KOMODO) — the SANM formulation used as the default kernel.
- Stamm'ler, R. and Abbate, M., *Methods of Steady-State Reactor Physics in
  Nuclear Design* — the B1 correction factor.

The water properties follow:

- IAPWS R7-97(2012), *Revised Release on the IAPWS Industrial Formulation 1997
  for the Thermodynamic Properties of Water and Steam*, International
  Association for the Properties of Water and Steam, Lucerne, August 2007.
  Coefficients from Tables 2, 10, 11 and 34; verification values from
  Tables 5, 7, 15, 35 and 36.
