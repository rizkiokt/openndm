//! \file solver.h
//! Outer eigenvalue iteration and the top level solve entry points.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "openndm/cmfd.h"
#include "openndm/geometry.h"
#include "openndm/precursors.h"
#include "openndm/settings.h"
#include "openndm/xslib.h"

namespace openndm {

//! Everything a completed solve produces (FR-OUT-3).
struct Result {
  double k_eff = 0.0;  //!< zero from a fixed-source solve, which has none
  //! Scalar flux, node*G + g.
  std::vector<double> flux;
  //! Relative node power density, normalised to a volume-weighted mean of
  //! one over the nodes that produce power, which is the core average
  //! peaking factors are quoted against. Dimensionless.
  std::vector<double> power;
  //! One entry per outer iteration taken, in order.
  std::vector<IterationRecord> history;
  bool converged = false;        //!< false when the outer budget ran out
  int outer_iterations = 0;      //!< outers taken
  double runtime_seconds = 0.0;  //!< wall clock time of the solve [s]
  std::string kernel;            //!< Kernel::name() of the kernel that ran
};

//! One completed time step (FR-KIN-6).
struct TransientRecord {
  double time = 0.0;  //!< time at the end of the step [s]
  double dt = 0.0;    //!< length of the step [s]
  //! Total fission power, in the units of the library's kappa-fission. Not
  //! renormalised, because the whole point of a transient is that it moves.
  double total_power = 0.0;
  //! Largest single node power, in the same units as \c total_power.
  double peak_power = 0.0;
  //! Iterations over the implicit fission source within this step.
  int iterations = 0;
  int inner_iterations = 0;  //!< BiCGSTAB iterations summed over the step
  bool converged = false;    //!< true on every record step() returns
};

//! Drives the nonlinear nodal iteration to a converged eigenvalue.
//!
//! The object owns the CMFD system, so a caller can perturb the model and call
//! solve() again to warm start from the previous solution (FR-OPT-3).
class Solver {
public:
  //! Both references must outlive the solver, which reads them on every
  //! solve rather than copying them.
  //!
  //! \throws InputError if the library is not finalized.
  Solver(const Geometry& geom, const XSLibrary& xs);
  ~Solver();

  //! Forward or adjoint static eigenvalue (FR-MODE-1, FR-MODE-2).
  //!
  //! An adjoint run reuses the nonlinear coupling a forward solve converged,
  //! so a cold adjoint request runs the forward problem first.
  //!
  //! Ends any transient in progress, since it overwrites the flux and the
  //! eigenvalue the transient was advancing. A later step() then reports that
  //! no transient is running rather than quietly continuing from a static
  //! solution.
  Result solve(const Settings& settings);

  //! Fixed external source, node*G + g (FR-MODE-3).
  Result solve_fixed_source(
      const std::vector<double>& source, const Settings& settings);

  //! Begin a transient from the retained static solution (FR-KIN-1).
  //!
  //! The static eigenvalue is generally not one, so the fission source is
  //! divided by it for the whole transient. That is the standard criticality
  //! normalisation and it is what makes a null transient actually null:
  //! without it a reactor at k = 1.03 would ramp from the first step and the
  //! ramp would look like physics.
  //!
  //! Precursors start at the equilibrium of the initial fission source.
  //! Starting them at zero instead produces a prompt drop that is entirely
  //! an artefact.
  //!
  //! The initial time derivative is evaluated rather than assumed to be
  //! zero. It is zero analytically at a converged critical steady state, so
  //! computing it turns any inconsistency between the static operator and
  //! the transient one into a visible null-transient drift rather than a
  //! silent bias.
  //!
  //! \throws InputError without a converged static solution, or if the
  //!         library carries no delayed data or no inverse velocities.
  void start_transient(const Settings& settings);

  //! Advance one step of \c dt seconds (FR-KIN-2).
  //!
  //! Cross sections and geometry may be changed between steps; the operator
  //! is reassembled here, and a change made just before this call belongs to
  //! the interval this step covers. The explicit half of the theta scheme
  //! therefore takes the flux and precursors the previous step ended with,
  //! but the cross sections this step runs with -- not the ones the previous
  //! step ended with. See docs/theory.md section 10 for why the other
  //! reading costs an order.
  //!
  //! \throws InputError without a transient in progress, or on a step length
  //!         or \c theta out of range.
  //! \throws ConvergenceError if the step does not meet \c step_tolerance
  //!         within \c max_step_iterations. The flux, precursors, Dhat and
  //!         time stay at the start of the step, so it can be retried.
  TransientRecord step(double dt, const Settings& settings);

  //! Precursor concentrations, node*n_precursors + d.
  const std::vector<double>& precursors() const;
  //! Precursor groups of the transient in progress, zero before one starts.
  int n_precursors() const;
  //! Time reached by the transient in progress [s].
  double transient_time() const { return time_; }

  //! Discard the retained flux and coupling coefficients so the next solve
  //! starts cold.
  //!
  //! Call this after mutating the library or the geometry in place, as a
  //! boron search does. The cached per-node cross sections are refreshed
  //! before the coupling is rebuilt, because the coupling is derived from
  //! them.
  //!
  //! Throws while a transient is in progress: the retained flux is that
  //! transient's state rather than a cache, so discarding it would leave the
  //! next step with nothing to advance. step() re-reads the cross sections,
  //! the node compositions and the coupling on its own.
  void reset();

  //! Re-read the library and the geometry, keeping the retained flux and
  //! Dhat as the starting point of the next warm-started solve (FR-OPT-3).
  //!
  //! Dtilde is rebuilt from the new diffusion coefficients. Dhat is the
  //! correction converged for the previous model, and the first nodal update
  //! replaces it. A cold solve rebuilds both, so with \c warm_start off the
  //! result is identical to reset().
  //!
  //! An adjoint solution is dropped, because the forward Dhat it was built
  //! on belongs to the old model; the next adjoint solve reruns the forward
  //! problem first.
  //!
  //! Throws while a transient is in progress, as reset() does.
  void refresh();

  //! Access the retained solution, for warm starting or for inspection.
  const std::vector<double>& flux() const { return flux_; }
  //! Eigenvalue of the retained solution.
  double k_eff() const { return k_eff_; }

  //! Net current on every surface for the retained flux, surface*G + g.
  //!
  //! Positive along the surface normal, which runs from the low-side node to
  //! the high-side node. A caller checking the node balance adds \c +J*A to
  //! the low-side node and \c -J*A to the high-side one, which works
  //! unchanged for a boundary surface where only one side exists.
  std::vector<double> surface_currents() const;

  //! Un-normalised fission power per node for the retained flux,
  //! sum_g kappa_f phi V, in the units of the library's kappa-fission.
  //!
  //! \throws InputError if there is no solution yet.
  std::vector<double> node_fission_power() const;

  //! Number of surfaces, so a binding can shape the current array.
  int geometry_surfaces() const { return geom_.n_surfaces(); }

  //! The coarse-mesh system, for a caller that needs the coupling
  //! coefficients or the currents directly.
  CmfdSystem& system() { return cmfd_; }

private:
  //! Throw InputError while a transient is in progress, because the retained
  //! flux is that transient's state rather than a cache.
  void require_no_transient() const;

  //! Scale the retained flux so its volume-averaged total is one.
  //!
  //! An eigenvector has no natural scale, so fixing one makes a flux
  //! comparable between meshes and between runs.
  void normalise_to_unit_mean_flux();

  //! Relative node power density from the retained flux, normalised to a
  //! volume-weighted mean of one over the powered nodes, which is the core
  //! average peaking factors are quoted against (FR-OUT-3).
  void compute_power(std::vector<double>& power) const;

  //! Un-normalised fission power per node, sum_g kappa_f phi V.
  void fission_power(
      const std::vector<double>& flux, std::vector<double>& power) const;

  //! Delayed spectrum of precursor group \c d in \c node, falling back to
  //! the library emission spectrum when none is supplied.
  //!
  //! The fallback makes delayed neutrons born with the prompt spectrum. That
  //! is exact for a one-group problem and an approximation for any other,
  //! which is why FR-XS-3 stores a delayed spectrum at all.
  double chi_delayed(int node, int g, int d) const;
  //! Prompt spectrum, (chi - sum_d beta_d chi_d)/(1 - beta).
  double chi_prompt(int node, int g) const;

  //! Right hand side of the time derivative, (V/v) dphi/dt, for the given
  //! state. Zero at a converged critical steady state, by construction.
  //!
  //! The assembled operator carries leakage, removal and, during a step, the
  //! time term; subtracting the time term leaves the static operator.
  void time_derivative(const std::vector<double>& flux,
      const std::vector<double>& fission_norm,
      const std::vector<double>& delayed_source,
      std::vector<double>& out) const;

  //! Update Dhat for a flux inside a transient.
  //!
  //! The two-node problem is the static one at the initial eigenvalue plus
  //! the net density of everything a transient adds to it, so it keeps the
  //! node balance the coarse mesh solves and vanishes at steady state.
  //!
  //! \param emission spectrum of the implicit fission source, node*G + g.
  //! \param known volume-integrated source that does not depend on the flux
  //!        being solved for, node*G + g.
  void transient_nodal_update(const Kernel& kernel,
      const std::vector<double>& emission, const std::vector<double>& known,
      const Settings& settings);
  //! Bring Dhat and the time derivative at the start of a step onto the cross
  //! sections the step runs with.
  void refresh_explicit_half(const Kernel& kernel, const Settings& settings);
  //! Delayed source and time derivative of the retained flux and precursors.
  void evaluate_derivative(std::vector<double>& delayed_source);

  const Geometry& geom_;
  const XSLibrary& xs_;
  CmfdSystem cmfd_;
  std::vector<double> flux_;
  std::vector<double> fission_source_;
  double k_eff_ = 1.0;
  bool has_solution_ = false;

  std::unique_ptr<PrecursorState> precursors_;
  //! Fission source divided by the static eigenvalue: the criticality
  //! normalisation, held for the whole transient.
  double k_static_ = 1.0;
  double time_ = 0.0;
  bool in_transient_ = false;
  //! Fission source / k_static at the start of the current step.
  std::vector<double> fission_norm_;
  //! (V/v) dphi/dt at the end of the previous step, for the explicit half of
  //! the theta scheme.
  std::vector<double> derivative_;
};

}
