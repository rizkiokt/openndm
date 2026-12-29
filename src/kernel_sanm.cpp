#include <cmath>
#include <memory>
#include <vector>

#include "kernel_common.h"
#include "openndm/kernel.h"
#include "openndm/xslib.h"

namespace openndm {

namespace {

//! Row of the two-node system carrying factor-weighted flux continuity,
//! \f$f_{lo}\phi_{lo}(+1/2) = f_{hi}\phi_{hi}(-1/2)\f$.
constexpr int kFluxContinuity = 0;

//! Row carrying current continuity, with \f$J = -(D/h)\,d\phi/d\xi\f$.
constexpr int kCurrentContinuity = 1;

//! Unknowns of the two-node system: the odd coefficient of each node, which
//! the columns of the system and its solution share.
constexpr int kALo = 0;
constexpr int kAHi = 1;

//! Expansion of one node/group flux on the SANM basis.
//!
//! The node average is built into the basis, which leaves the odd
//! coefficient \c A as the only free parameter per node. \c s0, \c s1 and
//! \c s2 are the source moments scaled by \f$h^2/D\f$.
struct NodeExpansion {
  detail::AnalyticBasis basis;
  double phibar = 0.0;
  double A = 0.0;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  double D_over_h = 0.0;

  //! Projection of the flux onto P1, used as the source moment for the other
  //! groups in the next Gauss-Seidel pass.
  double moment1() const
  {
    return 3.0 * (A * basis.odd_m1 + s1 * basis.linear_m1);
  }
  double moment2() const
  {
    return 5.0 *
           (phibar * basis.even_m2 + s0 * basis.flat_m2 + s2 * basis.quad_m2);
  }

  //! Flux at xi = sign/2 with \c A set to zero.
  double known_face_flux(double sign) const
  {
    return phibar * basis.even_face + s0 * basis.flat_face +
           sign * s1 * basis.linear_face + s2 * basis.quad_face;
  }
  //! d(phi)/d(xi) at xi = sign/2 with \c A set to zero.
  double known_face_derivative(double sign) const
  {
    return sign * (phibar * basis.even_dface + s0 * basis.flat_dface) +
           s1 * basis.linear_dface;
  }
  //! d(phi)/d(xi) at xi = sign/2.
  double face_derivative(double sign) const
  {
    return A * basis.odd_dface + known_face_derivative(sign);
  }
};

//! Semi-analytic nodal method (FR-SOL-3), the default kernel.
//!
//! The transverse leakage and any external source are expanded on the same
//! quadratic basis, and the one free coefficient left per node is closed by
//! discontinuity-factor weighted flux continuity and by current continuity at
//! the shared interface, a 2x2 solve per surface and group. See
//! \c docs/theory.md 3.4.
class SanmKernel : public Kernel {
public:
  const char* name() const override { return "sanm"; }

  void solve(const TwoNodeProblem& p, const XSLibrary& xs,
      const std::vector<int>& composition, int G, int sweeps,
      double* current) const override
  {
    const Composition& cl =
        xs.composition(composition[static_cast<std::size_t>(p.node_lo)]);
    const Composition& cr =
        xs.composition(composition[static_cast<std::size_t>(p.node_hi)]);
    const double inv_k = 1.0 / p.k_eff;

    std::vector<NodeExpansion> ex(static_cast<std::size_t>(2 * G));
    std::vector<double> l1(static_cast<std::size_t>(2 * G));
    std::vector<double> l2(static_cast<std::size_t>(2 * G));
    std::vector<double> l0(static_cast<std::size_t>(2 * G));
    std::vector<double> q_ext0(static_cast<std::size_t>(2 * G), 0.0);
    std::vector<double> q_ext1(static_cast<std::size_t>(2 * G), 0.0);
    std::vector<double> q_ext2(static_cast<std::size_t>(2 * G), 0.0);

    for (int side = 0; side < 2; ++side) {
      const Composition& c = side == 0 ? cl : cr;
      const double h = side == 0 ? p.h_lo : p.h_hi;
      const double* tl = side == 0 ? p.tl_lo : p.tl_hi;
      const double h_prev = side == 0 ? p.h_lo_prev : p.h_lo;
      const double h_next = side == 0 ? p.h_hi : p.h_hi_next;
      for (int g = 0; g < G; ++g) {
        const std::size_t e = static_cast<std::size_t>(side) * G + g;
        const std::size_t gg = static_cast<std::size_t>(g);
        const double D = c.D[gg];
        const double sr = detail::effective_removal(
            c.removal[gg], c.chi[gg], c.nu_fission[gg], inv_k);
        ex[e].basis = detail::AnalyticBasis::make(sr * h * h / D);
        ex[e].D_over_h = D / h;
        ex[e].phibar = (side == 0 ? p.flux_lo : p.flux_hi)[gg];
        const auto fit =
            detail::leakage_fit(tl[gg], tl[static_cast<std::size_t>(G) + gg],
                tl[static_cast<std::size_t>(2 * G) + gg], h_prev, h, h_next);
        l0[e] = tl[static_cast<std::size_t>(G) + gg];
        l1[e] = fit[0];
        l2[e] = fit[1];
        const double* sq = side == 0 ? p.src_lo : p.src_hi;
        if (sq) {
          const auto sfit =
              detail::leakage_fit(sq[gg], sq[static_cast<std::size_t>(G) + gg],
                  sq[static_cast<std::size_t>(2 * G) + gg], h_prev, h, h_next);
          q_ext0[e] = sq[static_cast<std::size_t>(G) + gg];
          q_ext1[e] = sfit[0];
          q_ext2[e] = sfit[1];
        }
      }
    }

    const int n_sweeps = sweeps > 0 ? sweeps : 1;
    for (int sweep = 0; sweep < n_sweeps; ++sweep) {
      for (int g = 0; g < G; ++g) {
        for (int side = 0; side < 2; ++side) {
          const Composition& c = side == 0 ? cl : cr;
          const double h = side == 0 ? p.h_lo : p.h_hi;
          const std::size_t e = static_cast<std::size_t>(side) * G + g;
          const std::size_t gg = static_cast<std::size_t>(g);
          double q0 = q_ext0[e] - l0[e];
          double q1 = q_ext1[e] - l1[e];
          double q2 = q_ext2[e] - l2[e];
          for (int gp = 0; gp < G; ++gp) {
            if (gp == g) continue;
            const std::size_t ep = static_cast<std::size_t>(side) * G + gp;
            const double coeff =
                c.scatter[static_cast<std::size_t>(gp) * G + g] +
                c.chi[gg] * c.nu_fission[static_cast<std::size_t>(gp)] * inv_k;
            q0 += coeff * ex[ep].phibar;
            q1 += coeff * ex[ep].moment1();
            q2 += coeff * ex[ep].moment2();
          }
          const double scale = h * h / c.D[gg];
          ex[e].s0 = scale * q0;
          ex[e].s1 = scale * q1;
          ex[e].s2 = scale * q2;
        }

        NodeExpansion& L = ex[static_cast<std::size_t>(g)];
        NodeExpansion& R = ex[static_cast<std::size_t>(G) + g];
        const double fL = p.adf_lo[static_cast<std::size_t>(g)];
        const double fR = p.adf_hi[static_cast<std::size_t>(g)];

        double a[4];
        double rhs[2];
        a[2 * kFluxContinuity + kALo] = fL * L.basis.odd_face;
        a[2 * kFluxContinuity + kAHi] = fR * R.basis.odd_face;
        rhs[kFluxContinuity] =
            fR * R.known_face_flux(-1.0) - fL * L.known_face_flux(1.0);
        a[2 * kCurrentContinuity + kALo] = L.D_over_h * L.basis.odd_dface;
        a[2 * kCurrentContinuity + kAHi] = -R.D_over_h * R.basis.odd_dface;
        rhs[kCurrentContinuity] = R.D_over_h * R.known_face_derivative(-1.0) -
                                  L.D_over_h * L.known_face_derivative(1.0);

        if (detail::solve_dense(a, rhs, 2)) {
          L.A = rhs[kALo];
          R.A = rhs[kAHi];
        } else {
          L.A = 0.0;
          R.A = 0.0;
        }
      }
    }

    for (int g = 0; g < G; ++g) {
      const NodeExpansion& L = ex[static_cast<std::size_t>(g)];
      current[g] = -L.D_over_h * L.face_derivative(1.0);
    }
  }

  bool has_boundary_problem() const override { return true; }

  void solve_boundary(const OneNodeProblem& p, const XSLibrary& xs,
      const std::vector<int>& composition, int G, int sweeps,
      double* current) const override
  {
    const Composition& c =
        xs.composition(composition[static_cast<std::size_t>(p.node)]);
    const double inv_k = 1.0 / p.k_eff;
    const double s = p.outward;

    std::vector<NodeExpansion> ex(static_cast<std::size_t>(G));
    std::vector<double> l1(static_cast<std::size_t>(G));
    std::vector<double> l2(static_cast<std::size_t>(G));
    std::vector<double> l0(static_cast<std::size_t>(G));
    std::vector<double> q_ext0(static_cast<std::size_t>(G), 0.0);
    std::vector<double> q_ext1(static_cast<std::size_t>(G), 0.0);
    std::vector<double> q_ext2(static_cast<std::size_t>(G), 0.0);

    for (int g = 0; g < G; ++g) {
      const std::size_t e = static_cast<std::size_t>(g);
      const double D = c.D[e];
      const double sr = detail::effective_removal(
          c.removal[e], c.chi[e], c.nu_fission[e], inv_k);
      ex[e].basis = detail::AnalyticBasis::make(sr * p.h * p.h / D);
      ex[e].D_over_h = D / p.h;
      ex[e].phibar = p.flux[e];
      const auto fit = detail::leakage_fit(p.tl[e],
          p.tl[static_cast<std::size_t>(G) + e],
          p.tl[static_cast<std::size_t>(2 * G) + e], p.h_prev, p.h, p.h_next);
      l0[e] = p.tl[static_cast<std::size_t>(G) + e];
      l1[e] = fit[0];
      l2[e] = fit[1];
      if (p.src) {
        const auto sfit = detail::leakage_fit(p.src[e],
            p.src[static_cast<std::size_t>(G) + e],
            p.src[static_cast<std::size_t>(2 * G) + e], p.h_prev, p.h,
            p.h_next);
        q_ext0[e] = p.src[static_cast<std::size_t>(G) + e];
        q_ext1[e] = sfit[0];
        q_ext2[e] = sfit[1];
      }
    }

    const int n_sweeps = sweeps > 0 ? sweeps : 1;
    for (int sweep = 0; sweep < n_sweeps; ++sweep) {
      for (int g = 0; g < G; ++g) {
        const std::size_t e = static_cast<std::size_t>(g);
        double q0 = q_ext0[e] - l0[e];
        double q1 = q_ext1[e] - l1[e];
        double q2 = q_ext2[e] - l2[e];
        for (int gp = 0; gp < G; ++gp) {
          if (gp == g) continue;
          const std::size_t ep = static_cast<std::size_t>(gp);
          const double coeff =
              c.scatter[ep * G + e] + c.chi[e] * c.nu_fission[ep] * inv_k;
          q0 += coeff * ex[ep].phibar;
          q1 += coeff * ex[ep].moment1();
          q2 += coeff * ex[ep].moment2();
        }
        const double scale = p.h * p.h / c.D[e];
        ex[e].s0 = scale * q0;
        ex[e].s1 = scale * q1;
        ex[e].s2 = scale * q2;

        NodeExpansion& N = ex[e];
        N.A = odd_coefficient(
            N, p.gamma[e], s, N.known_face_flux(s), N.known_face_derivative(s));
      }
    }

    for (int g = 0; g < G; ++g) {
      const NodeExpansion& N = ex[static_cast<std::size_t>(g)];
      current[g] = -N.D_over_h * N.face_derivative(s);
    }
  }

private:
  //! The one free coefficient, set by the boundary condition alone.
  //!
  //! \f$J_{out} = \gamma\,\phi_{face}\f$ with the face at
  //! \f$\xi = s/2\f$ is one linear equation in \c A. An infinite gamma is
  //! a zero flux face, where it degenerates to \f$\phi_{face} = 0\f$ and
  //! the diffusion coefficient drops out.
  static double odd_coefficient(const NodeExpansion& n, double gamma, double s,
      double known_flux, double known_dphi)
  {
    if (std::isinf(gamma)) {
      if (std::abs(n.basis.odd_face) < 1.0e-300) return 0.0;
      return -s * known_flux / n.basis.odd_face;
    }
    const double denom =
        n.D_over_h * n.basis.odd_dface + gamma * n.basis.odd_face;
    if (std::abs(denom) < 1.0e-300) return 0.0;
    return -s * (gamma * known_flux + s * n.D_over_h * known_dphi) / denom;
  }
};

}

std::unique_ptr<Kernel> make_sanm_kernel()
{
  return std::make_unique<SanmKernel>();
}

}
