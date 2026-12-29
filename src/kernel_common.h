//! \file kernel_common.h
//! Shared machinery for the transverse-integrated nodal kernels.
//!
//! Both NEM and SANM expand the transverse leakage quadratically over three
//! consecutive nodes and expand the group-coupling source on the same
//! quadratic basis. Only the homogeneous basis functions differ: quartic
//! polynomials for NEM, hyperbolic (or trigonometric) functions for SANM.
//!
//! Every node is mapped to the local coordinate \f$\xi \in [-1/2, 1/2]\f$ and
//! the basis is
//! \f[ P_0 = 1, \quad P_1 = 2\xi, \quad P_2 = 6\xi^2 - \tfrac{1}{2}, \f]
//! all of which except \f$P_0\f$ integrate to zero over the node.

#pragma once

#include <array>
#include <cmath>

namespace openndm::detail {

//! Quadratic transverse leakage fit (FR-SOL-2).
//!
//! Returns the \f$P_1\f$ and \f$P_2\f$ coefficients of the leakage shape in
//! the centre node, chosen so that the polynomial reproduces the node-average
//! leakage of all three nodes.
//!
//! A neighbour width of zero says that neighbour does not exist, which happens
//! on whichever side of a boundary node faces out of the core. There is then
//! no third average to fit, so the quadratic drops to the linear fit through
//! the two averages that do exist and the corresponding \c l_prev or
//! \c l_next is ignored. With neither neighbour the shape is flat, because
//! nothing constrains it. See \c docs/theory.md 3.2.
inline std::array<double, 2> leakage_fit(double l_prev, double l_self,
    double l_next, double h_prev, double h_self, double h_next)
{
  const bool has_prev = h_prev > 0.0;
  const bool has_next = h_next > 0.0;
  if (!has_prev && !has_next) return {0.0, 0.0};
  if (!has_prev) return {(l_next - l_self) / (1.0 + h_next / h_self), 0.0};
  if (!has_next) return {(l_self - l_prev) / (1.0 + h_prev / h_self), 0.0};

  const double a = h_prev / h_self;
  const double b = h_next / h_self;
  const double t = 0.5 + a;
  const double s = 0.5 + b;

  const double A1 = -(1.0 + a);
  const double B1 = (2.0 * t * t * t - 0.5 * t) / a;
  const double A2 = (1.0 + b);
  const double B2 = (2.0 * s * s * s - 0.5 * s) / b;
  const double r1 = l_prev - l_self;
  const double r2 = l_next - l_self;

  const double det = A1 * B2 - A2 * B1;
  if (std::abs(det) < 1.0e-300) return {0.0, 0.0};
  return {(r1 * B2 - r2 * B1) / det, (A1 * r2 - A2 * r1) / det};
}

//! In-group removal with the group's own fission production moved onto the
//! left-hand side, \f$\Sigma_{r,g} - \chi_g \nu\Sigma_{f,g}/k\f$.
//!
//! Both kernels solve the in-group operator exactly, so the production a
//! group makes from its own flux belongs on the left rather than in the
//! source; see \c docs/theory.md 3.3. The result is negative in a strongly
//! multiplying group, which AnalyticBasis handles by switching to the
//! trigonometric branch.
inline double effective_removal(
    double removal, double chi, double nu_fission, double inv_k)
{
  return removal - chi * nu_fission * inv_k;
}

//! Face values and moments of the SANM flux expansion for one node and group.
//!
//! The flux is written on five functions that all stay finite as
//! \f$\kappa^2 = \Sigma_r h^2 / D\f$ goes through zero:
//! \f[ \phi = \bar\phi\,E + A\,O + s_0 G_0 + s_1 G_1 + s_2 G_2 \f]
//! where \f$s_i\f$ are the scaled source moments. \c E averages to one and
//! the rest to zero, so the node average is \f$\bar\phi\f$ whatever the
//! coefficients. \c O and \c G1 are odd, the others even. A negative
//! \f$\kappa^2\f$, which a strongly multiplying group has, turns the
//! hyperbolic functions trigonometric. See \c docs/theory.md 3.4.
struct AnalyticBasis {
  //! \f$|\kappa^2|\f$ below which the power series are summed instead of the
  //! closed forms, which cancel to two powers of \f$\kappa^2\f$.
  static constexpr double kSeriesLimit = 1.0;

  double k2 = 0.0;            //!< \f$\kappa^2\f$, signed
  double odd_face = 0.0;      //!< O(1/2)
  double odd_dface = 0.0;     //!< O'(1/2)
  double odd_m1 = 0.0;        //!< \f$\int O P_1\f$
  double even_face = 0.0;     //!< E(1/2)
  double even_dface = 0.0;    //!< E'(1/2)
  double even_m2 = 0.0;       //!< \f$\int E P_2\f$
  double flat_face = 0.0;     //!< G0(1/2)
  double flat_dface = -0.5;   //!< G0'(1/2), exact
  double flat_m2 = 0.0;       //!< \f$\int G_0 P_2\f$
  double linear_face = 0.0;   //!< G1(1/2)
  double linear_dface = 0.0;  //!< G1'(1/2)
  double linear_m1 = 0.0;     //!< \f$\int G_1 P_1\f$
  double quad_face = 0.0;     //!< G2(1/2); G2'(1/2) is zero
  double quad_m2 = 0.0;       //!< \f$\int G_2 P_2\f$

  //! Build the basis for a signed \f$\kappa^2\f$, zero included.
  static AnalyticBasis make(double k2)
  {
    return std::abs(k2) < kSeriesLimit ? from_series(k2) : from_functions(k2);
  }

  //! Closed forms, accurate away from \f$\kappa^2 = 0\f$.
  static AnalyticBasis from_functions(double k2)
  {
    const double x = std::sqrt(std::abs(k2));
    const bool hyperbolic = k2 > 0.0;
    const double s = (hyperbolic ? std::sinh(0.5 * x) : std::sin(0.5 * x)) / x;
    const double c = hyperbolic ? std::cosh(0.5 * x) : std::cos(0.5 * x);
    const double average = 2.0 * s;
    AnalyticBasis b;
    b.k2 = k2;
    b.odd_face = s;
    b.odd_dface = c;
    b.odd_m1 = 2.0 * (c - 2.0 * s) / k2;
    b.even_face = c / average;
    b.even_dface = 0.5 * k2;
    b.even_m2 = 1.0 - 12.0 * (c - 2.0 * s) / (k2 * average);
    b.flat_face = (1.0 - b.even_face) / k2;
    b.flat_m2 = -b.even_m2 / k2;
    b.linear_face = (1.0 - 2.0 * s) / k2;
    b.linear_dface = 2.0 * (1.0 - c) / k2;
    b.linear_m1 = (1.0 / 3.0 - 2.0 * b.odd_m1) / k2;
    b.quad_face = (1.0 + 12.0 * b.flat_face) / k2;
    b.quad_m2 = (0.2 + 12.0 * b.flat_m2) / k2;
    return b;
  }

  //! Power series in \f$\kappa^2\f$, accurate near zero on either side.
  static AnalyticBasis from_series(double k2)
  {
    constexpr int kTerms = 12;
    AnalyticBasis b;
    b.k2 = k2;
    double sinh_term = 0.5;
    double cosh_term = 1.0;
    double power = 1.0;
    double s = 0.0;
    double c = 0.0;
    double even_m2 = 0.0;
    double flat_m2 = 0.0;
    double quad_face = 0.0;
    double quad_m2 = 0.0;
    double flat_face = 0.0;
    for (int n = 0; n < kTerms; ++n) {
      const double odd = 2.0 * n + 1.0;
      const double next_cosh = 0.5 * sinh_term / (odd + 1.0);
      const double next_sinh = 0.5 * next_cosh / (odd + 2.0);
      const double moment =
          next_cosh * (odd + 1.0) / ((odd + 2.0) * (odd + 4.0));
      const double after_cosh = 0.5 * next_sinh / (odd + 3.0);
      const double after_sinh = 0.5 * after_cosh / (odd + 4.0);
      const double after_moment =
          after_cosh * (odd + 3.0) / ((odd + 4.0) * (odd + 6.0));
      s += power * sinh_term;
      c += power * cosh_term;
      b.odd_m1 += power * sinh_term / (odd + 2.0);
      b.linear_face -= 2.0 * power * next_sinh;
      b.linear_dface -= 2.0 * power * next_cosh;
      b.linear_m1 -= 2.0 * power * next_sinh / (odd + 4.0);
      even_m2 += power * k2 * moment;
      flat_m2 -= power * moment;
      flat_face += power * (2.0 * next_sinh - next_cosh);
      quad_face +=
          power * (2.0 * next_sinh + 12.0 * (2.0 * after_sinh - after_cosh));
      quad_m2 += power * (0.4 * next_sinh - 12.0 * after_moment);
      sinh_term = next_sinh;
      cosh_term = next_cosh;
      power *= k2;
    }
    const double average = 2.0 * s;
    b.odd_face = s;
    b.odd_dface = c;
    b.even_face = c / average;
    b.even_dface = 0.5 * k2;
    b.even_m2 = even_m2 / average;
    b.flat_face = flat_face / average;
    b.flat_m2 = flat_m2 / average;
    b.quad_face = quad_face / average;
    b.quad_m2 = quad_m2 / average;
    return b;
  }
};

//! In-place Gaussian elimination with partial pivoting for a small dense
//! system. \c a is row-major n*n, \c b is the right-hand side and holds the
//! solution on return. Returns false on a singular matrix.
inline bool solve_dense(double* a, double* b, int n)
{
  for (int col = 0; col < n; ++col) {
    int pivot = col;
    double best = std::abs(a[col * n + col]);
    for (int r = col + 1; r < n; ++r) {
      const double v = std::abs(a[r * n + col]);
      if (v > best) {
        best = v;
        pivot = r;
      }
    }
    if (best < 1.0e-300) return false;
    if (pivot != col) {
      for (int c = 0; c < n; ++c) std::swap(a[col * n + c], a[pivot * n + c]);
      std::swap(b[col], b[pivot]);
    }
    const double inv = 1.0 / a[col * n + col];
    for (int r = col + 1; r < n; ++r) {
      const double factor = a[r * n + col] * inv;
      if (factor == 0.0) continue;
      for (int c = col; c < n; ++c) a[r * n + c] -= factor * a[col * n + c];
      b[r] -= factor * b[col];
    }
  }
  for (int r = n - 1; r >= 0; --r) {
    double s = b[r];
    for (int c = r + 1; c < n; ++c) s -= a[r * n + c] * b[c];
    b[r] = s / a[r * n + r];
  }
  return true;
}

}
