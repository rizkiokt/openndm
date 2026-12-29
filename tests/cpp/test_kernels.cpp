#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>

#include "kernel_common.h"

using namespace openndm::detail;
using Catch::Approx;

namespace {

//! Average of the quadratic leakage fit over the neighbour node, which is what
//! the fit is constructed to reproduce.
//!
//! The integral of l_self + l1*P1 + l2*P2 over [lo, hi], divided by the width.
double neighbour_average(
    double l_self, double l1, double l2, double lo, double hi)
{
  const auto antiderivative = [&](double x) {
    return l_self * x + l1 * x * x + l2 * (2.0 * x * x * x - 0.5 * x);
  };
  return (antiderivative(hi) - antiderivative(lo)) / (hi - lo);
}

//! Composite Simpson average of f over the unit node [-1/2, 1/2].
//!
//! Enough intervals that the quadrature error sits well inside the default
//! Approx tolerance the analytic basis is compared against.
template<typename F>
double node_average(F f)
{
  const int n_intervals = 20000;
  const double h = 1.0 / n_intervals;
  double total = f(-0.5) + f(0.5);
  for (int i = 1; i < n_intervals; ++i) {
    const double x = -0.5 + i * h;
    total += (i % 2 == 0 ? 2.0 : 4.0) * f(x);
  }
  return total * h / 3.0;
}

}

TEST_CASE(
    "the transverse leakage fit reproduces all three averages", "[kernel]")
{
  SECTION("uniform mesh")
  {
    const double prev = 3.0, self = 5.0, next = 4.0;
    const auto fit = leakage_fit(prev, self, next, 20.0, 20.0, 20.0);
    REQUIRE(
        neighbour_average(self, fit[0], fit[1], -1.5, -0.5) == Approx(prev));
    REQUIRE(neighbour_average(self, fit[0], fit[1], 0.5, 1.5) == Approx(next));
    REQUIRE(neighbour_average(self, fit[0], fit[1], -0.5, 0.5) == Approx(self));
  }
  SECTION("non-uniform mesh")
  {
    const double prev = -2.0, self = 1.0, next = 7.0;
    const double h_prev = 10.0, h_self = 20.0, h_next = 40.0;
    const auto fit = leakage_fit(prev, self, next, h_prev, h_self, h_next);
    const double a = h_prev / h_self;
    const double b = h_next / h_self;
    REQUIRE(neighbour_average(self, fit[0], fit[1], -0.5 - a, -0.5) ==
            Approx(prev));
    REQUIRE(
        neighbour_average(self, fit[0], fit[1], 0.5, 0.5 + b) == Approx(next));
  }
}

TEST_CASE("a flat leakage produces a flat fit", "[kernel]")
{
  const auto fit = leakage_fit(2.0, 2.0, 2.0, 20.0, 20.0, 20.0);
  REQUIRE(fit[0] == Approx(0.0).margin(1e-14));
  REQUIRE(fit[1] == Approx(0.0).margin(1e-14));
}

namespace {

//! Quadrature reference for the basis, from the defining functions.
struct BasisReference {
  double k2;
  double average;

  explicit BasisReference(double k2_in)
      : k2(k2_in),
        average(1.0)
  {
    average = node_average([this](double x) { return cosine(x); });
  }

  double cosine(double x) const
  {
    const double k = std::sqrt(std::abs(k2));
    return k2 > 0.0 ? std::cosh(k * x) : std::cos(k * x);
  }
  double odd(double x) const
  {
    const double k = std::sqrt(std::abs(k2));
    return (k2 > 0.0 ? std::sinh(k * x) : std::sin(k * x)) / k;
  }
  double even(double x) const { return cosine(x) / average; }
  double flat(double x) const { return (1.0 - even(x)) / k2; }
  double linear(double x) const { return (2.0 * x - 2.0 * odd(x)) / k2; }
  double quadratic(double x) const
  {
    return (6.0 * x * x - 0.5 + 12.0 * flat(x)) / k2;
  }
};

double p1(double x)
{
  return 2.0 * x;
}

double p2(double x)
{
  return 6.0 * x * x - 0.5;
}

}

TEST_CASE("the analytic basis agrees with direct quadrature", "[kernel]")
{
  for (const double k2 : {6.0, 0.7, -0.7, -3.0}) {
    CAPTURE(k2);
    const auto basis = AnalyticBasis::make(k2);
    const BasisReference ref(k2);
    REQUIRE(basis.odd_face == Approx(ref.odd(0.5)));
    REQUIRE(basis.even_face == Approx(ref.even(0.5)));
    REQUIRE(basis.flat_face == Approx(ref.flat(0.5)));
    REQUIRE(basis.linear_face == Approx(ref.linear(0.5)));
    REQUIRE(basis.quad_face == Approx(ref.quadratic(0.5)));
    REQUIRE(basis.odd_m1 ==
            Approx(node_average([&](double x) { return ref.odd(x) * p1(x); })));
    REQUIRE(basis.even_m2 == Approx(node_average([&](double x) {
      return ref.even(x) * p2(x);
    })));
    REQUIRE(basis.flat_m2 == Approx(node_average([&](double x) {
      return ref.flat(x) * p2(x);
    })));
    REQUIRE(basis.linear_m1 == Approx(node_average([&](double x) {
      return ref.linear(x) * p1(x);
    })));
    REQUIRE(basis.quad_m2 == Approx(node_average([&](double x) {
      return ref.quadratic(x) * p2(x);
    })));
  }
}

TEST_CASE("the series and the closed forms agree where they meet", "[kernel]")
{
  for (const double k2 : {1.0, -1.0}) {
    CAPTURE(k2);
    const auto a = AnalyticBasis::from_series(k2);
    const auto b = AnalyticBasis::from_functions(k2);
    REQUIRE(a.odd_face == Approx(b.odd_face).epsilon(1e-12));
    REQUIRE(a.odd_dface == Approx(b.odd_dface).epsilon(1e-12));
    REQUIRE(a.odd_m1 == Approx(b.odd_m1).epsilon(1e-12));
    REQUIRE(a.even_face == Approx(b.even_face).epsilon(1e-12));
    REQUIRE(a.even_m2 == Approx(b.even_m2).epsilon(1e-12));
    REQUIRE(a.flat_face == Approx(b.flat_face).epsilon(1e-12));
    REQUIRE(a.flat_m2 == Approx(b.flat_m2).epsilon(1e-12));
    REQUIRE(a.linear_face == Approx(b.linear_face).epsilon(1e-12));
    REQUIRE(a.linear_dface == Approx(b.linear_dface).epsilon(1e-12));
    REQUIRE(a.linear_m1 == Approx(b.linear_m1).epsilon(1e-11));
    REQUIRE(a.quad_face == Approx(b.quad_face).epsilon(1e-11));
    REQUIRE(a.quad_m2 == Approx(b.quad_m2).epsilon(1e-10));
  }
}

TEST_CASE(
    "the analytic basis keeps its precision as kappa vanishes", "[kernel]")
{
  for (const double k2 : {0.0, 1e-12, 1e-8, 1e-4, -1e-8, -1e-4}) {
    CAPTURE(k2);
    const auto basis = AnalyticBasis::make(k2);
    REQUIRE(basis.flat_face == Approx(-1.0 / 12.0 + k2 / 720.0).epsilon(1e-9));
    REQUIRE(basis.flat_m2 == Approx(-1.0 / 60.0 + k2 / 2520.0).epsilon(1e-9));
    REQUIRE(
        basis.linear_face == Approx(-1.0 / 24.0 - k2 / 1920.0).epsilon(1e-9));
    REQUIRE(
        basis.linear_m1 == Approx(-1.0 / 120.0 - k2 / 13440.0).epsilon(1e-9));
    REQUIRE(basis.quad_face == Approx(1.0 / 60.0).epsilon(1e-5));
    REQUIRE(basis.quad_m2 == Approx(1.0 / 210.0).epsilon(1e-5));
  }
}

TEST_CASE(
    "the dense solver handles pivoting and reports singularity", "[kernel]")
{
  SECTION("a system needing a row swap")
  {
    double a[4] = {0.0, 2.0, 3.0, 1.0};
    double b[2] = {4.0, 5.0};
    REQUIRE(solve_dense(a, b, 2));
    const double y_from_first_row = 4.0 / 2.0;
    const double x_from_second_row = (5.0 - y_from_first_row) / 3.0;
    REQUIRE(b[0] == Approx(x_from_second_row));
    REQUIRE(b[1] == Approx(y_from_first_row));
  }
  SECTION("a singular system")
  {
    double a[4] = {1.0, 2.0, 2.0, 4.0};
    double b[2] = {1.0, 2.0};
    REQUIRE_FALSE(solve_dense(a, b, 2));
  }
}
