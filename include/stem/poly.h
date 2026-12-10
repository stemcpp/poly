#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace stem::poly {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::c64;
using keel::Error;
using keel::f64;
using keel::i32;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutMatRef;
using keel::Result;
using keel::usize;

// ============================================================================
// Horner Evaluation & Matrix Polynomials
// (Descending-power convention: c[0] * x^n + c[1] * x^(n-1) + ... + c[n])
// ============================================================================

[[nodiscard]] f64 polyval(ArrayRef<f64> coeffs, f64 x) noexcept;
[[nodiscard]] c64 polyval(ArrayRef<c64> coeffs, c64 z) noexcept;
[[nodiscard]] Error polyval_batch(ArrayRef<f64> coeffs, ArrayRef<f64> xs, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error polyval_batch(ArrayRef<c64> coeffs, ArrayRef<c64> zs, MutArrayRef<c64> out) noexcept;

template <typename T>
struct HornerDerivResult {
    T p{};
    T dp{};
};

/// Evaluate p(x) and p'(x) simultaneously via Horner's method.
[[nodiscard]] HornerDerivResult<f64> horner_deriv(ArrayRef<f64> coeffs, f64 x) noexcept;
[[nodiscard]] HornerDerivResult<c64> horner_deriv(ArrayRef<c64> coeffs, c64 z) noexcept;

/// Evaluate matrix polynomial p(A) for a square column-major matrix `a`.
[[nodiscard]] Error polyvalm_into(ArrayRef<f64> coeffs, MatRef<f64> a, MutMatRef<f64> out,
                                  Allocator* scratch_alloc = nullptr);
[[nodiscard]] Result<Array<f64>> polyvalm(ArrayRef<f64> coeffs, MatRef<f64> a, Allocator* alloc = nullptr);

[[nodiscard]] Error polyvalm_into(ArrayRef<c64> coeffs, MatRef<c64> a, MutMatRef<c64> out,
                                  Allocator* scratch_alloc = nullptr);
[[nodiscard]] Result<Array<c64>> polyvalm(ArrayRef<c64> coeffs, MatRef<c64> a, Allocator* alloc = nullptr);

// ============================================================================
// Roots & Expansion
// ============================================================================

/// Aberth-Ehrlich simultaneous root finder. Leading zeros are stripped; trailing
/// zeros are returned as roots at the origin.
[[nodiscard]] Result<Array<c64>> roots(ArrayRef<c64> coeffs, Allocator* alloc = nullptr);
[[nodiscard]] Result<Array<c64>> roots(ArrayRef<f64> coeffs, Allocator* alloc = nullptr);
[[nodiscard]] Result<usize> roots_into(ArrayRef<c64> coeffs, MutArrayRef<c64> out,
                                       Allocator* scratch_alloc = nullptr);
[[nodiscard]] Result<usize> roots_into(ArrayRef<f64> coeffs, MutArrayRef<c64> out,
                                       Allocator* scratch_alloc = nullptr);

/// Expand monic polynomial prod_i (x - r_i) returning complex coefficients (`size == root_list.size() + 1`).
[[nodiscard]] Error from_roots_into(ArrayRef<c64> root_list, MutArrayRef<c64> out) noexcept;
[[nodiscard]] Array<c64> from_roots_c64(ArrayRef<c64> root_list, Allocator* alloc = nullptr);

/// Expand monic polynomial prod_i (x - r_i) returning real parts of coefficients (`size == root_list.size() + 1`).
[[nodiscard]] Error from_roots_into(ArrayRef<c64> root_list, MutArrayRef<f64> out,
                                    Allocator* scratch_alloc = nullptr);
[[nodiscard]] Array<f64> from_roots(ArrayRef<c64> root_list, Allocator* alloc = nullptr);

// ============================================================================
// Polynomial Arithmetic & Calculus
// ============================================================================

[[nodiscard]] Error mul_into(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Array<f64> mul(ArrayRef<f64> a, ArrayRef<f64> b, Allocator* alloc = nullptr);

struct DivResult {
    Array<f64> q;
    Array<f64> r;
};

/// Polynomial Euclidean division b = q * a + r (`ErrorCode::Singular` if `a` is zero/empty).
[[nodiscard]] Result<DivResult> div(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc = nullptr);

/// Canonical derivative d/dx p(x) (leading zeros trimmed).
[[nodiscard]] Result<usize> deriv_into(ArrayRef<f64> p, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Array<f64> deriv(ArrayRef<f64> p, Allocator* alloc = nullptr);

/// Derivative of product d/dx (a(x) * b(x)) with canonical leading zeros trimmed.
[[nodiscard]] Array<f64> deriv_product(ArrayRef<f64> a, ArrayRef<f64> b, Allocator* alloc = nullptr);

struct DerivRatioResult {
    Array<f64> num;
    Array<f64> den;
};

/// Quotient rule derivative d/dx (b(x) / a(x)) = num(x) / den(x) (`ErrorCode::Singular` if `a` is zero/empty).
[[nodiscard]] Result<DerivRatioResult> deriv_ratio(ArrayRef<f64> b, ArrayRef<f64> a,
                                                   Allocator* alloc = nullptr);

/// Antiderivative of p(x) with integration constant `k` (`size == max(1, p.size() + 1)`).
[[nodiscard]] Error integ_into(ArrayRef<f64> p, f64 k, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Array<f64> integ(ArrayRef<f64> p, f64 k = 0.0, Allocator* alloc = nullptr);

// ============================================================================
// Curve Fitting (Householder QR on Vandermonde)
// ============================================================================

[[nodiscard]] Error polyfit_into(ArrayRef<f64> x, ArrayRef<f64> y, i32 deg, MutArrayRef<f64> out_coeffs,
                                 Allocator* scratch_alloc = nullptr);
[[nodiscard]] Result<Array<f64>> polyfit(ArrayRef<f64> x, ArrayRef<f64> y, i32 deg,
                                         Allocator* alloc = nullptr);

struct PolyfitStatsResult {
    Array<f64> coeffs;
    Array<f64> r; ///< Upper-triangular Householder QR R factor of Vandermonde V, column-major (np x np)
    f64 df = 0.0;
    f64 normr = 0.0;
    f64 rsquared = 0.0;
    f64 mu0 = 0.0;
    f64 mu1 = 1.0;

    PolyfitStatsResult() noexcept = default;
    explicit PolyfitStatsResult(Allocator* alloc) noexcept : coeffs(alloc), r(alloc) {}
};

/// Least-squares polynomial fit with optional centering/scaling and regression statistics.
[[nodiscard]] Result<PolyfitStatsResult> polyfit_with_stats(ArrayRef<f64> x, ArrayRef<f64> y,
                                                            i32 deg, bool center,
                                                            Allocator* alloc = nullptr);

/// Center and scale query points: `out[i] = (x[i] - mu0) / (mu1 != 0 ? mu1 : 1)`.
[[nodiscard]] Error polyval_center(ArrayRef<f64> x, f64 mu0, f64 mu1,
                                   MutArrayRef<f64> out) noexcept;

/// Prediction-interval standard error estimate `delta = normr/sqrt(df) * sqrt(1 + ||V * R^-1||^2)`.
[[nodiscard]] Error polyval_delta(ArrayRef<f64> x, MatRef<f64> r_mat, f64 df, f64 normr,
                                  MutArrayRef<f64> out_delta, Allocator* scratch_alloc = nullptr);

// ============================================================================
// Lattice / Ladder Filter to Transfer Function (latc2tf)
// ============================================================================

enum class LatticeMode : keel::u8 {
    Fir = 0,
    Iir = 1,
    Allpole = 2,
    Allpass = 3,
    Min = 4,
    Max = 5,
};

struct LatticeTfResult {
    Array<c64> num;
    Array<c64> den;
    bool den_is_unity = false;

    LatticeTfResult() noexcept = default;
    explicit LatticeTfResult(Allocator* alloc) noexcept : num(alloc), den(alloc) {}
};

/// Convert lattice reflection coefficients `k` to transfer-function numerator/denominator.
[[nodiscard]] Result<LatticeTfResult> latc2tf(ArrayRef<c64> k, LatticeMode mode,
                                              Allocator* alloc = nullptr);

/// Convert ARMA lattice reflection `k` and ladder `v` coefficients to transfer function.
[[nodiscard]] Result<LatticeTfResult> latc2tf_ladder(ArrayRef<c64> k, ArrayRef<c64> v,
                                                     Allocator* alloc = nullptr);

// ============================================================================
// Pade Time-Delay Approximant of exp(-t * s)
// ============================================================================

struct PadeResult {
    Array<f64> num;
    Array<f64> den;
};

[[nodiscard]] Error pade_delay_into(f64 t, i32 order, MutArrayRef<f64> out_num,
                                    MutArrayRef<f64> out_den) noexcept;
[[nodiscard]] Result<PadeResult> pade_delay(f64 t, i32 order, Allocator* alloc = nullptr);

// ============================================================================
// Partial Fraction Expansion (s-domain residue & z-domain residuez)
// ============================================================================

struct ResidueResult {
    Array<c64> r; ///< Residues
    Array<c64> p; ///< Poles
    Array<f64> k; ///< Direct term polynomial (empty if strictly proper)
};

/// s-domain partial fraction expansion of B(s) / A(s) (descending powers of s).
/// Supports both simple and repeated poles.
[[nodiscard]] Result<ResidueResult> residue(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc = nullptr);

struct InvResidueResult {
    Array<c64> b; ///< Numerator polynomial B(s) (descending powers of s)
    Array<c64> a; ///< Denominator polynomial A(s) (descending powers of s)
};

/// Inverse s-domain partial fraction synthesis reconstructing B(s)/A(s) from (r, p, k)
/// with optional pole-grouping relative tolerance `tol` (`0.0` uses default `1e-5`).
[[nodiscard]] Result<InvResidueResult> inv_residue(ArrayRef<c64> r, ArrayRef<c64> p,
                                                   ArrayRef<c64> k, Allocator* alloc = nullptr,
                                                   f64 tol = 0.0);

/// Inverse z-domain partial fraction synthesis reconstructing B(z^-1)/A(z^-1) from (r, p, k).
[[nodiscard]] Result<InvResidueResult> inv_residuez(ArrayRef<c64> r, ArrayRef<c64> p,
                                                    ArrayRef<c64> k, Allocator* alloc = nullptr,
                                                    f64 tol = 0.0);

/// z-domain partial fraction expansion of B(z^-1) / A(z^-1) (ascending powers of z^-1).
/// Supports both simple and repeated poles.
[[nodiscard]] Result<ResidueResult> residuez(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc = nullptr);

// ============================================================================
// Transfer-Function / Zero-Pole-Gain Conversions & Complex Tolerance Helpers
// ============================================================================

struct Tf2ZpResult {
    Array<c64> z;
    Array<c64> p;
    f64 k = 0.0;
};

struct Zp2TfResult {
    Array<f64> num;
    Array<f64> den;
};

/// Convert transfer function B(s)/A(s) to zero-pole-gain form (z, p, k).
[[nodiscard]] Result<Tf2ZpResult> tf2zp(ArrayRef<f64> b, ArrayRef<f64> a, Allocator* alloc = nullptr);

/// Convert zero-pole-gain (z, p, k) to transfer function num(s)/den(s) (`num.size() >= den.size()`).
[[nodiscard]] Zp2TfResult zp2tf(ArrayRef<c64> z, ArrayRef<c64> p, f64 k, Allocator* alloc = nullptr);

/// Returns true iff any element in `v` has `|imag| > rel_tol * (|real| + 1.0)`.
[[nodiscard]] bool has_significant_imag(ArrayRef<c64> v, f64 rel_tol = 1e-12) noexcept;

} // namespace stem::poly
