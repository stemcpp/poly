#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <stem/poly.h>
#include <keel/string.h>

namespace {

keel::i32 g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        keel::eprintln("FAIL: %s", msg);
        ++g_failures;
    }
}

void check_near(keel::f64 got, keel::f64 expected, keel::f64 tol, const char* msg) {
    if (keel::abs(got - expected) > tol || keel::is_nan(got)) {
        keel::eprintln("FAIL: %s (got %.15g, expected %.15g, tol %.3g)", msg, got, expected, tol);
        ++g_failures;
    }
}

void test_roots_and_expand() {
    // (x - 1)(x - 2)(x + 3) = x^3 - 7x + 6
    const keel::c64 expected_roots[3] = {keel::c64(1.0, 0.0), keel::c64(2.0, 0.0), keel::c64(-3.0, 0.0)};
    auto coeffs = stem::poly::from_roots(expected_roots);
    check(coeffs.size() == 4, "from_roots size");
    check_near(coeffs[0], 1.0, 1e-14, "from_roots c0");
    check_near(coeffs[1], 0.0, 1e-14, "from_roots c1");
    check_near(coeffs[2], -7.0, 1e-14, "from_roots c2");
    check_near(coeffs[3], 6.0, 1e-14, "from_roots c3");

    auto rs = stem::poly::roots(keel::ArrayRef<keel::f64>(coeffs.data(), coeffs.size()));
    check(rs.is_ok() && rs->size() == 3, "roots count");
    auto ccoeffs = stem::poly::from_roots_c64(expected_roots);
    for (keel::usize i = 0; i < 3; ++i) {
        const keel::c64 val = stem::poly::polyval(
            keel::ArrayRef<keel::c64>(ccoeffs.data(), ccoeffs.size()), (*rs)[i]);
        check_near(keel::abs(val), 0.0, 1e-12, "root evaluates to zero");
    }

    // Leading and trailing zeros: 0*x^3 + x^2 - x = x(x - 1)
    const keel::f64 zpoly[4] = {0.0, 1.0, -1.0, 0.0};
    auto r2 = stem::poly::roots(zpoly);
    check(r2.is_ok() && r2->size() == 2, "roots with leading/trailing zero");

    // Large-scale roots (previously overflowed Cauchy radius): (x - 1e4)(x - 2e4)(x - 3e4)(x - 4e4)
    const keel::c64 big_r[4] = {
        keel::c64(1e4, 0.0), keel::c64(2e4, 0.0), keel::c64(3e4, 0.0), keel::c64(4e4, 0.0)
    };
    auto big_p = stem::poly::from_roots_c64(big_r);
    auto big_found = stem::poly::roots(keel::ArrayRef<keel::c64>(big_p.data(), big_p.size()));
    check(big_found.is_ok() && big_found->size() == 4, "big roots count");
    for (keel::usize i = 0; i < 4; ++i) {
        keel::f64 best = 1e30;
        for (keel::usize j = 0; j < 4; ++j) {
            best = keel::min(best, keel::abs((*big_found)[i] - big_r[j]));
        }
        check(best < 1e-8, "big root accuracy");
    }

    // Tiny-scale roots: (x - 1e-8)(x + 2e-8)(x - 3e-8)
    const keel::c64 tiny_r[3] = {keel::c64(1e-8, 0.0), keel::c64(-2e-8, 0.0), keel::c64(3e-8, 0.0)};
    auto tiny_p = stem::poly::from_roots_c64(tiny_r);
    auto tiny_found = stem::poly::roots(keel::ArrayRef<keel::c64>(tiny_p.data(), tiny_p.size()));
    check(tiny_found.is_ok() && tiny_found->size() == 3, "tiny roots count");
    for (keel::usize i = 0; i < 3; ++i) {
        keel::f64 best = 1e30;
        for (keel::usize j = 0; j < 3; ++j) {
            best = keel::min(best, keel::abs((*tiny_found)[i] - tiny_r[j]));
        }
        check(best < 1e-20, "tiny root accuracy");
    }

    // Non-finite input returns InvalidArgument without hanging
    const keel::f64 nan_p[3] = {1.0, keel::kNaN, 1.0};
    auto nan_r = stem::poly::roots(nan_p);
    check(nan_r.is_err() && nan_r.error().code == keel::ErrorCode::InvalidArgument, "roots NaN guard");
}

void test_arith_and_calculus() {
    const keel::f64 a[2] = {1.0, -1.0};
    const keel::f64 b[2] = {1.0, 1.0};
    auto m = stem::poly::mul(a, b);
    check(m.size() == 3, "mul size");
    check_near(m[0], 1.0, 1e-14, "mul[0]");
    check_near(m[1], 0.0, 1e-14, "mul[1]");
    check_near(m[2], -1.0, 1e-14, "mul[2]");

    const keel::f64 num[4] = {1.0, 0.0, -1.0, 2.0};
    auto dv = stem::poly::div(num, a);
    check(dv.is_ok(), "div ok");
    check(dv->q.size() == 3, "div q size");
    check_near(dv->q[0], 1.0, 1e-14, "div q0");
    check_near(dv->q[1], 1.0, 1e-14, "div q1");
    check_near(dv->q[2], 0.0, 1e-14, "div q2");
    check_near(dv->r[0], 2.0, 1e-14, "div r0");

    const keel::f64 zero_a[2] = {0.0, 0.0};
    auto dvz = stem::poly::div(num, zero_a);
    check(dvz.is_err() && dvz.error().code == keel::ErrorCode::Singular, "div zero divisor");

    auto dp = stem::poly::deriv(num);
    check(dp.size() == 3, "deriv size");
    check_near(dp[0], 3.0, 1e-14, "deriv[0]");
    check_near(dp[1], 0.0, 1e-14, "deriv[1]");
    check_near(dp[2], -1.0, 1e-14, "deriv[2]");

    keel::f64 dp_buf[3]{};
    auto dp_len = stem::poly::deriv_into(num, dp_buf);
    check(dp_len.is_ok() && *dp_len == 3 && keel::abs(dp_buf[0] - 3.0) < 1e-14, "deriv_into ok");

    auto dr = stem::poly::deriv_ratio(b, a);
    // d/dx ((x+1)/(x-1)) = -2 / (x-1)^2
    check(dr.is_ok() && dr->num.size() == 1 && dr->den.size() == 3, "deriv_ratio sizes");
    check_near(dr->num[0], -2.0, 1e-14, "deriv_ratio num");
    check_near(dr->den[0], 1.0, 1e-14, "deriv_ratio den[0]");
    check_near(dr->den[1], -2.0, 1e-14, "deriv_ratio den[1]");
    check_near(dr->den[2], 1.0, 1e-14, "deriv_ratio den[2]");
    check(stem::poly::deriv_ratio(b, zero_a).error().code == keel::ErrorCode::Singular, "deriv_ratio zero den");

    auto ip = stem::poly::integ(dp, 2.0);
    check(ip.size() == 4, "integ size");
    check_near(ip[0], 1.0, 1e-14, "integ[0]");
    check_near(ip[3], 2.0, 1e-14, "integ[3]");

    // polyvalm safety on non-square MatRef + f64 polyvalm & horner_deriv + c64 from_roots_into
    const keel::c64 pm_c[2] = {keel::c64(1.0, 0.0), keel::c64(2.0, 0.0)};
    const keel::MatRef<keel::c64> bad_mat(keel::ArrayRef<keel::c64>(pm_c, 2), 2, 1);
    auto pm_bad = stem::poly::polyvalm(pm_c, bad_mat);
    check(pm_bad.is_err() && pm_bad.error().code == keel::ErrorCode::InvalidArgument,
          "polyvalm rejects non-square matrix");

    keel::c64 c_coeffs[3]{};
    const keel::c64 c_roots[2] = {keel::c64(0.0, 1.0), keel::c64(0.0, -1.0)};
    check(stem::poly::from_roots_into(c_roots, c_coeffs).is_ok(), "from_roots_into c64 ok");
    check_near(c_coeffs[0].real(), 1.0, 1e-14, "from_roots_into c64[0]");
    check_near(c_coeffs[1].real(), 0.0, 1e-14, "from_roots_into c64[1]");
    check_near(c_coeffs[2].real(), 1.0, 1e-14, "from_roots_into c64[2]");

    const keel::f64 hd_rf[3] = {2.0, -3.0, 5.0};
    const auto hdr = stem::poly::horner_deriv(hd_rf, 4.0);
    check_near(hdr.p, 25.0, 1e-14, "horner_deriv f64 p");
    check_near(hdr.dp, 13.0, 1e-14, "horner_deriv f64 dp");

    const keel::f64 pm_f_a[4] = {1.0, 0.0, 2.0, 3.0}; // [[1, 2], [0, 3]] col-major; A^2 = [[1, 8], [0, 9]]
    auto pm_f = stem::poly::polyvalm(hd_rf, keel::MatRef<keel::f64>(pm_f_a, 2, 2));
    check(pm_f.is_ok() && pm_f->size() == 4, "polyvalm f64 ok");
    check_near((*pm_f)[0], 2.0 * 1.0 - 3.0 * 1.0 + 5.0, 1e-14, "polyvalm f64 (0,0)");
    check_near((*pm_f)[2], 2.0 * 8.0 - 3.0 * 2.0, 1e-14, "polyvalm f64 (0,1)");
    check_near((*pm_f)[3], 2.0 * 9.0 - 3.0 * 3.0 + 5.0, 1e-14, "polyvalm f64 (1,1)");
}

void test_polyfit_and_pade() {
    const keel::f64 xs[5] = {-2.0, -1.0, 0.0, 1.0, 2.0};
    keel::f64 ys[5];
    for (keel::usize i = 0; i < 5; ++i) {
        ys[i] = 2.0 * xs[i] * xs[i] - 3.0 * xs[i] + 5.0;
    }
    auto fit = stem::poly::polyfit(xs, ys, 2);
    check(fit.is_ok(), "polyfit ok");
    check(fit->size() == 3, "polyfit size");
    check_near((*fit)[0], 2.0, 1e-12, "polyfit c2");
    check_near((*fit)[1], -3.0, 1e-12, "polyfit c1");
    check_near((*fit)[2], 5.0, 1e-12, "polyfit c0");

    // Shifted x conditioning test: x around 1000
    const keel::f64 xsh[5] = {1000.0, 1001.0, 1002.0, 1003.0, 1004.0};
    keel::f64 ysh[5];
    for (keel::usize i = 0; i < 5; ++i) {
        const keel::f64 d = xsh[i] - 1002.0;
        ysh[i] = 1.5 * d * d - 2.0 * d + 3.0;
    }
    auto fit_sh = stem::poly::polyfit(xsh, ysh, 2);
    check(fit_sh.is_ok(), "polyfit shifted ok");
    for (keel::usize i = 0; i < 5; ++i) {
        const keel::f64 pred = stem::poly::polyval(*fit_sh, xsh[i]);
        check_near(pred, ysh[i], 1e-8, "polyfit shifted eval");
    }

    // Identical x and NaN guards
    const keel::f64 xdup[3] = {5.0, 5.0, 5.0};
    const keel::f64 ydup[3] = {1.0, 2.0, 3.0};
    auto fit_dup = stem::poly::polyfit(xdup, ydup, 2);
    check(fit_dup.is_ok(), "polyfit identical x ok");
    check_near((*fit_dup)[2], 2.0, 1e-14, "polyfit identical x mean");

    const keel::f64 xnan[2] = {1.0, keel::kNaN};
    const keel::f64 ynan[2] = {1.0, 2.0};
    auto fit_nan = stem::poly::polyfit(xnan, ynan, 1);
    check(fit_nan.is_err() && fit_nan.error().code == keel::ErrorCode::InvalidArgument, "polyfit NaN rejected");

    // Pade delay: normal, zero delay, negative/NaN rejection
    auto pd = stem::poly::pade_delay(1.0, 2);
    check(pd.is_ok(), "pade_delay ok");
    check(pd->num.size() == 3 && pd->den.size() == 3, "pade_delay size");
    check_near(pd->num[0], 1.0, 1e-14, "pade num[0]");
    check_near(pd->num[1], -6.0, 1e-14, "pade num[1]");
    check_near(pd->num[2], 12.0, 1e-14, "pade num[2]");
    check_near(pd->den[1], 6.0, 1e-14, "pade den[1]");

    auto pd0 = stem::poly::pade_delay(0.0, 3);
    check(pd0.is_ok() && pd0->num.size() == 1 && pd0->den.size() == 1, "pade_delay(0,3) -> {1},{1}");
    check_near(pd0->num[0], 1.0, 1e-15, "pade_delay(0,3) num");
    check_near(pd0->den[0], 1.0, 1e-15, "pade_delay(0,3) den");

    check(stem::poly::pade_delay(-1.0, 2).error().code == keel::ErrorCode::InvalidArgument, "pade negative t");
    check(stem::poly::pade_delay(keel::kNaN, 2).error().code == keel::ErrorCode::InvalidArgument, "pade NaN t");
}

void test_residue_and_residuez() {
    // Repeated pole: s^2 / (s + 1)^3 = 1/(s+1) - 2/(s+1)^2 + 1/(s+1)^3
    const keel::f64 b[3] = {1.0, 0.0, 0.0};
    const keel::f64 a[4] = {1.0, 3.0, 3.0, 1.0};
    auto res = stem::poly::residue(b, a);
    check(res.is_ok(), "residue repeated ok");
    check(res->r.size() == 3, "residue r size");
    check_near(res->r[0].real(), 1.0, 1e-12, "residue r[0]");
    check_near(res->r[1].real(), -2.0, 1e-12, "residue r[1]");
    check_near(res->r[2].real(), 1.0, 1e-12, "residue r[2]");
    check_near(res->p[0].real(), -1.0, 1e-13, "residue pole");

    // Simple z-domain: 1 / ((1 - 0.5 z^-1)(1 - 0.25 z^-1)) = 2/(1-0.5z^-1) - 1/(1-0.25z^-1)
    const keel::f64 bz[1] = {1.0};
    const keel::f64 az[3] = {1.0, -0.75, 0.125};
    auto rz = stem::poly::residuez(bz, az);
    check(rz.is_ok(), "residuez ok");
    check(rz->r.size() == 2, "residuez r size");
    check_near(rz->p[0].real(), 0.5, 1e-13, "residuez p[0]");
    check_near(rz->r[0].real(), 2.0, 1e-13, "residuez r[0]");
    check_near(rz->p[1].real(), 0.25, 1e-13, "residuez p[1]");
    check_near(rz->r[1].real(), -1.0, 1e-13, "residuez r[1]");

    // z-domain with leading zero in b (z^-1 delay): z^-1 / (1 - 0.5 z^-1) = -2 + 2 / (1 - 0.5 z^-1)
    const keel::f64 bz_delay[2] = {0.0, 1.0};
    const keel::f64 az_delay[2] = {1.0, -0.5};
    auto rz_delay = stem::poly::residuez(bz_delay, az_delay);
    check(rz_delay.is_ok(), "residuez leading-zero b ok");
    check(rz_delay->r.size() == 1 && rz_delay->k.size() == 1, "residuez leading-zero sizes");
    check_near(rz_delay->r[0].real(), 2.0, 1e-13, "residuez leading-zero r");
    check_near(rz_delay->p[0].real(), 0.5, 1e-13, "residuez leading-zero p");
    check_near(rz_delay->k[0], -2.0, 1e-13, "residuez leading-zero k");

    // z-domain with trailing zero in a (must not divide by 0)
    const keel::f64 az_trail[3] = {1.0, -0.5, 0.0};
    auto rz_trail = stem::poly::residuez(bz, az_trail);
    check(rz_trail.is_ok() && rz_trail->r.size() == 1, "residuez trailing-zero a ok");
    check_near(rz_trail->r[0].real(), 1.0, 1e-13, "residuez trailing-zero r");
    check_near(rz_trail->p[0].real(), 0.5, 1e-13, "residuez trailing-zero p");

    // z-domain triple pole: 1 / (1 - 0.5 z^-1)^3
    const keel::f64 az_triple[4] = {1.0, -1.5, 0.75, -0.125};
    auto rz_tri = stem::poly::residuez(bz, az_triple);
    check(rz_tri.is_ok() && rz_tri->r.size() == 3, "residuez triple pole ok");
    check_near(rz_tri->p[0].real(), 0.5, 1e-13, "residuez triple p");
    check_near(rz_tri->r[0].real(), 0.0, 1e-12, "residuez triple r0");
    check_near(rz_tri->r[1].real(), 0.0, 1e-12, "residuez triple r1");
    check_near(rz_tri->r[2].real(), 1.0, 1e-12, "residuez triple r2");
}

void test_deriv_product_and_tf_zp() {
    // (x - 1)(x + 1) = x^2 - 1 -> d/dx = 2x -> {2.0, 0.0}
    const keel::f64 a[2] = {1.0, -1.0};
    const keel::f64 b[2] = {1.0, 1.0};
    auto dp = stem::poly::deriv_product(a, b);
    check(dp.size() == 2, "deriv_product size");
    check_near(dp[0], 2.0, 1e-14, "deriv_product[0]");
    check_near(dp[1], 0.0, 1e-14, "deriv_product[1]");

    // Leading zeros stripped: (0*x + 2) * (0*x + 3) = 0*x^2 + 0*x + 6 -> d/dx = {0.0}
    const keel::f64 za[2] = {0.0, 2.0};
    const keel::f64 zb[2] = {0.0, 3.0};
    auto dpz = stem::poly::deriv_product(za, zb);
    check(dpz.size() == 1 && keel::abs(dpz[0]) < 1e-15, "deriv_product constant zero");

    auto dpe = stem::poly::deriv_product(keel::ArrayRef<keel::f64>(), b);
    check(dpe.size() == 1 && keel::abs(dpe[0]) < 1e-15, "deriv_product empty");

    // tf2zp: H(s) = 2*(s + 3) / ((s + 1)(s + 2)) = (2s + 6) / (s^2 + 3s + 2)
    const keel::f64 tf_b[2] = {2.0, 6.0};
    const keel::f64 tf_a[3] = {1.0, 3.0, 2.0};
    auto zpk = stem::poly::tf2zp(tf_b, tf_a);
    check(zpk.is_ok(), "tf2zp ok");
    check(zpk->z.size() == 1 && zpk->p.size() == 2, "tf2zp sizes");
    check_near(zpk->k, 2.0, 1e-14, "tf2zp gain");
    check_near(zpk->z[0].real(), -3.0, 1e-13, "tf2zp zero");

    // tf2zp with leading zeros in b and all-zero / empty b
    const keel::f64 tf_b_lead[3] = {0.0, 4.0, -8.0};
    auto zpk_lead = stem::poly::tf2zp(tf_b_lead, tf_a);
    check(zpk_lead.is_ok() && zpk_lead->z.size() == 1, "tf2zp leading zero b");
    check_near(zpk_lead->k, 4.0, 1e-14, "tf2zp leading zero gain");
    check_near(zpk_lead->z[0].real(), 2.0, 1e-13, "tf2zp leading zero root");

    const keel::f64 tf_b_zero[2] = {0.0, 0.0};
    auto zpk_zero = stem::poly::tf2zp(tf_b_zero, tf_a);
    check(zpk_zero.is_ok() && zpk_zero->z.empty() && zpk_zero->p.size() == 2,
          "tf2zp all-zero b");
    check_near(zpk_zero->k, 0.0, 1e-15, "tf2zp all-zero k");

    auto zpk_empty_b = stem::poly::tf2zp(keel::ArrayRef<keel::f64>(), tf_a);
    check(zpk_empty_b.is_ok() && zpk_empty_b->z.empty() && zpk_empty_b->k == 0.0,
          "tf2zp empty b");

    const keel::f64 tf_a_bad[2] = {0.0, 1.0};
    check(stem::poly::tf2zp(tf_b, tf_a_bad).is_err(), "tf2zp a[0]==0 rejected");
    check(stem::poly::tf2zp(tf_b, keel::ArrayRef<keel::f64>()).is_err(), "tf2zp empty a rejected");
    const keel::f64 tf_nan[2] = {1.0, keel::kNaN};
    check(stem::poly::tf2zp(tf_nan, tf_a).is_err(), "tf2zp NaN b rejected");

    // zp2tf: strictly proper pads leading zero in num
    auto tf_rt = stem::poly::zp2tf(zpk->z, zpk->p, zpk->k);
    check(tf_rt.num.size() == 3 && tf_rt.den.size() == 3, "zp2tf padded size");
    check_near(tf_rt.num[0], 0.0, 1e-14, "zp2tf num[0] pad");
    check_near(tf_rt.num[1], 2.0, 1e-13, "zp2tf num[1]");
    check_near(tf_rt.num[2], 6.0, 1e-13, "zp2tf num[2]");
    check_near(tf_rt.den[0], 1.0, 1e-14, "zp2tf den[0]");
    check_near(tf_rt.den[1], 3.0, 1e-13, "zp2tf den[1]");
    check_near(tf_rt.den[2], 2.0, 1e-13, "zp2tf den[2]");

    // zp2tf: improper (more zeros than poles)
    const keel::c64 imp_z[2] = {keel::c64(-1.0, 0.0), keel::c64(-2.0, 0.0)};
    const keel::c64 imp_p[1] = {keel::c64(-3.0, 0.0)};
    auto tf_imp = stem::poly::zp2tf(imp_z, imp_p, 5.0);
    check(tf_imp.num.size() == 3 && tf_imp.den.size() == 2, "zp2tf improper sizes");
    check_near(tf_imp.num[0], 5.0, 1e-14, "zp2tf improper num[0]");
    check_near(tf_imp.num[1], 15.0, 1e-14, "zp2tf improper num[1]");
    check_near(tf_imp.num[2], 10.0, 1e-14, "zp2tf improper num[2]");

    // has_significant_imag
    const keel::c64 c_clean[2] = {keel::c64(10.0, 1e-13), keel::c64(-2.0, -5e-13)};
    const keel::c64 c_dirty[2] = {keel::c64(1.0, 0.0), keel::c64(0.0, 1e-6)};
    check(!stem::poly::has_significant_imag(c_clean), "has_significant_imag below tol");
    check(stem::poly::has_significant_imag(c_dirty), "has_significant_imag above tol");
    check(!stem::poly::has_significant_imag(keel::ArrayRef<keel::c64>()),
          "has_significant_imag empty");
}

void dump_f64_array(const char* name, keel::ArrayRef<keel::f64> v) {
    keel::print("%s:", name);
    for (keel::usize i = 0; i < v.size(); ++i) {
        keel::print(" %.17g", v[i]);
    }
    keel::println("");
}

void dump_c64_array(const char* name, keel::ArrayRef<keel::c64> v) {
    keel::print("%s:", name);
    for (keel::usize i = 0; i < v.size(); ++i) {
        keel::print(" %.17g %.17g", v[i].real(), v[i].imag());
    }
    keel::println("");
}

void dump_reference() {
    // 1. polyval + polyval_batch + horner_deriv
    const keel::f64 pv_c[5] = {2.5, -1.25, 0.0, 3.75, -4.5};
    const keel::f64 pv_x[4] = {-2.5, 0.0, 1.5, 3.25};
    keel::f64 pv_out[4];
    keel::discard(stem::poly::polyval_batch(pv_c, pv_x, pv_out));
    dump_f64_array("polyval_batch", pv_out);

    const keel::c64 hd_c[4] = {
        keel::c64(1.0, -0.5), keel::c64(-2.0, 1.0), keel::c64(0.5, 0.25), keel::c64(3.0, -1.0)
    };
    const auto hd = stem::poly::horner_deriv(hd_c, keel::c64(1.2, -0.7));
    const keel::c64 hd_out[2] = {hd.p, hd.dp};
    dump_c64_array("horner_deriv", hd_out);

    // 2. polyvalm (3x3 column-major)
    const keel::c64 pm_c[4] = {
        keel::c64(2.0, 0.0), keel::c64(-1.5, 0.0), keel::c64(0.5, 0.0), keel::c64(3.0, 0.0)
    };
    const keel::c64 pm_a[9] = {
        keel::c64(1.0, 0.0), keel::c64(2.0, 0.0), keel::c64(-1.0, 0.0),
        keel::c64(0.5, 0.0), keel::c64(-1.0, 0.0), keel::c64(3.0, 0.0),
        keel::c64(2.0, 0.0), keel::c64(1.0, 0.0), keel::c64(0.25, 0.0)
    };
    auto pm_res = stem::poly::polyvalm(pm_c, keel::MatRef<keel::c64>(pm_a, 3, 3));
    dump_c64_array("polyvalm", *pm_res);

    // 3. roots: real mixed, complex coeffs, high-degree Wilkinson-10, scaled huge/tiny
    const keel::f64 r_real[6] = {1.0, -3.0, 4.0, -2.0, 5.0, -1.0};
    auto r_real_out = stem::poly::roots(r_real);
    dump_c64_array("roots_real", *r_real_out);

    auto r_cx_out = stem::poly::roots(hd_c);
    dump_c64_array("roots_cx", *r_cx_out);

    keel::c64 w10_r[10];
    for (keel::usize i = 0; i < 10; ++i) w10_r[i] = keel::c64(keel::as<keel::f64>(i + 1), 0.0);
    auto w10_p = stem::poly::from_roots(w10_r);
    dump_f64_array("from_roots_w10", keel::ArrayRef<keel::f64>(w10_p.data(), w10_p.size()));
    auto w10_found = stem::poly::roots(keel::ArrayRef<keel::f64>(w10_p.data(), w10_p.size()));
    dump_c64_array("roots_w10", *w10_found);

    const keel::c64 big_r[4] = {
        keel::c64(1e5, 0.0), keel::c64(-2e5, 3e5), keel::c64(-2e5, -3e5), keel::c64(5e5, 0.0)
    };
    auto big_p = stem::poly::from_roots(big_r);
    auto big_found = stem::poly::roots(keel::ArrayRef<keel::f64>(big_p.data(), big_p.size()));
    dump_c64_array("roots_big", *big_found);

    // 4. mul, div, deriv, deriv_ratio, integ
    const keel::f64 pa[4] = {1.5, -2.0, 0.5, 4.0};
    const keel::f64 pb[3] = {2.0, 1.0, -3.0};
    auto pmul = stem::poly::mul(pa, pb);
    dump_f64_array("mul", keel::ArrayRef<keel::f64>(pmul.data(), pmul.size()));

    auto pdiv = stem::poly::div(pa, pb);
    dump_f64_array("div_q", pdiv->q);
    dump_f64_array("div_r", pdiv->r);

    auto pder = stem::poly::deriv(pa);
    dump_f64_array("deriv", pder);

    auto pdr = stem::poly::deriv_ratio(pa, pb);
    dump_f64_array("deriv_ratio_num", pdr->num);
    dump_f64_array("deriv_ratio_den", pdr->den);

    auto pint = stem::poly::integ(pa, -7.25);
    dump_f64_array("integ", pint);

    // 5. polyfit: noisy least-squares + shifted x
    const keel::f64 fx[8] = {-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0};
    const keel::f64 fy[8] = {12.1, 4.9, 1.2, 0.8, 3.1, 8.8, 18.2, 30.9};
    auto pf1 = stem::poly::polyfit(fx, fy, 3);
    dump_f64_array("polyfit_lsq", *pf1);

    const keel::f64 fx2[6] = {100.0, 101.0, 102.0, 103.0, 104.0, 105.0};
    const keel::f64 fy2[6] = {1.0, 2.3, 4.1, 7.2, 11.5, 17.8};
    auto pf2 = stem::poly::polyfit(fx2, fy2, 3);
    dump_f64_array("polyfit_shifted", *pf2);

    // 6. pade_delay: order 0, order 5 (t=0.5), order 8 (t=2.5), zero delay
    auto pade5 = stem::poly::pade_delay(0.5, 5);
    dump_f64_array("pade5_num", pade5->num);
    dump_f64_array("pade5_den", pade5->den);

    auto pade8 = stem::poly::pade_delay(2.5, 8);
    dump_f64_array("pade8_num", pade8->num);
    dump_f64_array("pade8_den", pade8->den);

    auto pade0 = stem::poly::pade_delay(0.0, 4);
    dump_f64_array("pade0_num", pade0->num);
    dump_f64_array("pade0_den", pade0->den);

    // 7. residue: improper simple + complex conjugate poles + repeated pole
    const keel::f64 rs_b1[5] = {2.0, -1.0, 3.0, 1.0, -5.0};
    const keel::f64 rs_a1[4] = {1.0, 3.0, 4.0, 2.0}; // (s+1)(s^2+2s+2)
    auto rs1 = stem::poly::residue(rs_b1, rs_a1);
    dump_c64_array("residue1_r", rs1->r);
    dump_c64_array("residue1_p", rs1->p);
    dump_f64_array("residue1_k", rs1->k);

    // (s+2)^3 * (s-1) = s^4 + 5s^3 + 6s^2 - 4s - 8
    const keel::f64 rs_b2[4] = {3.0, -2.0, 1.0, 4.0};
    const keel::f64 rs_a2[5] = {1.0, 5.0, 6.0, -4.0, -8.0};
    auto rs2 = stem::poly::residue(rs_b2, rs_a2);
    dump_c64_array("residue2_r", rs2->r);
    dump_c64_array("residue2_p", rs2->p);
    dump_f64_array("residue2_k", rs2->k);

    // 8. residuez: improper + leading-zero delay + repeated pole
    const keel::f64 rz_b1[4] = {1.0, 2.0, -1.0, 0.5};
    const keel::f64 rz_a1[3] = {1.0, -0.75, 0.125};
    auto rz1 = stem::poly::residuez(rz_b1, rz_a1);
    dump_c64_array("residuez1_r", rz1->r);
    dump_c64_array("residuez1_p", rz1->p);
    dump_f64_array("residuez1_k", rz1->k);

    const keel::f64 rz_b2[3] = {0.0, 1.0, -0.25};
    const keel::f64 rz_a2[3] = {1.0, -1.0, 0.25}; // (1 - 0.5 z^-1)^2
    auto rz2 = stem::poly::residuez(rz_b2, rz_a2);
    dump_c64_array("residuez2_r", rz2->r);
    dump_c64_array("residuez2_p", rz2->p);
    dump_f64_array("residuez2_k", rz2->k);
}

void test_polyfit_stats_polyval_delta_and_latc2tf() {
    // polyfit_with_stats + polyval_center + polyval_delta
    const keel::f64 x[5] = {0.0, 1.0, 2.0, 3.0, 4.0};
    const keel::f64 y[5] = {1.0, 3.0, 7.0, 13.0, 21.0}; // y = x^2 + x + 1
    auto pf = stem::poly::polyfit_with_stats(x, y, 2, false);
    check(pf.is_ok(), "polyfit_with_stats uncentered ok");
    check(pf->coeffs.size() == 3, "polyfit_with_stats coeffs size");
    check_near(pf->coeffs[0], 1.0, 1e-11, "polyfit_with_stats p[0]");
    check_near(pf->coeffs[1], 1.0, 1e-11, "polyfit_with_stats p[1]");
    check_near(pf->coeffs[2], 1.0, 1e-11, "polyfit_with_stats p[2]");
    check_near(pf->df, 2.0, 1e-12, "polyfit_with_stats df");
    check_near(pf->normr, 0.0, 1e-11, "polyfit_with_stats normr");
    check_near(pf->rsquared, 1.0, 1e-11, "polyfit_with_stats rsquared");
    check_near(pf->mu0, 0.0, 1e-14, "polyfit_with_stats uncentered mu0");
    check_near(pf->mu1, 1.0, 1e-14, "polyfit_with_stats uncentered mu1");

    // Centered fit with noisy linear data: y = 2x + 1 + noise
    const keel::f64 xc[4] = {10.0, 11.0, 12.0, 13.0};
    const keel::f64 yc[4] = {21.1, 22.9, 25.1, 26.9};
    auto pfc = stem::poly::polyfit_with_stats(xc, yc, 1, true);
    check(pfc.is_ok(), "polyfit_with_stats centered ok");
    check_near(pfc->mu0, 11.5, 1e-12, "polyfit_with_stats centered mu0");
    check(pfc->mu1 > 1.0, "polyfit_with_stats centered mu1");
    check(pfc->normr > 0.0, "polyfit_with_stats centered normr > 0");
    check_near(pfc->df, 2.0, 1e-12, "polyfit_with_stats centered df");

    keel::f64 x_scaled[2] = {};
    const keel::f64 xq[2] = {10.0, 11.5};
    check(stem::poly::polyval_center(xq, pfc->mu0, pfc->mu1, x_scaled).is_ok(), "polyval_center ok");
    keel::f64 delta[2] = {};
    check(stem::poly::polyval_delta(
              x_scaled,
              keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(pfc->r.data(), 4), 2, 2),
              pfc->df, pfc->normr, delta)
              .is_ok(),
          "polyval_delta ok");
    // At the mean xq[1]=11.5 (x_scaled=0), prediction std error is minimal and > normr/sqrt(df).
    check(delta[1] > pfc->normr / keel::sqrt(pfc->df), "polyval_delta > residual std");
    check(delta[0] > delta[1], "polyval_delta edge > center");

    // Underdetermined case np > m
    auto pfu = stem::poly::polyfit_with_stats(xq, keel::ArrayRef<keel::f64>(yc, 2), 4, false);
    check(pfu.is_ok() && pfu->coeffs.size() == 5, "polyfit_with_stats underdetermined ok");

    // latc2tf FIR and IIR
    const keel::c64 k_arr[2] = {keel::c64(0.5, 0.0), keel::c64(-0.25, 0.0)};
    auto l_fir = stem::poly::latc2tf(k_arr, stem::poly::LatticeMode::Fir);
    check(l_fir.is_ok() && l_fir->num.size() == 3 && l_fir->den_is_unity, "latc2tf fir ok");
    // J1 = [1, 0.5], J2 = [1, 0.5 - 0.25*0.5, -0.25] = [1, 0.375, -0.25]
    check_near(l_fir->num[0].real(), 1.0, 1e-14, "latc2tf fir num[0]");
    check_near(l_fir->num[1].real(), 0.375, 1e-14, "latc2tf fir num[1]");
    check_near(l_fir->num[2].real(), -0.25, 1e-14, "latc2tf fir num[2]");

    auto l_iir = stem::poly::latc2tf(k_arr, stem::poly::LatticeMode::Iir);
    check(l_iir.is_ok() && l_iir->num.size() == 3 && l_iir->den.size() == 3 && !l_iir->den_is_unity,
          "latc2tf iir ok");
    check_near(l_iir->num[0].real(), 1.0, 1e-14, "latc2tf iir num[0]");
    check_near(l_iir->num[1].real(), 0.0, 1e-14, "latc2tf iir num[1]");
    check_near(l_iir->den[1].real(), 0.375, 1e-14, "latc2tf iir den[1]");

    auto l_ap = stem::poly::latc2tf(k_arr, stem::poly::LatticeMode::Allpass);
    check(l_ap.is_ok() && l_ap->num.size() == 3, "latc2tf allpass ok");
    check_near(l_ap->num[0].real(), -0.25, 1e-14, "latc2tf allpass num[0]");
    check_near(l_ap->num[1].real(), 0.375, 1e-14, "latc2tf allpass num[1]");
    check_near(l_ap->num[2].real(), 1.0, 1e-14, "latc2tf allpass num[2]");

    const keel::c64 v_arr[3] = {keel::c64(1.0, 0.0), keel::c64(2.0, 0.0), keel::c64(3.0, 0.0)};
    auto l_lad = stem::poly::latc2tf_ladder(k_arr, v_arr);
    check(l_lad.is_ok() && l_lad->num.size() == 3 && l_lad->den.size() == 3, "latc2tf_ladder ok");
    // B0=[1], B1=[0.5, 1], B2=[-0.25, 0.375, 1] -> 1*[1] + 2*[0.5, 1] + 3*[-0.25, 0.375, 1] = [1.25, 3.125, 3]
    check_near(l_lad->num[0].real(), 1.25, 1e-14, "latc2tf_ladder num[0]");
    check_near(l_lad->num[1].real(), 3.125, 1e-14, "latc2tf_ladder num[1]");
    check_near(l_lad->num[2].real(), 3.0, 1e-14, "latc2tf_ladder num[2]");
}

void test_wave3b2_poly() {
    // roots magnitude-descending order: (s-3)(s-2)(s-1) = s^3 - 6s^2 + 11s - 6
    const keel::f64 rc[4] = {1.0, -6.0, 11.0, -6.0};
    auto rr = stem::poly::roots(rc);
    check(rr.is_ok() && rr->size() == 3, "roots count 3");
    check_near((*rr)[0].real(), 3.0, 1e-12, "roots[0] == 3");
    check_near((*rr)[1].real(), 2.0, 1e-12, "roots[1] == 2");
    check_near((*rr)[2].real(), 1.0, 1e-12, "roots[2] == 1");

    // polyfit_with_stats QR sign convention (negative diagonal of R)
    const keel::f64 xq[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    const keel::f64 yq[5] = {2.1, 3.9, 6.2, 8.0, 9.9};
    auto pfs = stem::poly::polyfit_with_stats(xq, yq, 1, false);
    check(pfs.is_ok() && pfs->coeffs.size() == 2 && pfs->r.size() == 4, "polyfit_with_stats qr ok");
    check(pfs->r[0] < 0.0 && pfs->r[3] < 0.0, "polyfit_with_stats QR diagonal negative");
    check_near(pfs->df, 3.0, 1e-14, "polyfit_with_stats df == 3");
    check(pfs->normr > 0.0, "polyfit_with_stats normr > 0");

    // inv_residue simple and repeated poles + custom tol
    const keel::c64 r_s[2] = {keel::c64(2.0, 0.0), keel::c64(-1.0, 0.0)};
    const keel::c64 p_s[2] = {keel::c64(-1.0, 0.0), keel::c64(-2.0, 0.0)};
    const keel::c64 k_s[1] = {keel::c64(3.0, 0.0)};
    auto ir = stem::poly::inv_residue(r_s, p_s, k_s);
    check(ir.is_ok() && ir->b.size() == 3 && ir->a.size() == 3, "inv_residue simple ok");
    check_near(ir->b[0].real(), 3.0, 1e-12, "inv_residue b[0]");
    check_near(ir->b[1].real(), 10.0, 1e-12, "inv_residue b[1]");
    check_near(ir->b[2].real(), 9.0, 1e-12, "inv_residue b[2]");
    check_near(ir->a[0].real(), 1.0, 1e-12, "inv_residue a[0]");
    check_near(ir->a[1].real(), 3.0, 1e-12, "inv_residue a[1]");
    check_near(ir->a[2].real(), 2.0, 1e-12, "inv_residue a[2]");

    // Repeated pole: 0/(s+1) + 1/(s+1)^2 = 1/(s^2 + 2s + 1)
    const keel::c64 r_rep[2] = {keel::c64(0.0, 0.0), keel::c64(1.0, 0.0)};
    const keel::c64 p_rep[2] = {keel::c64(-1.0, 0.0), keel::c64(-1.0, 0.0)};
    auto ir_rep = stem::poly::inv_residue(r_rep, p_rep, {}, nullptr, 1e-4);
    check(ir_rep.is_ok() && ir_rep->b.size() == 1 && ir_rep->a.size() == 3, "inv_residue repeated ok");
    check_near(ir_rep->b[0].real(), 1.0, 1e-12, "inv_residue rep b[0]");
    check_near(ir_rep->a[1].real(), 2.0, 1e-12, "inv_residue rep a[1]");

    // inv_residuez roundtrip with residuez
    const keel::f64 bz[3] = {1.0, 2.0, 0.5};
    const keel::f64 az[3] = {1.0, -0.75, 0.125};
    auto fz = stem::poly::residuez(bz, az);
    check(fz.is_ok(), "residuez forward ok");
    keel::Array<keel::c64> kz(fz->k.size());
    for (keel::usize i = 0; i < fz->k.size(); ++i) kz[i] = keel::c64(fz->k[i], 0.0);
    auto iz = stem::poly::inv_residuez(fz->r.as_ref(), fz->p.as_ref(), kz.as_ref());
    check(iz.is_ok() && iz->b.size() == 3 && iz->a.size() == 3, "inv_residuez roundtrip sizes");
    for (keel::usize i = 0; i < 3; ++i) {
        check_near(iz->b[i].real(), bz[i], 1e-11, "inv_residuez b roundtrip");
        check_near(iz->a[i].real(), az[i], 1e-11, "inv_residuez a roundtrip");
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && keel::StringRef(argv[1]) == "--dump-ref") {
        dump_reference();
        return 0;
    }
    test_roots_and_expand();
    test_arith_and_calculus();
    test_polyfit_and_pade();
    test_residue_and_residuez();
    test_deriv_product_and_tf_zp();
    test_polyfit_stats_polyval_delta_and_latc2tf();
    test_wave3b2_poly();
    if (g_failures == 0) {
        keel::println("ALL stem::poly TESTS PASSED");
        return 0;
    }
    keel::eprintln("%d FAILURE(S)", g_failures);
    return 1;
}
