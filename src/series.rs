//! Series approximation for the deep-zoom skip (SPEC 3.5, tier C, integer `p`).
//!
//! At extreme zoom the first thousands of per-pixel delta iterations are nearly
//! identical across the image, so instead of iterating each pixel from `d_0 = 0`
//! we approximate the delta directly as a truncated power series in the pixel's
//! initial offset `dc`:
//!
//! ```text
//! d_n ~= A_n*dc + B_n*dc^2 + C_n*dc^3
//! ```
//!
//! The coefficients `A_n, B_n, C_n` are complex and follow recurrences derived
//! from the integer-power perturbation map `d_{n+1} = sum_{j=1..p} C(p,j)
//! Z_n^{p-j} d_n^j + dc` by matching powers of `dc` (dropping order >= 4):
//!
//! ```text
//! A_{n+1} = 1 + p*Z_n^{p-1}*A_n
//! B_{n+1} =     p*Z_n^{p-1}*B_n + C(p,2)*Z_n^{p-2}*A_n^2
//! C_{n+1} =     p*Z_n^{p-1}*C_n + C(p,2)*Z_n^{p-2}*2*A_n*B_n + C(p,3)*Z_n^{p-3}*A_n^3
//! ```
//!
//! For `p = 2` this reduces to `A'=2*Z*A+1`, `B'=2*Z*B+A^2`, `C'=2*Z*C+2*A*B`.
//!
//! The skip iteration `n_skip` is the largest `n` for which the truncated tail
//! (proxied by the last retained term `|C_n|*r^3`) stays negligible against the
//! leading term `|A_n|*r` over the image region radius `r = max|dc|`. Each GPU
//! pixel then seeds `d = A*dc + B*dc^2 + C*dc^3` at iteration `n_skip` and
//! iterates the exact perturbation kernel from there, so SA only ever *skips*
//! agreed-upon early iterations -- it is an optimization, not a new answer.
//!
//! Integer `p` only: the fractional/complex delta has no finite binomial (and no
//! finite-order series), so those powers stay on plain tier B (SPEC 3.5).

use crate::formula::Formula;
use crate::reference::ReferenceOrbit;

/// Relative truncation tolerance for the skip test: the third-order series term
/// must be at least `1/SA_TOL` times smaller than the leading term. Conservative
/// (guarantees the dropped order-4+ tail is far smaller still), so an SA-seeded
/// pixel reproduces the plain tier-B delta.
const SA_TOL: f64 = 1.0e-10;

/// Minimum skip to bother with. Below this the reference upload + coefficient
/// work is not worth it and SA is a no-op (plain tier B runs).
const MIN_SKIP: usize = 8;

/// Series-approximation coefficients evaluated at the chosen skip iteration
/// (SPEC 3.5). Complex `f64`; converted to floatexp for GPU upload by the
/// renderer. `d(dc) ~= a*dc + b*dc^2 + c*dc^3` seeds each pixel at `n_skip`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeriesApprox {
    pub n_skip: usize,
    pub a: (f64, f64),
    pub b: (f64, f64),
    pub c: (f64, f64),
}

type C = (f64, f64);

fn cadd(a: C, b: C) -> C {
    (a.0 + b.0, a.1 + b.1)
}

fn cmul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn cscale(s: f64, a: C) -> C {
    (s * a.0, s * a.1)
}

fn cabs(a: C) -> f64 {
    a.0.hypot(a.1)
}

/// Integer complex power `z^k` (`k >= 0`) by repeated multiply; `k == 0` is `1`.
fn cpow_u(z: C, k: u32) -> C {
    let mut acc = (1.0, 0.0);
    for _ in 0..k {
        acc = cmul(acc, z);
    }
    acc
}

/// Advance `(A, B, C)` one step of the integer-`p` coefficient recurrence using
/// reference value `z = Z_n`. `bin2 = C(p,2)`, `bin3 = C(p,3)`.
fn step(z: C, p: f64, bin2: f64, bin3: f64, kp: u32, a: C, b: C, c: C) -> (C, C, C) {
    let zp1 = cpow_u(z, kp - 1);
    let zp2 = cpow_u(z, kp - 2);
    let a2 = cmul(a, a);
    let a_next = cadd((1.0, 0.0), cscale(p, cmul(zp1, a)));
    let b_next = cadd(cscale(p, cmul(zp1, b)), cscale(bin2, cmul(zp2, a2)));
    let mut c_next = cadd(
        cscale(p, cmul(zp1, c)),
        cscale(2.0 * bin2, cmul(zp2, cmul(a, b))),
    );
    if kp >= 3 {
        let zp3 = cpow_u(z, kp - 3);
        let a3 = cmul(a2, a);
        c_next = cadd(c_next, cscale(bin3, cmul(zp3, a3)));
    }
    (a_next, b_next, c_next)
}

impl SeriesApprox {
    /// Coefficients `(A_n, B_n, C_n)` at iteration `n` for integer power `kp`,
    /// with `A_0 = B_0 = C_0 = 0` (since `d_0 = 0`). Exposed for testing the
    /// recurrence directly, independent of the skip-selection heuristic.
    pub fn coeffs_at(orbit: &ReferenceOrbit, kp: u32, n: usize) -> (C, C, C) {
        let bin2 = f64::from(kp * (kp - 1) / 2);
        let bin3 = if kp >= 3 {
            f64::from(kp * (kp - 1) * (kp - 2) / 6)
        } else {
            0.0
        };
        let p = f64::from(kp);
        let mut a = (0.0, 0.0);
        let mut b = (0.0, 0.0);
        let mut c = (0.0, 0.0);
        for k in 0..n {
            let z = (orbit.z_re[k], orbit.z_im[k]);
            let (a2, b2, c2) = step(z, p, bin2, bin3, kp, a, b, c);
            a = a2;
            b = b2;
            c = c2;
        }
        (a, b, c)
    }

    /// Compute the SA coefficients and skip iteration for integer power `kp`
    /// over an image region of complex radius `r = max|dc|`. `None` when no
    /// worthwhile skip exists (shallow zoom / short orbit) so the caller falls
    /// back to plain tier B (SA is a no-op there).
    pub fn compute(orbit: &ReferenceOrbit, kp: u32, r: f64, tol: f64) -> Option<SeriesApprox> {
        if kp < 2 || orbit.len() < 2 {
            return None;
        }
        let bin2 = f64::from(kp * (kp - 1) / 2);
        let bin3 = if kp >= 3 {
            f64::from(kp * (kp - 1) * (kp - 2) / 6)
        } else {
            0.0
        };
        let p = f64::from(kp);
        let r3 = r * r * r;
        let mut a = (0.0, 0.0);
        let mut b = (0.0, 0.0);
        let mut c = (0.0, 0.0);
        let mut best: Option<SeriesApprox> = None;
        // Coefficients for d_{n+1} come from Z_n; keep n_skip < len so the seeded
        // reference index Z_{n_skip} exists for the GPU to iterate from.
        for n in 0..orbit.len() {
            let z = (orbit.z_re[n], orbit.z_im[n]);
            let (a2, b2, c2) = step(z, p, bin2, bin3, kp, a, b, c);
            a = a2;
            b = b2;
            c = c2;
            let idx = n + 1;
            if idx >= orbit.len() {
                break;
            }
            let term_a = cabs(a) * r;
            let term_c = cabs(c) * r3;
            // Third-order term negligible against the leading term -> the dropped
            // order-4+ tail is far smaller still, so the series is safe to seed.
            if term_a.is_finite() && term_c.is_finite() && term_c <= tol * term_a {
                best = Some(SeriesApprox {
                    n_skip: idx,
                    a,
                    b,
                    c,
                });
            } else {
                break;
            }
        }
        match best {
            Some(sa) if sa.n_skip >= MIN_SKIP => Some(sa),
            _ => None,
        }
    }

    /// Convenience wrapper for a rendered view: formula + integer-`p` gate +
    /// image-radius computation. `None` for any non-power [`Formula`] (the
    /// abs-folds are non-holomorphic, so there is no finite-order series --
    /// FORMULAS.md Tier 1), for fractional/complex `p` (SA is integer-only,
    /// SPEC 3.5), or when no worthwhile skip exists.
    pub fn for_view(
        orbit: &ReferenceOrbit,
        p_re: f64,
        p_im: f64,
        scale: f64,
        width: u32,
        height: u32,
        formula: Formula,
        ref_off_re: f64,
        ref_off_im: f64,
    ) -> Option<SeriesApprox> {
        if !formula.is_power() || p_im != 0.0 || p_re < 2.0 || p_re.fract() != 0.0 {
            return None;
        }
        let kp = p_re as u32;
        // Max |dc| over the frame, measured from the reference point (which may
        // sit off the view centre by `ref_off`, reference-point selection): a
        // corner's dc is pixel_off + (centre - ref), so the region radius grows
        // by |ref_off| along each axis.
        let r = (0.5 * width as f64 * scale + ref_off_re.abs())
            .hypot(0.5 * height as f64 * scale + ref_off_im.abs());
        // Past ~1e300 zoom the f64 `scale` underflows to 0 (the CPU scale is
        // floatexp, but SA coefficients are f64, good only to ~1e100 anyway):
        // decline rather than divide by a zero radius (SA is a no-op there).
        if !(r > 0.0) || !r.is_finite() {
            return None;
        }
        Self::compute(orbit, kp, r, SA_TOL)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::HpComplex;

    const PREC: usize = 256;

    fn close(a: C, b: C, tol: f64) -> bool {
        (a.0 - b.0).abs() <= tol * b.0.abs().max(1.0)
            && (a.1 - b.1).abs() <= tol * b.1.abs().max(1.0)
    }

    /// Independent hand recurrence for p=2 (the classic SFT coefficients), used
    /// as the oracle for the general-p implementation.
    fn hand_p2(orbit: &ReferenceOrbit, n: usize) -> (C, C, C) {
        let mut a = (0.0, 0.0);
        let mut b = (0.0, 0.0);
        let mut c = (0.0, 0.0);
        for k in 0..n {
            let z = (orbit.z_re[k], orbit.z_im[k]);
            let two_z = cscale(2.0, z);
            let a_next = cadd((1.0, 0.0), cmul(two_z, a));
            let b_next = cadd(cmul(two_z, b), cmul(a, a));
            let c_next = cadd(cmul(two_z, c), cscale(2.0, cmul(a, b)));
            a = a_next;
            b = b_next;
            c = c_next;
        }
        (a, b, c)
    }

    /// Independent hand recurrence for p=3 by matching powers of dc in
    /// (Z+d)^3 - Z^3 = 3 Z^2 d + 3 Z d^2 + d^3.
    fn hand_p3(orbit: &ReferenceOrbit, n: usize) -> (C, C, C) {
        let mut a = (0.0, 0.0);
        let mut b = (0.0, 0.0);
        let mut c = (0.0, 0.0);
        for k in 0..n {
            let z = (orbit.z_re[k], orbit.z_im[k]);
            let z2 = cmul(z, z);
            let a2 = cmul(a, a);
            // A' = 1 + 3 Z^2 A
            let a_next = cadd((1.0, 0.0), cscale(3.0, cmul(z2, a)));
            // B' = 3 Z^2 B + 3 Z A^2
            let b_next = cadd(cscale(3.0, cmul(z2, b)), cscale(3.0, cmul(z, a2)));
            // C' = 3 Z^2 C + 3 Z (2 A B) + 1 * A^3
            let c_next = cadd(
                cadd(cscale(3.0, cmul(z2, c)), cscale(6.0, cmul(z, cmul(a, b)))),
                cmul(a2, a),
            );
            a = a_next;
            b = b_next;
            c = c_next;
        }
        (a, b, c)
    }

    /// Iterate the true integer-p perturbation delta for a concrete `dc`, the
    /// exact recurrence the GPU kernel runs (f64, no rebasing needed early).
    fn true_delta(orbit: &ReferenceOrbit, kp: u32, dc: C, n: usize) -> C {
        let mut d = (0.0, 0.0);
        for k in 0..n {
            let z = (orbit.z_re[k], orbit.z_im[k]);
            // d' = dc + sum_{j=1..kp} C(kp,j) Z^{kp-j} d^j
            let mut acc = dc;
            let mut dj = (1.0, 0.0);
            for j in 1..=kp {
                dj = cmul(dj, d);
                let coeff = binom(kp, j);
                let zpow = cpow_u(z, kp - j);
                acc = cadd(acc, cscale(coeff, cmul(zpow, dj)));
            }
            d = acc;
        }
        d
    }

    fn binom(n: u32, k: u32) -> f64 {
        let mut num = 1.0;
        let mut den = 1.0;
        for i in 1..=k {
            num *= (n - k + i) as f64;
            den *= i as f64;
        }
        num / den
    }

    fn orbit_at(re: f64, im: f64, max_iter: usize, p: f64) -> ReferenceOrbit {
        let c = HpComplex::from_f64_parts(re, im, PREC);
        ReferenceOrbit::compute(&c, max_iter, p, 0.0, Formula::PowerMandelbrot)
    }

    #[test]
    fn coeffs_first_step_is_dc_only() {
        // d_1 = dc for every c (d_0 = 0), so A_1 = 1, B_1 = C_1 = 0 exactly,
        // for any integer power. Guards the recurrence seeding.
        for &p in &[2u32, 3, 5] {
            let orbit = orbit_at(-0.5, 0.0, 64, p as f64);
            let (a, b, c) = SeriesApprox::coeffs_at(&orbit, p, 1);
            assert!(close(a, (1.0, 0.0), 1e-12), "p={p} A_1={a:?}");
            assert!(close(b, (0.0, 0.0), 1e-12), "p={p} B_1={b:?}");
            assert!(close(c, (0.0, 0.0), 1e-12), "p={p} C_1={c:?}");
        }
    }

    #[test]
    fn coeffs_p2_match_hand_recurrence() {
        // The general-p coefficient recurrence must reproduce the classic p=2
        // SFT coefficients for several iterations at a boundary-adjacent centre.
        let orbit = orbit_at(-0.743_643_9, 0.131_825_9, 200, 2.0);
        for &n in &[2usize, 5, 20, 60] {
            let got = SeriesApprox::coeffs_at(&orbit, 2, n);
            let want = hand_p2(&orbit, n);
            assert!(
                close(got.0, want.0, 1e-9),
                "n={n} A {:?} vs {:?}",
                got.0,
                want.0
            );
            assert!(
                close(got.1, want.1, 1e-9),
                "n={n} B {:?} vs {:?}",
                got.1,
                want.1
            );
            assert!(
                close(got.2, want.2, 1e-9),
                "n={n} C {:?} vs {:?}",
                got.2,
                want.2
            );
        }
    }

    #[test]
    fn coeffs_p3_match_hand_recurrence() {
        // Same for p=3, exercising the Z^{p-2}/Z^{p-3} terms that vanish at p=2.
        let orbit = orbit_at(0.385, 0.02, 200, 3.0);
        for &n in &[2usize, 5, 20, 50] {
            let got = SeriesApprox::coeffs_at(&orbit, 3, n);
            let want = hand_p3(&orbit, n);
            assert!(
                close(got.0, want.0, 1e-8),
                "n={n} A {:?} vs {:?}",
                got.0,
                want.0
            );
            assert!(
                close(got.1, want.1, 1e-8),
                "n={n} B {:?} vs {:?}",
                got.1,
                want.1
            );
            assert!(
                close(got.2, want.2, 1e-8),
                "n={n} C {:?} vs {:?}",
                got.2,
                want.2
            );
        }
    }

    #[test]
    fn series_predicts_true_delta_at_skip() {
        // The core validity guarantee: at the chosen n_skip, the series
        // A*dc + B*dc^2 + C*dc^3 must reproduce the exact perturbation delta
        // iterated n_skip times, for a pixel dc within the image radius. If
        // n_skip were too aggressive the series would diverge from the truth.
        let orbit = orbit_at(-0.743_643_887_037_151, 0.131_825_904_205_33, 4000, 2.0);
        let r = 1.0e-9; // deep-zoom image radius
        let sa = SeriesApprox::compute(&orbit, 2, r, SA_TOL).expect("skip found");
        assert!(sa.n_skip >= MIN_SKIP, "n_skip {} too small", sa.n_skip);
        // Probe a few pixels out to the region radius (corner dc).
        for &(fx, fy) in &[(1.0, 0.0), (0.7, 0.7), (-0.5, 0.8), (0.3, -0.9)] {
            let dc = (fx * r, fy * r);
            let dc2 = cmul(dc, dc);
            let dc3 = cmul(dc2, dc);
            let pred = cadd(cadd(cmul(sa.a, dc), cmul(sa.b, dc2)), cmul(sa.c, dc3));
            let truth = true_delta(&orbit, 2, dc, sa.n_skip);
            let err = cabs((pred.0 - truth.0, pred.1 - truth.1));
            let rel = err / cabs(truth).max(1e-300);
            assert!(
                rel < 1e-6,
                "dc=({fx},{fy}) rel err {rel:e} pred {pred:?} truth {truth:?}"
            );
        }
    }

    #[test]
    fn series_predicts_true_delta_at_skip_p3() {
        // Same core validity check for a non-trivial integer power (p=3).
        let orbit = orbit_at(0.385, 0.0, 4000, 3.0);
        let r = 1.0e-9;
        let sa = SeriesApprox::compute(&orbit, 3, r, SA_TOL).expect("skip found");
        assert!(sa.n_skip >= MIN_SKIP, "p3 n_skip {} too small", sa.n_skip);
        for &(fx, fy) in &[(1.0, 0.0), (0.6, 0.6), (-0.4, 0.8)] {
            let dc = (fx * r, fy * r);
            let dc2 = cmul(dc, dc);
            let dc3 = cmul(dc2, dc);
            let pred = cadd(cadd(cmul(sa.a, dc), cmul(sa.b, dc2)), cmul(sa.c, dc3));
            let truth = true_delta(&orbit, 3, dc, sa.n_skip);
            let err = cabs((pred.0 - truth.0, pred.1 - truth.1));
            let rel = err / cabs(truth).max(1e-300);
            assert!(rel < 1e-6, "p3 dc=({fx},{fy}) rel err {rel:e}");
        }
    }

    #[test]
    fn shallow_zoom_declines_to_skip() {
        // A whole-set frame (huge image radius) has no early iterations that are
        // uniform across pixels, so no worthwhile skip exists -> None (SA is a
        // no-op and plain tier B runs). Guards against seeding garbage when SA
        // does not apply.
        let orbit = orbit_at(-0.5, 0.0, 512, 2.0);
        let r = 2.0; // whole set spans ~3.5 units
        assert_eq!(SeriesApprox::compute(&orbit, 2, r, SA_TOL), None);
    }

    #[test]
    fn for_view_declines_fractional_power() {
        // SA is integer-p only (SPEC 3.5): fractional/complex p must return None
        // so the complex tier-B path is never seeded with an integer series.
        let orbit = orbit_at(0.325, 0.0, 4000, 2.5);
        let scale = (3.5 / 1280.0) / 1.0e8;
        assert_eq!(
            SeriesApprox::for_view(&orbit, 2.5, 0.0, scale, 64, 64, Formula::PowerMandelbrot, 0.0, 0.0),
            None
        );
        assert_eq!(
            SeriesApprox::for_view(&orbit, 2.0, 0.15, scale, 64, 64, Formula::PowerMandelbrot, 0.0, 0.0),
            None
        );
    }

    #[test]
    fn for_view_declines_abs_formula() {
        // Series approximation is holomorphic-power-only (SPEC 3.5): every non-power
        // formula must decline even at a deep integer-p view, so a dedicated kernel
        // is never seeded with a z^2 series (a wrong, non-no-op answer). This
        // includes the Tier 2 maps: Phoenix is second-order (its SA would need a
        // matrix recurrence) and the cubic has no coefficient path -- KISS, decline
        // and run plain tier B. Deep zoom where a power map WOULD skip.
        let orbit = orbit_at(-1.75, 0.02, 4000, 2.0);
        let scale = (3.5 / 1280.0) / 1.0e8;
        for f in [
            Formula::BurningShip,
            Formula::Tricorn,
            Formula::Celtic,
            Formula::Buffalo,
            Formula::Heart,
            Formula::Perpendicular,
            Formula::Phoenix,
            Formula::Polynomial,
        ] {
            assert_eq!(
                SeriesApprox::for_view(&orbit, 2.0, 0.0, scale, 64, 64, f, 0.0, 0.0),
                None,
                "{f:?} must decline SA"
            );
        }
        // Sanity: the same holomorphic view DOES find a skip, so the gate above is
        // formula-driven, not a vacuously-shallow view.
        assert!(
            SeriesApprox::for_view(&orbit, 2.0, 0.0, scale, 64, 64, Formula::PowerMandelbrot, 0.0, 0.0)
                .is_some(),
            "power map should skip at this depth"
        );
    }
}
