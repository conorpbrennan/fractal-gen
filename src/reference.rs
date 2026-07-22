//! High-precision reference orbit for perturbation deep zoom (SPEC 3.3-3.4).
//!
//! Perturbation computes one high-precision reference orbit `Z_n` at the view
//! centre on the CPU, so every GPU pixel can iterate a small delta `d_n` in low
//! precision (`d_{n+1} = 2*Z_n*d_n + d_n^2 + dc` for `p = 2`). This module owns
//! the CPU side: an arbitrary-precision complex type (`HpComplex`, backed by
//! astro-float) and the `p = 2` orbit `Z_{n+1} = Z_n^2 + C`.
//!
//! astro-float is pure Rust (no GMP/MPFR C toolchain), builds on this
//! windows-msvc target, and the same backend targets WASM later (SPEC 5).

use std::cell::RefCell;

use astro_float::{BigFloat, Consts, Radix, RoundingMode};

use crate::formula::{Formula, POLY_K};

const RM: RoundingMode = RoundingMode::ToEven;

/// Bailout radius squared for the reference orbit (SPEC 3.1, `R = 2^8`).
const BAILOUT2: f64 = 256.0 * 256.0;

// --- Tier 3 rational-map constants (FORMULAS.md Tier 3). Mirrored as literals in
// shaders/solve.wgsl; keep the two in sync so the CPU oracle and GPU kernel
// classify pixels identically. -------------------------------------------------
/// Nova / Magnet convergence threshold: the squared step `|z_{n+1} - z_n|^2`
/// below which the orbit is judged to have converged to a fixed point. Coarse
/// enough that the f32 GPU kernel reaches it (a `~1e-5` step is well above the
/// f32 epsilon at unit magnitude), fine enough to trace the basin filaments.
const CONV_EPS2: f64 = 1.0e-10;
/// Squared magnitude of the Newton/Magnet denominator below which we are at a
/// pole (`z -> 0` for Nova, `2z+c-2 -> 0` for Magnet): the rational step blows
/// up, so the pixel is declared non-convergent (interior / black) rather than
/// dividing by ~0.
const POLE_EPS2: f64 = 1.0e-16;
/// Squash constant for the Nova smooth convergence sub-count `s = n/(n+K)`, which
/// maps the (unbounded) continuous convergence count into `[0, 1)` so it fits
/// inside one root's colour band. Larger `K` = gentler gradient.
const NOVA_SQUASH_K: f64 = 8.0;
/// Tier 4 transcendental escape thresholds (FORMULAS.md Tier 4). These maps have
/// UNBOUNDED orbits and NO finite `|z| > R` escape radius, so escape is detected
/// on the direction the map blows up: `|Im z|` for `c*sin(z)` (sin/cos grow like
/// `e^|Im z|`) and `Re z` for `c*exp(z)`. Mirrored as literals in
/// `shaders/solve.wgsl`; keep the two in sync so CPU oracle and GPU kernel
/// classify pixels identically. `50` is well below the `f32` overflow of the next
/// iterate (`e^50 ~ 5e21`, times `|c|`, stays under `f32::MAX ~ 3.4e38`).
const SIN_IM_BAILOUT: f64 = 50.0;
const EXP_RE_BAILOUT: f64 = 50.0;

thread_local! {
    // astro-float renders a BigFloat to a decimal string only with a constants
    // cache; that string is the only public path back to f64. One cache per
    // thread, created lazily on first downcast.
    static CONSTS: RefCell<Consts> =
        RefCell::new(Consts::new().expect("astro-float constant cache"));
}

/// Downcast a `BigFloat` to `f64`. astro-float exposes no public `to_f64`, so we
/// round-trip through its decimal representation (correctly rounded both ways).
/// Reference values are bounded (`|Z_n| <= R`), so f64 range is never an issue.
fn bf_to_f64(x: &BigFloat) -> f64 {
    CONSTS.with(|c| match x.format(Radix::Dec, RM, &mut c.borrow_mut()) {
        Ok(s) => s.replace('_', "").parse::<f64>().unwrap_or(f64::NAN),
        Err(_) => f64::NAN,
    })
}

/// Build the BigFloat `off * scale` (= `off * mantissa * 2^exp`) at precision
/// `p`. `off * mantissa` is an O(1) `f64` product (kept exact to ~52 bits), then
/// the floatexp exponent is folded in by shifting the BigFloat's binary exponent
/// -- exact, and it never underflows the way `off * scale.to_f64()` would.
fn scaled_bf(off: f64, scale: &FloatExp, p: usize) -> BigFloat {
    if off == 0.0 || scale.mantissa == 0.0 {
        return BigFloat::from_f64(0.0, p);
    }
    let mut b = BigFloat::from_f64(off * scale.mantissa, p);
    if let Some(e) = b.exponent() {
        b.set_exponent(e.saturating_add(scale.exp));
    }
    b
}

/// Downcast a `BigFloat` to [`FloatExp`]. astro-float stores a normalized
/// fraction plus a binary exponent, so removing the exponent (`set_exponent(0)`)
/// yields a fraction downcastable to `f64` even when the value is far below the
/// `f64` range; the exponent is then folded back into the floatexp.
fn bf_to_floatexp(x: &BigFloat) -> FloatExp {
    let Some(e) = x.exponent() else {
        return FloatExp {
            mantissa: 0.0,
            exp: 0,
        };
    };
    if x.is_zero() {
        return FloatExp {
            mantissa: 0.0,
            exp: 0,
        };
    }
    let mut frac = x.clone();
    frac.set_exponent(0);
    // frac is now O(1); renormalize its f64 downcast into [0.5, 1) and fold that
    // exponent into e (robust to astro-float's fraction convention).
    FloatExp::from_f64(bf_to_f64(&frac)).ldexp(e)
}

/// A complex number held at a fixed working precision (in bits).
#[derive(Clone, Debug)]
pub struct HpComplex {
    re: BigFloat,
    im: BigFloat,
    prec: usize,
}

impl HpComplex {
    /// Build from `f64` parts at `prec` bits of working precision.
    pub fn from_f64_parts(re: f64, im: f64, prec: usize) -> Self {
        Self {
            re: BigFloat::from_f64(re, prec),
            im: BigFloat::from_f64(im, prec),
            prec,
        }
    }

    /// Add small `f64` offsets at the full working precision. This is the centre
    /// update path for pan/zoom: the offset is representable in `f64`, but adding
    /// it must not round away the deep digits already held in the centre.
    pub fn add_f64(&mut self, dre: f64, dim: f64) {
        let p = self.prec;
        self.re = self.re.add(&BigFloat::from_f64(dre, p), p, RM);
        self.im = self.im.add(&BigFloat::from_f64(dim, p), p, RM);
    }

    /// Downcast both parts to `f64` (for shallow display and dc-origin upload).
    pub fn to_f64_parts(&self) -> (f64, f64) {
        (bf_to_f64(&self.re), bf_to_f64(&self.im))
    }

    /// Add a floatexp-scaled offset `(off_re, off_im) * scale` at full working
    /// precision. This is the deep-zoom analogue of [`Self::add_f64`]: past
    /// ~1e300 zoom `off * scale.to_f64()` underflows `f64` to zero, so `add_f64`
    /// could not move the centre at all; `add_scaled` builds the offset from the
    /// floatexp mantissa and folds the exponent in exactly (astro-float's
    /// exponent range is effectively unbounded), so the centre still shifts.
    pub fn add_scaled(&mut self, off_re: f64, off_im: f64, scale: &FloatExp) {
        let p = self.prec;
        self.re = self.re.add(&scaled_bf(off_re, scale, p), p, RM);
        self.im = self.im.add(&scaled_bf(off_im, scale, p), p, RM);
    }

    /// Downcast both parts to [`FloatExp`], which (unlike `f64`) can represent
    /// magnitudes far below ~1e-308. The inverse-side read for [`Self::add_scaled`].
    pub fn to_floatexp_parts(&self) -> (FloatExp, FloatExp) {
        (bf_to_floatexp(&self.re), bf_to_floatexp(&self.im))
    }

    /// Working precision in bits.
    pub fn prec(&self) -> usize {
        self.prec
    }

    /// Raise (or lower) the working precision. astro-float carries the full
    /// mantissa, so raising pads with zeros and loses nothing; the new precision
    /// governs subsequent arithmetic (orbit / centre updates). Used by the view
    /// to make centre precision track zoom depth (M4).
    pub fn set_prec(&mut self, prec: usize) {
        self.prec = prec;
    }

    /// Principal-branch complex power `self^(p_re + p_im*i)` at the working
    /// precision. Integer real powers are exact (repeated multiply); other powers
    /// use `exp(p * log self)`. Used by the reference orbit and as an oracle.
    pub fn powc(&self, p_re: f64, p_im: f64) -> Self {
        let (re, im) = match integer_power_of(p_re, p_im) {
            Some(k) => hp_cpow_int(&self.re, &self.im, k, self.prec),
            None => hp_cpow_c(&self.re, &self.im, p_re, p_im, self.prec),
        };
        Self {
            re,
            im,
            prec: self.prec,
        }
    }
}

/// Split an `f64` into a normalized mantissa and a binary exponent:
/// `x == m * 2^e` with `|m|` in `[0.5, 1)` (0 for `x == 0`). Mirrors C `frexp`.
/// Subnormal-safe. Non-finite inputs return `(x, 0)`.
pub fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    if !x.is_normal() {
        // Subnormal: scale into the normal range, then correct the exponent.
        let (m, e) = frexp(x * (1u64 << 54) as f64);
        return (m, e - 54);
    }
    let bits = x.to_bits();
    // IEEE-754 f64: value = 1.frac * 2^(stored_exp - 1023). frexp wants m in
    // [0.5, 1) = 1.frac * 2^-1, i.e. stored_exp forced to 1022, and returns
    // e = (stored_exp - 1023) + 1 = stored_exp - 1022.
    let stored_exp = ((bits >> 52) & 0x7ff) as i32;
    let e = stored_exp - 1022;
    let m_bits = (bits & !(0x7ffu64 << 52)) | (1022u64 << 52);
    (f64::from_bits(m_bits), e)
}

/// Convert an `f64` to floatexp with a double-float mantissa:
/// returns `([m_hi, m_lo], e)` so that `(m_hi + m_lo) * 2^e == x` and the
/// mantissa carries ~48 bits. The GPU tier-B delta needs the extended `i32`
/// exponent range (SPEC 3.6) so `scale`/`dc` do not underflow past ~1e35.
pub fn f64_to_floatexp(x: f64) -> ([f32; 2], i32) {
    let (m, e) = frexp(x);
    (split_f64(m), e)
}

/// Extended-range scalar `value = mantissa * 2^exp` (SPEC 3.6), with `mantissa`
/// an `f64` normalized to `[0.5, 1)` (or exactly `0`) and `exp` an `i32`. This is
/// the CPU-side analogue of the GPU floatexp delta: it decouples `scale` from
/// `f64`'s ~1e-308 underflow so views past ~1e300 zoom keep a representable scale
/// where a plain `f64` scale would collapse to zero (killing every pixel's `dc`).
/// The `f64` mantissa carries the full ~15-digit precision `scale` ever needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatExp {
    pub mantissa: f64,
    pub exp: i32,
}

impl FloatExp {
    /// Normalize `x` into `mantissa * 2^exp` with `|mantissa|` in `[0.5, 1)`.
    pub fn from_f64(x: f64) -> Self {
        let (mantissa, exp) = frexp(x);
        Self { mantissa, exp }
    }

    /// Reconstruct the `f64` value, saturating to `0`/`inf` outside `f64` range
    /// (only used for shallow display / in-range `dc`, where the value is finite).
    pub fn to_f64(self) -> f64 {
        if self.mantissa == 0.0 {
            0.0
        } else if self.exp > 1023 {
            self.mantissa * f64::INFINITY
        } else if self.exp < -1074 {
            0.0
        } else {
            self.mantissa * 2f64.powi(self.exp)
        }
    }

    /// Multiply by an `f64` factor (renormalizing). Used by interactive zoom.
    pub fn mul_f64(self, f: f64) -> Self {
        if self.mantissa == 0.0 || f == 0.0 {
            return Self {
                mantissa: 0.0,
                exp: 0,
            };
        }
        let (m, e) = frexp(self.mantissa * f);
        Self {
            mantissa: m,
            exp: e + self.exp,
        }
    }

    /// Multiply by `2^k` (exact: only the exponent moves).
    pub fn ldexp(self, k: i32) -> Self {
        if self.mantissa == 0.0 {
            self
        } else {
            Self {
                mantissa: self.mantissa,
                exp: self.exp.saturating_add(k),
            }
        }
    }

    /// `log10` of the value (finite at any depth, unlike `to_f64().log10()`).
    pub fn log10(self) -> f64 {
        self.mantissa.log10() + self.exp as f64 * std::f64::consts::LOG10_2
    }

    /// Split into the GPU floatexp form: a double-float `f32` mantissa pair plus
    /// the `i32` exponent, matching `shaders/solve.wgsl`'s `FE` (SPEC 3.6). The
    /// mantissa is already in `[0.5, 1)`, so this only splits it hi/lo.
    pub fn to_floatexp_df(self) -> ([f32; 2], i32) {
        (split_f64(self.mantissa), self.exp)
    }

    /// The scale `default_scale * 10^(-zoom_log10)`, computed in floatexp so it
    /// never underflows. Lets a caller frame a view at any zoom depth (including
    /// past ~1e300 where the equivalent `f64` scale is zero).
    pub fn from_default_zoom(default_scale: f64, zoom_log10: f64) -> Self {
        // scale = default * 2^(-zoom * log2 10). Split the power of two into an
        // integer part (folded into exp) and a fractional part (a [1,2) factor).
        let bits = -zoom_log10 * std::f64::consts::LOG2_10;
        let e = bits.floor();
        let frac_mult = 2f64.powf(bits - e);
        Self::from_f64(default_scale * frac_mult).ldexp(e as i32)
    }
}

/// Working precision in bits for a reference orbit at the given zoom depth,
/// `prec ~= ceil(log2(10^zoom)) + 64` guard bits (SPEC 10). Never below 64.
pub fn prec_bits(zoom_log10: f64) -> u32 {
    let mantissa = (zoom_log10.max(0.0) * std::f64::consts::LOG2_10).ceil() as u32;
    mantissa + 64
}

/// The reference orbit `Z_n` at the view centre, downcast to `f64` for GPU
/// upload. `Z_0 = 0`, `Z_{n+1} = Z_n^2 + C`, stopped at bailout or `max_iter`.
pub struct ReferenceOrbit {
    pub z_re: Vec<f64>,
    pub z_im: Vec<f64>,
    /// Per-step power `Z_n^p` (`= Z_{n+1} - C`), the complex/fractional tier-B
    /// delta's leading coefficient (SPEC 3.3). Parallel to `z_re`/`z_im`.
    pub zp_re: Vec<f64>,
    pub zp_im: Vec<f64>,
    /// Previous reference term `Z_{n-1}` (FORMULAS.md Tier 2, Phoenix only; empty
    /// otherwise). `z_prev[n] == Z_{n-1}`, with `z_prev[0] = Z_{-1} = 0`. Phoenix
    /// is second-order (`Z_{n+1} = Z_n^2 + C + p*Z_{n-1}`), so the two-term delta
    /// rebase needs `Z_{m-1}`; this carries it. Uploaded into the second GPU
    /// buffer (the `reference_p` binding, unused by the non-power kernels).
    pub z_prev_re: Vec<f64>,
    pub z_prev_im: Vec<f64>,
}

impl ReferenceOrbit {
    /// Compute the orbit `Z_{n+1} = Z_n^p + C` for centre `center`, up to
    /// `max_iter` points. `p = p_re + p_im*i`. Integer real powers (`p_im == 0`,
    /// `p_re` a whole number `>= 2`) use repeated complex multiply; any other `p`
    /// uses the principal-branch `powc` (`exp(p * log Z)`). The orbit's arithmetic
    /// runs at the centre's working precision; each `Z_n` is stored downcast to
    /// `f64`. Stops early once `|Z_n| > R` (escape). Only integer powers reach the
    /// deep-zoom (tier B) GPU path today; fractional/complex `p` renders via the
    /// direct tier (SPEC 4), so no reference orbit is uploaded for them yet.
    ///
    /// `formula` selects the map (FORMULAS.md Tier 1): [`Formula::PowerMandelbrot`]
    /// uses the `z^p` path above; every abs-fold variant iterates the
    /// folded-quadratic step [`hp_quad_step`] instead (`p` is ignored there).
    pub fn compute(
        center: &HpComplex,
        max_iter: usize,
        p_re: f64,
        p_im: f64,
        formula: Formula,
    ) -> Self {
        let p = center.prec;
        let is_phoenix = formula == Formula::Phoenix;
        let int_k = integer_power_of(p_re, p_im);
        // z_0 is 0 for every map except Nova (relaxed Newton starts at z_0 = 1).
        let (mut zre, mut zim) = match formula {
            Formula::Nova => (BigFloat::from_f64(1.0, p), BigFloat::from_f64(0.0, p)),
            _ => (BigFloat::from_f64(0.0, p), BigFloat::from_f64(0.0, p)),
        };
        // Previous reference term Z_{n-1} (Phoenix's second-order state); Z_{-1} = 0.
        let mut prev_re = BigFloat::from_f64(0.0, p);
        let mut prev_im = BigFloat::from_f64(0.0, p);
        let mut z_re = Vec::with_capacity(max_iter);
        let mut z_im = Vec::with_capacity(max_iter);
        let mut zp_re = Vec::with_capacity(max_iter);
        let mut zp_im = Vec::with_capacity(max_iter);
        let mut z_prev_re: Vec<f64> = Vec::new();
        let mut z_prev_im: Vec<f64> = Vec::new();
        if is_phoenix {
            z_prev_re.reserve(max_iter);
            z_prev_im.reserve(max_iter);
        }

        for _ in 0..max_iter {
            let fre = bf_to_f64(&zre);
            let fim = bf_to_f64(&zim);
            z_re.push(fre);
            z_im.push(fim);
            if is_phoenix {
                // z_prev[n] = Z_{n-1}; the two-term delta rebase reads Z_{m-1}.
                z_prev_re.push(bf_to_f64(&prev_re));
                z_prev_im.push(bf_to_f64(&prev_im));
            }
            // Per-step map output g(Z_n) = Z_{n+1} - C. For the power map this is
            // Z_n^p (repeated multiply for integer k -- k == 2 reproduces the
            // classic re^2-im^2 / 2*re*im step value-for-value -- else powc), and
            // it doubles as the complex kernel's leading coefficient. For the
            // abs-fold formulas it is the folded-quadratic step; for the Tier 2
            // maps it is Z_n^2 + p*Z_{n-1} (Phoenix) or Z_n^2 + k*Z_n^3 (cubic).
            // Rational maps (Tier 3) can hit a pole; their step returns `None`
            // there, which stops the reference orbit (a pole-centred view is
            // degenerate). The `g(Z) + C` maps never fail, hence the `Some`.
            let step = match formula {
                Formula::PowerMandelbrot => Some(match int_k {
                    Some(k) => hp_cpow_int(&zre, &zim, k, p),
                    None => hp_cpow_c(&zre, &zim, p_re, p_im, p),
                }),
                Formula::Phoenix => Some(hp_phoenix_step(
                    &zre, &zim, &prev_re, &prev_im, p_re, p_im, p,
                )),
                Formula::Polynomial => Some(hp_poly_step(&zre, &zim, p)),
                Formula::Nova => hp_nova_step(&zre, &zim, p),
                Formula::Magnet => hp_magnet_step(&zre, &zim, center, p),
                _ => Some(hp_quad_step(&zre, &zim, formula, p)),
            };
            let (pre, pim) = match step {
                Some(v) => v,
                None => break,
            };
            zp_re.push(bf_to_f64(&pre));
            zp_im.push(bf_to_f64(&pim));
            if fre * fre + fim * fim > BAILOUT2 {
                break;
            }
            // Advance Phoenix's previous term before overwriting the current one.
            if is_phoenix {
                prev_re = zre.clone();
                prev_im = zim.clone();
            }
            zre = pre.add(&center.re, p, RM);
            zim = pim.add(&center.im, p, RM);
        }

        Self {
            z_re,
            z_im,
            zp_re,
            zp_im,
            z_prev_re,
            z_prev_im,
        }
    }

    pub fn len(&self) -> usize {
        self.z_re.len()
    }

    pub fn is_empty(&self) -> bool {
        self.z_re.is_empty()
    }

    /// The orbit `Z_n` as `[re_hi, re_lo, im_hi, im_lo]` `f32` quads for GPU
    /// upload: each component is split into a double-float hi/lo pair so tier B
    /// can iterate the delta in ~48-bit precision (M3.4 deep zoom). Plain `f32`
    /// (single hi part) collapses adjacent reference values past ~1e6 zoom.
    pub fn as_df_quads(&self) -> Vec<[f32; 4]> {
        self.z_re
            .iter()
            .zip(&self.z_im)
            .map(|(&re, &im)| {
                let [rhi, rlo] = split_f64(re);
                let [ihi, ilo] = split_f64(im);
                [rhi, rlo, ihi, ilo]
            })
            .collect()
    }

    /// The per-step power `Z_n^p` (`= Z_{n+1} - C`) as double-float `f32` quads
    /// for GPU upload, the leading coefficient of the complex/fractional tier-B
    /// delta `d' = Z_m^p * expm1(p*log1p(d/Z_m)) + dc` (SPEC 3.3). Storing it
    /// precomputed at the reference's working precision keeps the delta accurate:
    /// an in-shader f32 `pow` would inject ~1e-7 relative error every iteration.
    /// Parallel to [`Self::as_df_quads`] (one entry per stored `Z_n`).
    pub fn as_zpow_df_quads(&self) -> Vec<[f32; 4]> {
        self.zp_re
            .iter()
            .zip(&self.zp_im)
            .map(|(&re, &im)| {
                let [rhi, rlo] = split_f64(re);
                let [ihi, ilo] = split_f64(im);
                [rhi, rlo, ihi, ilo]
            })
            .collect()
    }

    /// The previous reference term `Z_{n-1}` as double-float `f32` quads (Phoenix
    /// Tier 2). Parallel to [`Self::as_df_quads`]; `Z_{-1} = 0` at index 0. The
    /// two-term perturbation rebase reads this as `Z_{m-1}`.
    pub fn as_zprev_df_quads(&self) -> Vec<[f32; 4]> {
        self.z_prev_re
            .iter()
            .zip(&self.z_prev_im)
            .map(|(&re, &im)| {
                let [rhi, rlo] = split_f64(re);
                let [ihi, ilo] = split_f64(im);
                [rhi, rlo, ihi, ilo]
            })
            .collect()
    }

    /// Quads for the second GPU storage buffer (the `reference_p` binding). Phoenix
    /// reuses it for `Z_{n-1}` (its coupled delta needs the previous reference term
    /// at rebase); every other formula uses `Z_n^p` (the complex-power leading
    /// coefficient, a dummy elsewhere). Centralises the per-formula choice so the
    /// upload call sites stay uniform.
    pub fn second_buffer_quads(&self, formula: Formula) -> Vec<[f32; 4]> {
        if formula == Formula::Phoenix {
            self.as_zprev_df_quads()
        } else {
            self.as_zpow_df_quads()
        }
    }
}

/// True when `p` is a real integer power `>= 2`, which uses the cancellation-free
/// binomial delta on tier B and the exact repeated-multiply (`cpow_int`) on the
/// f32 direct tier. Non-integer `p` runs the `expm1`/`log1p` (tier B) or `cpow_c`
/// (direct) closed forms instead; because the f32 `cpow_c` path is fuzzy,
/// [`select_tier`] engages tier B for non-integer `p` at a much shallower zoom.
pub fn is_integer_power(p_re: f64, p_im: f64) -> bool {
    integer_power_of(p_re, p_im).is_some()
}

/// `Some(k)` when `p` is a real integer power `k >= 2` (the cancellation-free
/// binomial fast path); `None` for fractional or complex `p` (the `powc` path).
fn integer_power_of(p_re: f64, p_im: f64) -> Option<u32> {
    if p_im == 0.0 && p_re >= 2.0 && p_re.fract() == 0.0 {
        Some(p_re as u32)
    } else {
        None
    }
}

/// Principal-branch complex power `(zre + i*zim)^(a + i*b) = exp(p * log z)` at
/// `prec` bits. `z == 0` maps to `0` (valid for `Re(p) > 0`). Built from
/// astro-float `ln`/`exp`/`sin`/`cos` plus [`hp_atan2`]; uses the `CONSTS` cache.
fn hp_cpow_c(zre: &BigFloat, zim: &BigFloat, a: f64, b: f64, prec: usize) -> (BigFloat, BigFloat) {
    let zero = BigFloat::from_f64(0.0, prec);
    let r2 = zre
        .mul(zre, prec, RM)
        .add(&zim.mul(zim, prec, RM), prec, RM);
    if r2.is_zero() {
        return (zero.clone(), zero);
    }
    let a_bf = BigFloat::from_f64(a, prec);
    let b_bf = BigFloat::from_f64(b, prec);
    let half = BigFloat::from_f64(0.5, prec);
    CONSTS.with(|c| {
        let cc = &mut *c.borrow_mut();
        // log z = ln|z| + i*arg z;  ln|z| = 0.5 * ln(r2).
        let ln_r = r2.ln(prec, RM, cc).mul(&half, prec, RM);
        let theta = hp_atan2(zim, zre, prec, cc);
        // p*log z = (a*ln_r - b*theta) + i*(a*theta + b*ln_r).
        let re_arg = a_bf
            .mul(&ln_r, prec, RM)
            .sub(&b_bf.mul(&theta, prec, RM), prec, RM);
        let im_arg = a_bf
            .mul(&theta, prec, RM)
            .add(&b_bf.mul(&ln_r, prec, RM), prec, RM);
        let mag = re_arg.exp(prec, RM, cc);
        let re = mag.mul(&im_arg.cos(prec, RM, cc), prec, RM);
        let im = mag.mul(&im_arg.sin(prec, RM, cc), prec, RM);
        (re, im)
    })
}

/// Complex sine `sin(x + i y) = (sin x cosh y, cos x sinh y)` at `prec` bits, from
/// astro-float `sin`/`cos` plus `cosh`/`sinh` built from `exp` (astro-float's
/// high-level type exposes `exp` but not the hyperbolic functions). Mirrors the
/// WGSL `csin`; the CPU oracle for [`Formula::SinZ`].
fn hp_csin(zre: &BigFloat, zim: &BigFloat, prec: usize) -> (BigFloat, BigFloat) {
    let half = BigFloat::from_f64(0.5, prec);
    CONSTS.with(|c| {
        let cc = &mut *c.borrow_mut();
        let sin_x = zre.sin(prec, RM, cc);
        let cos_x = zre.cos(prec, RM, cc);
        let ey = zim.exp(prec, RM, cc);
        let eny = zim.neg().exp(prec, RM, cc);
        let cosh_y = ey.add(&eny, prec, RM).mul(&half, prec, RM);
        let sinh_y = ey.sub(&eny, prec, RM).mul(&half, prec, RM);
        (sin_x.mul(&cosh_y, prec, RM), cos_x.mul(&sinh_y, prec, RM))
    })
}

/// Complex exponential `exp(x + i y) = e^x (cos y, sin y)` at `prec` bits, from
/// astro-float `exp`/`cos`/`sin`. Mirrors the WGSL `cexp`; the CPU oracle for
/// [`Formula::ExpZ`].
fn hp_cexp(zre: &BigFloat, zim: &BigFloat, prec: usize) -> (BigFloat, BigFloat) {
    CONSTS.with(|c| {
        let cc = &mut *c.borrow_mut();
        let ex = zre.exp(prec, RM, cc);
        (
            ex.mul(&zim.cos(prec, RM, cc), prec, RM),
            ex.mul(&zim.sin(prec, RM, cc), prec, RM),
        )
    })
}

/// Principal `atan2(y, x)` in `(-pi, pi]` at `prec` bits, from astro-float `atan`
/// plus quadrant correction (astro-float has no `atan2`). `(0, 0)` maps to `0`.
fn hp_atan2(y: &BigFloat, x: &BigFloat, prec: usize, cc: &mut Consts) -> BigFloat {
    if x.is_zero() {
        if y.is_zero() {
            return BigFloat::from_f64(0.0, prec);
        }
        let half_pi = cc
            .pi(prec, RM)
            .mul(&BigFloat::from_f64(0.5, prec), prec, RM);
        return if y.is_negative() {
            half_pi.mul(&BigFloat::from_f64(-1.0, prec), prec, RM)
        } else {
            half_pi
        };
    }
    let at = y.div(x, prec, RM).atan(prec, RM, cc);
    if x.is_positive() {
        at
    } else {
        let pi = cc.pi(prec, RM);
        // x < 0: shift by +pi (upper half) or -pi (lower half) for the principal
        // branch.
        if y.is_negative() {
            at.sub(&pi, prec, RM)
        } else {
            at.add(&pi, prec, RM)
        }
    }
}

/// Complex multiply `(are + aim*i)(bre + bim*i)` at precision `p`.
fn hp_cmul(
    are: &BigFloat,
    aim: &BigFloat,
    bre: &BigFloat,
    bim: &BigFloat,
    p: usize,
) -> (BigFloat, BigFloat) {
    let re = are.mul(bre, p, RM).sub(&aim.mul(bim, p, RM), p, RM);
    let im = are.mul(bim, p, RM).add(&aim.mul(bre, p, RM), p, RM);
    (re, im)
}

/// Complex divide `(are + aim*i) / (bre + bim*i)` at precision `p` via
/// `a*conj(b)/|b|^2`. Caller must guard `|b|^2 != 0` (the Tier 3 pole check).
fn hp_cdiv(
    are: &BigFloat,
    aim: &BigFloat,
    bre: &BigFloat,
    bim: &BigFloat,
    p: usize,
) -> (BigFloat, BigFloat) {
    let denom = bre.mul(bre, p, RM).add(&bim.mul(bim, p, RM), p, RM);
    let nre = are.mul(bre, p, RM).add(&aim.mul(bim, p, RM), p, RM);
    let nim = aim.mul(bre, p, RM).sub(&are.mul(bim, p, RM), p, RM);
    (nre.div(&denom, p, RM), nim.div(&denom, p, RM))
}

/// Integer complex power `Z^k` (`k >= 1`) by repeated multiply at precision `p`.
/// `k` is small (multibrot order), so the naive loop is fine. `k == 2` yields
/// the same value as the closed-form `(re^2 - im^2, 2*re*im)` step.
fn hp_cpow_int(zre: &BigFloat, zim: &BigFloat, k: u32, p: usize) -> (BigFloat, BigFloat) {
    let mut re = zre.clone();
    let mut im = zim.clone();
    for _ in 1..k {
        let (r, i) = hp_cmul(&re, &im, zre, zim, p);
        re = r;
        im = i;
    }
    (re, im)
}

/// Absolute value of a `BigFloat` (astro-float's high-level type has no `abs`).
fn bf_abs(x: &BigFloat) -> BigFloat {
    if x.is_negative() {
        x.neg()
    } else {
        x.clone()
    }
}

/// One step of a quadratic abs-fold map `g(z)` (FORMULAS.md Tier 1) at precision
/// `p`: given `z = (zre, zim)`, return the output `(rx, ry)` **before** adding
/// `c`. The real output is always `x^2 - y^2` (optionally `abs`), since folding
/// the input with `abs` never changes a square; the fold reshapes only the
/// imaginary cross term `2*u*v` (`u = |x|?`, `v = |y|?`), optionally negated
/// (conjugation). This is the high-precision analogue of `quad_step_f32` /
/// `solve_perturb_absquad` in `shaders/solve.wgsl`; used by the reference orbit
/// and the oracle for every non-power [`Formula`].
fn hp_quad_step(
    zre: &BigFloat,
    zim: &BigFloat,
    formula: Formula,
    p: usize,
) -> (BigFloat, BigFloat) {
    let (fold_x, fold_y, abs_re, neg_im) = formula.flags();
    let x2 = zre.mul(zre, p, RM);
    let y2 = zim.mul(zim, p, RM);
    let mut rx = x2.sub(&y2, p, RM);
    if abs_re {
        rx = bf_abs(&rx);
    }
    let u = if fold_x { bf_abs(zre) } else { zre.clone() };
    let v = if fold_y { bf_abs(zim) } else { zim.clone() };
    let two = BigFloat::from_f64(2.0, p);
    let mut ry = two.mul(&u, p, RM).mul(&v, p, RM);
    if neg_im {
        ry = ry.neg();
    }
    (rx, ry)
}

/// One Phoenix step (FORMULAS.md Tier 2) at precision `p`: given `Z_n` and the
/// previous term `Z_{n-1}`, return `g(Z) = Z_n^2 + p*Z_{n-1}` (the output before
/// adding `C`), where `p = p_re + p_im*i` is the Phoenix constant reusing the
/// power uniform. Mirrors `solve_perturb_phoenix` / `solve_direct_phoenix` in
/// `shaders/solve.wgsl`.
fn hp_phoenix_step(
    zre: &BigFloat,
    zim: &BigFloat,
    prev_re: &BigFloat,
    prev_im: &BigFloat,
    p_re: f64,
    p_im: f64,
    p: usize,
) -> (BigFloat, BigFloat) {
    let (z2re, z2im) = hp_cmul(zre, zim, zre, zim, p);
    let pr = BigFloat::from_f64(p_re, p);
    let pi = BigFloat::from_f64(p_im, p);
    let (ppre, ppim) = hp_cmul(&pr, &pi, prev_re, prev_im, p);
    (z2re.add(&ppre, p, RM), z2im.add(&ppim, p, RM))
}

/// One lacunary-cubic step (FORMULAS.md Tier 2) at precision `p`: return
/// `g(Z) = Z^2 + k*Z^3` (before adding `C`), `k = POLY_K`. Mirrors
/// `solve_perturb_poly` / `solve_direct_poly` in `shaders/solve.wgsl`.
fn hp_poly_step(zre: &BigFloat, zim: &BigFloat, p: usize) -> (BigFloat, BigFloat) {
    let (z2re, z2im) = hp_cmul(zre, zim, zre, zim, p);
    let (z3re, z3im) = hp_cmul(&z2re, &z2im, zre, zim, p);
    let k = BigFloat::from_f64(POLY_K, p);
    (
        z2re.add(&k.mul(&z3re, p, RM), p, RM),
        z2im.add(&k.mul(&z3im, p, RM), p, RM),
    )
}

/// One Nova / relaxed-Newton step (FORMULAS.md Tier 3) at precision `p`: return
/// `g(Z) = Z - (Z^3 - 1)/(3 Z^2)` (the output before adding `C`), or `None` when
/// the reference orbit reaches the `Z -> 0` pole (`|3 Z^2|^2 < POLE_EPS2`), which
/// stops the orbit. Mirrors the iteration in [`nova_mu_hp`] and the GPU
/// `solve_perturb_nova` kernel value-for-value (same numerator: `Z^3 - 1` only
/// shifts the real part, so its imaginary part is `z3im`).
fn hp_nova_step(zre: &BigFloat, zim: &BigFloat, p: usize) -> Option<(BigFloat, BigFloat)> {
    let three = BigFloat::from_f64(3.0, p);
    let one = BigFloat::from_f64(1.0, p);
    let (z2re, z2im) = hp_cmul(zre, zim, zre, zim, p);
    let (z3re, z3im) = hp_cmul(&z2re, &z2im, zre, zim, p);
    let denre = three.mul(&z2re, p, RM);
    let denim = three.mul(&z2im, p, RM);
    let den2 = bf_to_f64(&denre).powi(2) + bf_to_f64(&denim).powi(2);
    if den2 < POLE_EPS2 {
        return None;
    }
    let numre = z3re.sub(&one, p, RM);
    let (corr_re, corr_im) = hp_cdiv(&numre, &z3im, &denre, &denim, p);
    Some((zre.sub(&corr_re, p, RM), zim.sub(&corr_im, p, RM)))
}

/// One Magnet I step (FORMULAS.md Tier 3) at precision `p`: return
/// `Z_{n+1} - C = ((Z^2 + C - 1)/(2 Z + C - 2))^2 - C` (the output before the
/// caller adds `C` back), or `None` at the `2 Z + C - 2 = 0` pole. `C` sits
/// nonlinearly inside the rational map (unlike the `g(Z) + C` formulas), so the
/// step subtracts `C` here and the compute loop's `+ center` restores the true
/// `Z_{n+1} = R^2`. Mirrors [`magnet_mu_hp`] / `solve_perturb_magnet`.
fn hp_magnet_step(
    zre: &BigFloat,
    zim: &BigFloat,
    center: &HpComplex,
    p: usize,
) -> Option<(BigFloat, BigFloat)> {
    let one = BigFloat::from_f64(1.0, p);
    let two = BigFloat::from_f64(2.0, p);
    let cm1_re = center.re.sub(&one, p, RM);
    let cm2_re = center.re.sub(&two, p, RM);
    let (z2re, z2im) = hp_cmul(zre, zim, zre, zim, p);
    let numre = z2re.add(&cm1_re, p, RM);
    let numim = z2im.add(&center.im, p, RM);
    let denre = two.mul(zre, p, RM).add(&cm2_re, p, RM);
    let denim = two.mul(zim, p, RM).add(&center.im, p, RM);
    let den2 = bf_to_f64(&denre).powi(2) + bf_to_f64(&denim).powi(2);
    if den2 < POLE_EPS2 {
        return None;
    }
    let (rre, rim) = hp_cdiv(&numre, &numim, &denre, &denim, p);
    let (r2re, r2im) = hp_cmul(&rre, &rim, &rre, &rim, p);
    Some((r2re.sub(&center.re, p, RM), r2im.sub(&center.im, p, RM)))
}

/// Split an `f64` into a hi/lo pair of `f32` whose sum recovers ~48 bits of the
/// original (a double-float). `hi` is the nearest `f32`; `lo` is the residual
/// that plain `f32` rounding would discard.
pub(crate) fn split_f64(x: f64) -> [f32; 2] {
    let hi = x as f32;
    let lo = (x - hi as f64) as f32;
    [hi, lo]
}

/// Smooth (normalized) iteration count for `z -> z^p + c` from the escape step
/// `n`, the escaped magnitude squared `m2`, and `base = Re(p)` (SPEC 3.2).
/// Mirrors `smooth_mu` in `shaders/solve.wgsl`. At `base == 2.0` this is
/// bit-identical to the classic p=2 formula (`base.ln() == LN_2`), and
/// continuity holds for any base since `log_base(base*x) = 1 + log_base(x)`.
fn smooth_mu_pn(n: usize, m2: f64, base: f64) -> f64 {
    let log_zn = 0.5 * m2.ln();
    let nu = (log_zn / std::f64::consts::LN_2).ln() / base.ln();
    n as f64 + 1.0 - nu
}

/// Continuous crossing fraction of the convergence threshold between two
/// successive squared steps `d2_prev` (before) and `d2` (at/after crossing):
/// `frac = ln(d2_prev/eps) / ln(d2_prev/d2)` in `[0, 1]`, the standard
/// log-linear interpolation. Returns 0 when there is no valid previous step or
/// the values are degenerate (exact/first-iteration convergence).
fn conv_frac(d2_prev: f64, d2: f64, eps2: f64) -> f64 {
    if !(d2_prev > eps2) || !(d2 > 0.0) || !(d2_prev > d2) {
        return 0.0;
    }
    let f = (d2_prev / eps2).ln() / (d2_prev / d2).ln();
    f.clamp(0.0, 1.0)
}

/// Nearest cube-root-of-unity index `{0, 1, 2}` for a converged Nova orbit point,
/// by argument: roots sit at angles `0`, `+2pi/3`, `-2pi/3`, mapped to `0, 1, 2`.
fn nova_root_index(re: f64, im: f64) -> u32 {
    let ang = im.atan2(re); // (-pi, pi]
    let k = (ang / (std::f64::consts::TAU / 3.0)).round() as i32;
    (k.rem_euclid(3)) as u32
}

/// High-precision root-convergence oracle for [`Formula::Nova`] (FORMULAS.md
/// Tier 3): `z -> z - (z^3 - 1)/(3 z^2) + c`, `z_0 = 1`. Mirrors the GPU
/// `solve_direct_nova` kernel exactly. Returns `None` for pixels that hit a pole,
/// diverge, or never converge within `max_iter` (all rendered as interior /
/// black); otherwise `Some(root_index + sub)` where `sub in [0, 1)` is the
/// squashed smooth convergence count -- the integer part is the basin colour, the
/// fraction the watercolour gradient. `bailout2` caps divergence.
pub fn nova_mu_hp(c: &HpComplex, max_iter: usize, bailout2: f64) -> Option<f64> {
    let p = c.prec;
    let three = BigFloat::from_f64(3.0, p);
    let one = BigFloat::from_f64(1.0, p);
    let mut zre = one.clone();
    let mut zim = BigFloat::from_f64(0.0, p);
    let mut d2_prev = f64::INFINITY;
    for i in 0..max_iter {
        let (z2re, z2im) = hp_cmul(&zre, &zim, &zre, &zim, p);
        let (z3re, z3im) = hp_cmul(&z2re, &z2im, &zre, &zim, p);
        // Newton correction (z^3 - 1)/(3 z^2); guard the z -> 0 pole.
        let denre = three.mul(&z2re, p, RM);
        let denim = three.mul(&z2im, p, RM);
        let den2 = bf_to_f64(&denre).powi(2) + bf_to_f64(&denim).powi(2);
        if den2 < POLE_EPS2 {
            return None;
        }
        let numre = z3re.sub(&one, p, RM);
        let (corr_re, corr_im) = hp_cdiv(&numre, &z3im, &denre, &denim, p);
        // z_{n+1} = z - corr + c
        let nzre = zre.sub(&corr_re, p, RM).add(&c.re, p, RM);
        let nzim = zim.sub(&corr_im, p, RM).add(&c.im, p, RM);
        let dre = bf_to_f64(&nzre.sub(&zre, p, RM));
        let dim = bf_to_f64(&nzim.sub(&zim, p, RM));
        let d2 = dre * dre + dim * dim;
        zre = nzre;
        zim = nzim;
        if d2 < CONV_EPS2 {
            let frac = conv_frac(d2_prev, d2, CONV_EPS2);
            let smooth_n = (i as f64 - 1.0 + frac).max(0.0);
            let sub = smooth_n / (smooth_n + NOVA_SQUASH_K);
            let root = nova_root_index(bf_to_f64(&zre), bf_to_f64(&zim));
            return Some(root as f64 + sub);
        }
        let fre = bf_to_f64(&zre);
        let fim = bf_to_f64(&zim);
        if fre * fre + fim * fim > bailout2 {
            return None;
        }
        d2_prev = d2;
    }
    None
}

/// High-precision convergence oracle for [`Formula::Magnet`] (FORMULAS.md Tier 3):
/// `z -> ((z^2 + c - 1)/(2 z + c - 2))^2`, `z_0 = 0`. Mirrors the GPU
/// `solve_direct_magnet` kernel exactly. Colours by the smooth count of whichever
/// stopping event happens first -- convergence to a fixed point (`|z_{n+1}-z_n|`
/// small) or escape (`|z| > R`); `None` for the pole, or never stopping within
/// `max_iter` (interior / black). Both events yield a continuous iteration count.
pub fn magnet_mu_hp(c: &HpComplex, max_iter: usize, bailout2: f64) -> Option<f64> {
    let p = c.prec;
    let two = BigFloat::from_f64(2.0, p);
    let one = BigFloat::from_f64(1.0, p);
    // c - 1 and c - 2, constant across the orbit.
    let cm1_re = c.re.sub(&one, p, RM);
    let cm2_re = c.re.sub(&two, p, RM);
    let mut zre = BigFloat::from_f64(0.0, p);
    let mut zim = BigFloat::from_f64(0.0, p);
    let mut d2_prev = f64::INFINITY;
    for i in 0..max_iter {
        let (z2re, z2im) = hp_cmul(&zre, &zim, &zre, &zim, p);
        // num = z^2 + c - 1 ; den = 2 z + c - 2
        let numre = z2re.add(&cm1_re, p, RM);
        let numim = z2im.add(&c.im, p, RM);
        let denre = two.mul(&zre, p, RM).add(&cm2_re, p, RM);
        let denim = two.mul(&zim, p, RM).add(&c.im, p, RM);
        let den2 = bf_to_f64(&denre).powi(2) + bf_to_f64(&denim).powi(2);
        if den2 < POLE_EPS2 {
            return None;
        }
        let (rre, rim) = hp_cdiv(&numre, &numim, &denre, &denim, p);
        // z_{n+1} = r^2
        let (nzre, nzim) = hp_cmul(&rre, &rim, &rre, &rim, p);
        let dre = bf_to_f64(&nzre.sub(&zre, p, RM));
        let dim = bf_to_f64(&nzim.sub(&zim, p, RM));
        let d2 = dre * dre + dim * dim;
        zre = nzre;
        zim = nzim;
        if d2 < CONV_EPS2 {
            let frac = conv_frac(d2_prev, d2, CONV_EPS2);
            return Some((i as f64 - 1.0 + frac).max(0.0));
        }
        let fre = bf_to_f64(&zre);
        let fim = bf_to_f64(&zim);
        let m2 = fre * fre + fim * fim;
        if m2 > bailout2 {
            return Some(smooth_mu_pn(i, m2, 2.0));
        }
        d2_prev = d2;
    }
    None
}

/// High-precision escape oracle for [`Formula::SinZ`] (FORMULAS.md Tier 4):
/// `z -> c*sin(z)`, `z_0 = pi/2`. Mirrors the GPU `solve_direct_sinz` kernel
/// exactly. Transcendental: no `|z| > R` escape, so escape is detected on
/// `|Im z| > SIN_IM_BAILOUT`. Returns `Some(mu)` where `mu = i + frac` is a
/// continuous count -- `frac` is the linear crossing fraction of the `|Im z|`
/// threshold between the previous and current iterate -- or `None` (interior /
/// black) when the orbit never crosses within `max_iter`.
pub fn sinz_mu_hp(c: &HpComplex, max_iter: usize) -> Option<f64> {
    let p = c.prec;
    // z_0 = pi/2, the critical point of sin (cos(pi/2) = 0): the standard sine
    // parameter plane iterates the critical orbit.
    let mut zre = CONSTS.with(|cc| {
        cc.borrow_mut()
            .pi(p, RM)
            .mul(&BigFloat::from_f64(0.5, p), p, RM)
    });
    let mut zim = BigFloat::from_f64(0.0, p);
    let mut prev = bf_to_f64(&zim).abs(); // |Im z_0| = 0
    for i in 0..max_iter {
        let (sre, sim) = hp_csin(&zre, &zim, p);
        // z <- c * sin(z)
        let (nzre, nzim) = hp_cmul(&c.re, &c.im, &sre, &sim, p);
        let cur = bf_to_f64(&nzim).abs();
        if cur > SIN_IM_BAILOUT {
            let frac = trans_cross_frac(prev, cur, SIN_IM_BAILOUT);
            return Some(i as f64 + frac);
        }
        zre = nzre;
        zim = nzim;
        prev = cur;
    }
    None
}

/// High-precision escape oracle for [`Formula::ExpZ`] (FORMULAS.md Tier 4):
/// `z -> c*exp(z)`, `z_0 = 0` (the asymptotic value). Mirrors the GPU
/// `solve_direct_expz` kernel exactly. Transcendental: escape is detected on
/// `Re z > EXP_RE_BAILOUT`. Returns `Some(i + frac)` (continuous crossing count)
/// or `None` (interior / black).
pub fn expz_mu_hp(c: &HpComplex, max_iter: usize) -> Option<f64> {
    let p = c.prec;
    let mut zre = BigFloat::from_f64(0.0, p);
    let mut zim = BigFloat::from_f64(0.0, p);
    let mut prev = bf_to_f64(&zre); // Re z_0 = 0
    for i in 0..max_iter {
        let (ere, eim) = hp_cexp(&zre, &zim, p);
        // z <- c * exp(z)
        let (nzre, nzim) = hp_cmul(&c.re, &c.im, &ere, &eim, p);
        let cur = bf_to_f64(&nzre);
        if cur > EXP_RE_BAILOUT {
            let frac = trans_cross_frac(prev, cur, EXP_RE_BAILOUT);
            return Some(i as f64 + frac);
        }
        zre = nzre;
        zim = nzim;
        prev = cur;
    }
    None
}

/// Linear crossing fraction of a transcendental escape threshold `r` between the
/// previous boundary value `prev` and the current `cur` (which crossed above `r`).
/// Gives the continuous count a smooth `[0, 1)` sub-step. Mirrors WGSL
/// `trans_cross_frac`; degenerate steps (no increase) yield `0`.
fn trans_cross_frac(prev: f64, cur: f64, r: f64) -> f64 {
    if cur > prev {
        ((r - prev) / (cur - prev)).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Direct high-precision smooth iteration count for `z -> z^p + c`, a validation
/// oracle for the GPU perturbation solver (SPEC 14 numerics regression). Iterates
/// the full orbit at `c`'s working precision, so it is exact where the GPU's
/// double-float delta is only approximate. Counting matches the shader's tier A
/// exactly (`i` = completed non-escaping steps). Returns `None` for interior
/// points (never escaped within `max_iter`).
pub fn smooth_mu_hp(
    c: &HpComplex,
    max_iter: usize,
    bailout2: f64,
    p_re: f64,
    p_im: f64,
    formula: Formula,
) -> Option<f64> {
    // Tier 3 rational maps have root-convergence (not escape) semantics, so they
    // route to their dedicated oracles; the escape path below stays byte-identical
    // for every other formula.
    match formula {
        Formula::Nova => return nova_mu_hp(c, max_iter, bailout2),
        Formula::Magnet => return magnet_mu_hp(c, max_iter, bailout2),
        // Tier 4 transcendental maps have unbounded-orbit escape semantics (no
        // |z|>R radius), so they route to their dedicated direction-of-blowup
        // oracles; the escape path below stays byte-identical for every other formula.
        Formula::SinZ => return sinz_mu_hp(c, max_iter),
        Formula::ExpZ => return expz_mu_hp(c, max_iter),
        _ => {}
    }
    let p = c.prec;
    let is_phoenix = formula == Formula::Phoenix;
    let int_k = integer_power_of(p_re, p_im);
    // Escape-map degree: Re(p) for the power map, 3 for the cubic, 2 otherwise.
    let base = formula.smooth_base(p_re);
    let mut zre = BigFloat::from_f64(0.0, p);
    let mut zim = BigFloat::from_f64(0.0, p);
    // Phoenix's previous term Z_{n-1} (Z_{-1} = 0), needed by its second-order step.
    let mut prev_re = BigFloat::from_f64(0.0, p);
    let mut prev_im = BigFloat::from_f64(0.0, p);
    for i in 0..max_iter {
        // z = g(z) + c
        let (pre, pim) = match formula {
            Formula::PowerMandelbrot => match int_k {
                Some(k) => hp_cpow_int(&zre, &zim, k, p),
                None => hp_cpow_c(&zre, &zim, p_re, p_im, p),
            },
            Formula::Phoenix => hp_phoenix_step(&zre, &zim, &prev_re, &prev_im, p_re, p_im, p),
            Formula::Polynomial => hp_poly_step(&zre, &zim, p),
            _ => hp_quad_step(&zre, &zim, formula, p),
        };
        if is_phoenix {
            prev_re = zre.clone();
            prev_im = zim.clone();
        }
        zre = pre.add(&c.re, p, RM);
        zim = pim.add(&c.im, p, RM);
        let fre = bf_to_f64(&zre);
        let fim = bf_to_f64(&zim);
        let m2 = fre * fre + fim * fim;
        if m2 > bailout2 {
            return Some(smooth_mu_pn(i, m2, base));
        }
    }
    None
}

/// Direct (tier A) smooth iteration count **and** exterior distance estimate for
/// `z -> z^p + c` at `c = (cre, cim)`, integer power `kp >= 2`, computed in `f64`
/// (exact enough at the shallow depths where tier A runs). Tracks the derivative
/// `dz = d z_n / dc` via `dz_{n+1} = p * z_n^{p-1} * dz_n + 1` (SPEC 3.3) so the
/// exterior distance estimate `de = |z_n| * ln|z_n| / |dz_n|` (in **plane units**)
/// can be formed at escape. Returns `None` for interior points (never escaped
/// within `max_iter`); `Some((mu, de_plane))` otherwise. Oracle for the GPU DE
/// channel (M8): `de_px = de_plane / scale`.
pub fn smooth_and_de_direct(
    cre: f64,
    cim: f64,
    max_iter: usize,
    bailout2: f64,
    kp: u32,
) -> Option<(f64, f64)> {
    let cmul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let cpow = |z: (f64, f64), k: u32| {
        let mut acc = (1.0, 0.0);
        for _ in 0..k {
            acc = cmul(acc, z);
        }
        acc
    };
    let p = kp as f64;
    let mut z = (0.0, 0.0);
    let mut dz = (0.0, 0.0);
    for i in 0..max_iter {
        // dz' = p * z^{p-1} * dz + 1, using z at the current step (z_i).
        let zpm1 = cpow(z, kp - 1);
        let pzp = cmul((p, 0.0), zpm1);
        let dzn = cmul(pzp, dz);
        dz = (dzn.0 + 1.0, dzn.1);
        // z' = z^p + c.
        let zp = cpow(z, kp);
        z = (zp.0 + cre, zp.1 + cim);
        let m2 = z.0 * z.0 + z.1 * z.1;
        if m2 > bailout2 {
            let abs_z = m2.sqrt();
            let abs_dz = (dz.0 * dz.0 + dz.1 * dz.1).sqrt();
            let de = abs_z * abs_z.ln() / abs_dz;
            return Some((smooth_mu_pn(i, m2, p), de));
        }
    }
    None
}

/// Which solver a view depth uses. Tier A iterates `z -> z^2 + c` directly in
/// `f32`; tier B iterates a per-pixel delta against a high-precision reference
/// orbit (perturbation, SPEC 3.3). Tier A collapses past ~1e5 zoom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Direct,
    Perturb,
}

/// Zoom depth (`log10`) at or above which the perturbation solver takes over.
/// Direct `f32` holds structure comfortably below this; perturbation is exact
/// well below it too, so the exact crossover is not delicate.
pub const TIER_B_ZOOM_LOG10: f64 = 4.0;

/// Base iteration budget at the default framing (zoom `10^0`).
pub const BASE_MAX_ITER: u32 = 256;
/// Extra iterations granted per decade of zoom depth. Deeper views need more
/// iterations to resolve the ever-finer boundary structure (SPEC 9.9).
const ITER_PER_DECADE: f64 = 320.0;
/// Hard cap on the auto-scaled budget (matches the interactive `+` key cap).
const MAX_ITER_CAP: u32 = 1 << 20;

/// Iteration budget scaled with zoom depth (SPEC 9.9, M8 adaptive `max_iter`).
/// Grows linearly with `zoom_log10` from [`BASE_MAX_ITER`], capped at
/// [`MAX_ITER_CAP`]. Monotonic non-decreasing in zoom (never shrinks the budget
/// as you go deeper), and never below the base at shallow/negative zoom.
pub fn adaptive_max_iter(zoom_log10: f64) -> u32 {
    let extra = (ITER_PER_DECADE * zoom_log10.max(0.0)) as u64;
    ((BASE_MAX_ITER as u64 + extra).min(MAX_ITER_CAP as u64)) as u32
}

/// Pick the solver tier for a zoom depth (`log10` relative to the default view).
pub fn tier_for_zoom(zoom_log10: f64) -> Tier {
    if zoom_log10 >= TIER_B_ZOOM_LOG10 {
        Tier::Perturb
    } else {
        Tier::Direct
    }
}


/// A perturbation reference: the high-precision point the orbit is computed at
/// (may be offset from the view centre) and that offset `center - ref_point` in
/// plane units. The offset (`center_off_*`) is an exact `f64` at most the view
/// half-extent; the shader adds it into each pixel's `dc` so deltas are measured
/// from the reference, not the centre.
pub struct RefChoice {
    pub point: HpComplex,
    pub center_off_re: f64,
    pub center_off_im: f64,
}

/// The perturbation reference is the view centre. (A boundary-aware
/// reference-point search was trialled to reduce moderate-zoom fractional-power
/// "fuzz" but reverted: a zoom sweep showed that fuzz is a fundamental
/// f32/double-float precision limit at shallow zoom -- BOTH the direct and
/// perturbation tiers disagree with the exact oracle by ~equal, large amounts
/// there and both are crisp past ~1000x -- so reference choice does not address
/// it. The centre is an adequate reference for the deep-zoom regime where tier B
/// is actually used. `center_off_*` stay 0 (the shader offset is inert).)
pub fn select_reference(
    center: &HpComplex,
    scale: f64,
    width: u32,
    height: u32,
    max_iter: usize,
    bailout2: f64,
    p_re: f64,
    p_im: f64,
    formula: Formula,
) -> RefChoice {
    let _ = (scale, width, height, max_iter, bailout2, p_re, p_im, formula);
    RefChoice {
        point: center.clone(),
        center_off_re: 0.0,
        center_off_im: 0.0,
    }
}

/// Pick the solver tier for a full render. Maps with no perturbation kernel
/// (the Tier 4 transcendental maps, [`Formula::has_deep_zoom`] false) always run
/// on tier A; every other formula follows [`tier_for_zoom`] (direct f32 at
/// shallow zoom, double-float perturbation at depth). `p_re`/`p_im` are accepted
/// for a stable call signature but no longer influence the tier -- a trial that
/// forced non-integer powers onto tier B early was reverted (see the note on
/// [`select_reference`]).
pub fn select_tier(formula: Formula, zoom_log10: f64, p_re: f64, p_im: f64) -> Tier {
    let _ = (p_re, p_im);
    if formula.has_deep_zoom() {
        tier_for_zoom(zoom_log10)
    } else {
        Tier::Direct
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PREC: usize = 256;

    fn rel_close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1.0)
    }

    #[test]
    fn f64_round_trip_survives_bigfloat() {
        for &x in &[0.0, 1.0, -0.5, 0.36237, -2.0, 255.9, 1e-30, -3.14159e12] {
            let bf = BigFloat::from_f64(x, PREC);
            assert!(rel_close(bf_to_f64(&bf), x, 1e-15), "round trip {x}");
        }
    }

    #[test]
    fn add_f64_preserves_digits_below_f64_epsilon() {
        // 1.0 + 1e-20 == 1.0 in f64, but the HP centre must retain the 1e-20.
        // Adding then subtracting the large part exposes the surviving digit.
        let mut h = HpComplex::from_f64_parts(1.0, 2.0, PREC);
        h.add_f64(1e-20, 3e-25);
        h.add_f64(-1.0, -2.0);
        let (re, im) = h.to_f64_parts();
        assert!(rel_close(re, 1e-20, 1e-6), "re {re}");
        assert!(rel_close(im, 3e-25, 1e-6), "im {im}");
    }

    #[test]
    fn frexp_reconstructs_and_normalizes() {
        for &x in &[
            1.0,
            -0.5,
            0.36237,
            -2.0,
            255.9,
            1e-30,
            -3.14159e12,
            1e-200,
            f64::MIN_POSITIVE / 4.0, // subnormal
        ] {
            let (m, e) = frexp(x);
            assert!(m.abs() >= 0.5 && m.abs() < 1.0, "mantissa {m} for {x}");
            assert!(
                rel_close(m * 2f64.powi(e), x, 1e-15),
                "recon {x}: {m}*2^{e}"
            );
        }
        // Zero and non-finite pass through with a zero exponent.
        assert_eq!(frexp(0.0), (0.0, 0));
        assert_eq!(frexp(f64::INFINITY), (f64::INFINITY, 0));
    }

    #[test]
    fn f64_to_floatexp_round_trips() {
        for &x in &[3.5 / 1280.0, 1.0, -0.5, 1e-40, 1e-250, 2.7e-303] {
            let ([hi, lo], e) = f64_to_floatexp(x);
            let recon = (hi as f64 + lo as f64) * 2f64.powi(e);
            assert!(rel_close(recon, x, 1e-13), "recon {x}: got {recon}");
            // hi part is a normalized mantissa (or zero for x == 0).
            assert!(hi == 0.0 || (hi.abs() >= 0.5 && hi.abs() < 1.0), "hi {hi}");
        }
        // Zero maps to a zero mantissa at exponent 0.
        assert_eq!(f64_to_floatexp(0.0), ([0.0, 0.0], 0));
    }

    #[test]
    fn floatexp_round_trips_and_saturates() {
        // In-range values round-trip through FloatExp exactly; far-out exponents
        // saturate cleanly instead of producing NaN. Guards the CPU floatexp scale.
        for &x in &[3.5 / 1280.0, 1.0, -0.5, 1e-40, 1e-250] {
            let fe = FloatExp::from_f64(x);
            assert!(
                rel_close(fe.to_f64(), x, 1e-15),
                "round trip {x}: {}",
                fe.to_f64()
            );
        }
        // Past f64 range: exp < -1074 underflows to 0, exp > 1023 overflows to inf.
        assert_eq!(FloatExp::from_f64(1.0).ldexp(-1100).to_f64(), 0.0);
        assert!(FloatExp::from_f64(1.0).ldexp(2000).to_f64().is_infinite());
        // But the floatexp value itself survives past f64 underflow.
        let tiny = FloatExp::from_f64(1.0).ldexp(-1100);
        assert!(tiny.mantissa != 0.0 && tiny.exp == -1099, "tiny {tiny:?}");
    }

    #[test]
    fn floatexp_log10_and_default_zoom_track_deep_scale() {
        // log10 stays finite where to_f64().log10() would be -inf, and framing a
        // view at a given zoom reproduces that zoom (SPEC 3.6 range decoupling).
        let default = 3.5 / 1280.0;
        for &zoom in &[0.0, 8.0, 50.0, 320.0, 400.0] {
            let scale = FloatExp::from_default_zoom(default, zoom);
            let got = default.log10() - scale.log10(); // = zoom
            assert!((got - zoom).abs() < 1e-6, "zoom {zoom}: got {got}");
        }
        // At 400 the equivalent f64 scale is dead (0), but floatexp is alive.
        assert_eq!(FloatExp::from_default_zoom(default, 400.0).to_f64(), 0.0);
        assert!(FloatExp::from_default_zoom(default, 400.0).mantissa != 0.0);
    }

    #[test]
    fn to_floatexp_df_matches_gpu_form() {
        // The GPU floatexp form (double-float f32 mantissa + i32 exp) must
        // reconstruct the value. Guards the scale uniform packing.
        let fe = FloatExp::from_f64(3.5 / 1280.0).ldexp(-900);
        let ([hi, lo], e) = fe.to_floatexp_df();
        // (hi + lo) is the mantissa (double-float split); e is the exponent.
        assert_eq!(e, fe.exp);
        assert!((hi as f64 + lo as f64 - fe.mantissa).abs() < 1e-7);
    }

    #[test]
    fn add_scaled_matches_add_f64_in_range() {
        // Where the offset is representable in f64, add_scaled must equal add_f64.
        let scale = FloatExp::from_f64(1e-6);
        let mut a = HpComplex::from_f64_parts(0.5, -0.25, 200);
        let mut b = a.clone();
        a.add_scaled(3.0, -7.0, &scale);
        b.add_f64(3.0 * 1e-6, -7.0 * 1e-6);
        let (ar, ai) = a.to_f64_parts();
        let (br, bi) = b.to_f64_parts();
        assert!((ar - br).abs() < 1e-18, "re {ar} vs {br}");
        assert!((ai - bi).abs() < 1e-18, "im {ai} vs {bi}");
    }

    #[test]
    fn add_scaled_retains_offset_below_f64_underflow() {
        // scale so small that off*scale underflows f64 to 0 (so add_f64 could not
        // move the centre at all), yet add_scaled must still shift it. Read the
        // sub-f64 offset back via to_floatexp_parts (f64 downcast cannot see it).
        let scale = FloatExp::from_f64(1.0).ldexp(-1100); // 2^-1100, 0.0 in f64
        assert_eq!(scale.to_f64(), 0.0, "precondition: scale underflows f64");
        let mut h = HpComplex::from_f64_parts(0.0, 0.0, 1300);
        h.add_scaled(5.0, -3.0, &scale); // re = 5*2^-1100, im = -3*2^-1100
                                         // f64 downcast is blind to the offset:
        assert_eq!(h.to_f64_parts(), (0.0, 0.0));
        let (re_fe, im_fe) = h.to_floatexp_parts();
        let exp_re = scale.mul_f64(5.0);
        let exp_im = scale.mul_f64(-3.0);
        assert!(
            (re_fe.mantissa - exp_re.mantissa).abs() < 1e-12 && re_fe.exp == exp_re.exp,
            "re {re_fe:?} vs {exp_re:?}"
        );
        assert!(
            (im_fe.mantissa - exp_im.mantissa).abs() < 1e-12 && im_fe.exp == exp_im.exp,
            "im {im_fe:?} vs {exp_im:?}"
        );
    }

    #[test]
    fn set_prec_raises_working_precision() {
        let mut h = HpComplex::from_f64_parts(0.25, 0.0, 64);
        assert_eq!(h.prec(), 64);
        h.set_prec(512);
        assert_eq!(h.prec(), 512);
        // A tiny offset now survives that 64-bit precision would have kept too,
        // but the higher precision must still compute cleanly.
        h.add_f64(1e-100, 0.0);
        let orbit = ReferenceOrbit::compute(&h, 4, 2.0, 0.0, Formula::PowerMandelbrot);
        assert_eq!(orbit.len(), 4);
    }

    #[test]
    fn prec_bits_scales_with_zoom() {
        assert_eq!(prec_bits(0.0), 64);
        assert_eq!(prec_bits(-5.0), 64); // never below the guard
        assert_eq!(prec_bits(30.0), 164); // ceil(30*log2 10)=100, +64
        assert_eq!(prec_bits(300.0), 1061); // ceil(300*log2 10)=997, +64
    }

    #[test]
    fn orbit_of_zero_stays_zero() {
        let c = HpComplex::from_f64_parts(0.0, 0.0, PREC);
        let orbit = ReferenceOrbit::compute(&c, 16, 2.0, 0.0, Formula::PowerMandelbrot);
        assert_eq!(orbit.len(), 16); // never escapes
        assert!(orbit.z_re.iter().all(|&r| r == 0.0));
        assert!(orbit.z_im.iter().all(|&i| i == 0.0));
    }

    #[test]
    fn orbit_of_minus_one_is_period_two() {
        // Z: 0, -1, 0, -1, ...  (real axis, never escapes)
        let c = HpComplex::from_f64_parts(-1.0, 0.0, PREC);
        let orbit = ReferenceOrbit::compute(&c, 10, 2.0, 0.0, Formula::PowerMandelbrot);
        assert_eq!(orbit.len(), 10);
        for (n, &r) in orbit.z_re.iter().enumerate() {
            let expected = if n % 2 == 0 { 0.0 } else { -1.0 };
            assert!(rel_close(r, expected, 1e-15), "n={n} r={r}");
        }
        assert!(orbit.z_im.iter().all(|&i| i.abs() < 1e-15));
    }

    #[test]
    fn orbit_of_two_escapes() {
        // Z: 0, 2, 6, 38, 1446 -> |1446| > 256, stops.
        let c = HpComplex::from_f64_parts(2.0, 0.0, PREC);
        let orbit = ReferenceOrbit::compute(&c, 100, 2.0, 0.0, Formula::PowerMandelbrot);
        assert_eq!(orbit.len(), 5);
        let expected = [0.0, 2.0, 6.0, 38.0, 1446.0];
        for (r, e) in orbit.z_re.iter().zip(expected) {
            assert!(rel_close(*r, e, 1e-13), "{r} vs {e}");
        }
    }

    #[test]
    fn as_df_quads_splits_orbit_hi_lo() {
        let c = HpComplex::from_f64_parts(2.0, 0.0, PREC);
        let orbit = ReferenceOrbit::compute(&c, 100, 2.0, 0.0, Formula::PowerMandelbrot); // 0, 2, 6, 38, 1446
        let quads = orbit.as_df_quads();
        assert_eq!(quads.len(), orbit.len());
        // Small integers are exact in f32, so lo parts are zero.
        assert_eq!(quads[0], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(quads[1], [2.0, 0.0, 0.0, 0.0]);
        assert_eq!(quads[3], [38.0, 0.0, 0.0, 0.0]);
        // Each component's hi+lo recovers the stored f64.
        for (q, (&re, &im)) in quads.iter().zip(orbit.z_re.iter().zip(&orbit.z_im)) {
            assert!(((q[0] as f64 + q[1] as f64) - re).abs() <= 1e-9 * re.abs().max(1.0));
            assert!(((q[2] as f64 + q[3] as f64) - im).abs() <= 1e-9 * im.abs().max(1.0));
        }
    }

    #[test]
    fn as_zpow_df_quads_holds_z_to_the_p_for_p2() {
        // p=2 orbit Z: 0,2,6,38,1446. The stored per-step power is Z_n^2:
        // 0,4,36,1444,(1446^2). Guards the complex tier-B leading coefficient
        // (regression: returning Z_n instead of Z_n^p).
        let c = HpComplex::from_f64_parts(2.0, 0.0, PREC);
        let orbit = ReferenceOrbit::compute(&c, 100, 2.0, 0.0, Formula::PowerMandelbrot);
        let zp = orbit.as_zpow_df_quads();
        assert_eq!(zp.len(), orbit.len());
        let expected_re = [0.0, 4.0, 36.0, 1444.0];
        for (i, &e) in expected_re.iter().enumerate() {
            let got = zp[i][0] as f64 + zp[i][1] as f64;
            assert!(
                (got - e).abs() <= 1e-6 * e.abs().max(1.0),
                "zp[{i}] re = {got}, want {e}"
            );
            assert!(
                (zp[i][2] as f64 + zp[i][3] as f64).abs() < 1e-6,
                "zp[{i}] im"
            );
        }
    }

    #[test]
    fn as_zpow_df_quads_matches_powc_for_complex_p() {
        // For complex p the stored Z_n^p must equal powc(Z_n, p) -- the delta
        // kernel's leading coefficient. Center off the real axis so the orbit is
        // genuinely complex. Guards against storing Z_n or the wrong power.
        let (p_re, p_im) = (2.0, 0.15);
        let c = HpComplex::from_f64_parts(-0.4, 0.1, PREC);
        let orbit = ReferenceOrbit::compute(&c, 12, p_re, p_im, Formula::PowerMandelbrot);
        let zp = orbit.as_zpow_df_quads();
        assert_eq!(zp.len(), orbit.len());
        for n in 0..orbit.len() {
            let zn = HpComplex::from_f64_parts(orbit.z_re[n], orbit.z_im[n], PREC);
            let (er, ei) = zn.powc(p_re, p_im).to_f64_parts();
            let gr = zp[n][0] as f64 + zp[n][1] as f64;
            let gi = zp[n][2] as f64 + zp[n][3] as f64;
            assert!(
                (gr - er).abs() <= 1e-6 * er.abs().max(1.0),
                "n={n} re {gr} vs {er}"
            );
            assert!(
                (gi - ei).abs() <= 1e-6 * ei.abs().max(1.0),
                "n={n} im {gi} vs {ei}"
            );
        }
    }

    #[test]
    fn split_f64_captures_sub_f32_digits() {
        // A value whose f32 rounding error is ~1e-7; the lo part must recover it.
        let x = 1.000_000_123_4_f64;
        let [hi, lo] = split_f64(x);
        assert!((hi as f64 + lo as f64 - x).abs() < 1e-12, "recon vs {x}");
        // hi alone (plain f32) loses the tail.
        assert!((hi as f64 - x).abs() > 1e-9);
    }

    #[test]
    fn smooth_mu_hp_interior_is_none() {
        // c = 0 and c = -1 never escape -> interior.
        let c0 = HpComplex::from_f64_parts(0.0, 0.0, PREC);
        assert_eq!(
            smooth_mu_hp(&c0, 256, 65536.0, 2.0, 0.0, Formula::PowerMandelbrot),
            None
        );
        let cm1 = HpComplex::from_f64_parts(-1.0, 0.0, PREC);
        assert_eq!(
            smooth_mu_hp(&cm1, 256, 65536.0, 2.0, 0.0, Formula::PowerMandelbrot),
            None
        );
    }

    #[test]
    fn smooth_mu_hp_grows_with_slower_escape() {
        // Both escape, but c = 0.26 (just past the real-axis cusp at 0.25)
        // lingers far longer than c = 2, so its smooth count must be larger.
        let fast = smooth_mu_hp(
            &HpComplex::from_f64_parts(2.0, 0.0, PREC),
            4000,
            65536.0,
            2.0,
            0.0,
            Formula::PowerMandelbrot,
        )
        .expect("c=2 escapes");
        let slow = smooth_mu_hp(
            &HpComplex::from_f64_parts(0.26, 0.0, PREC),
            4000,
            65536.0,
            2.0,
            0.0,
            Formula::PowerMandelbrot,
        )
        .expect("c=0.26 escapes");
        assert!(fast.is_finite() && slow.is_finite());
        assert!(slow > fast + 10.0, "slow {slow} should dwarf fast {fast}");
    }

    #[test]
    fn de_direct_interior_is_none() {
        // The origin never escapes for p=2 -> interior -> no distance estimate.
        assert_eq!(smooth_and_de_direct(0.0, 0.0, 512, 65536.0, 2), None);
    }

    #[test]
    fn de_direct_shrinks_approaching_boundary() {
        // The exterior distance estimate approximates the true distance to the
        // set, so a point just outside the real-axis tip (0.25) has a much smaller
        // DE than one far away. Both escape (real axis set is [-2, 0.25]).
        let (_, de_near) = smooth_and_de_direct(0.30, 0.0, 4000, 65536.0, 2).expect("0.30 escapes");
        let (_, de_far) = smooth_and_de_direct(1.0, 0.0, 4000, 65536.0, 2).expect("1.0 escapes");
        assert!(de_near > 0.0 && de_near.is_finite(), "de_near {de_near}");
        assert!(de_far > 0.0 && de_far.is_finite(), "de_far {de_far}");
        assert!(
            de_near < de_far,
            "DE should shrink toward the boundary: near {de_near} vs far {de_far}"
        );
    }

    #[test]
    fn de_direct_approximates_true_distance() {
        // For a point well outside the set, the distance estimate is close to the
        // true distance to the nearest boundary point. c = 1.25 on the real axis
        // is 1.0 past the tip at 0.25; DE should land within a factor of ~2.
        let (_, de) = smooth_and_de_direct(1.25, 0.0, 4000, 65536.0, 2).expect("escapes");
        assert!(de > 0.5 && de < 2.0, "DE {de} not near true distance ~1.0");
    }

    #[test]
    fn adaptive_max_iter_is_monotonic_in_zoom() {
        // The budget must never shrink as the view deepens, sit at the base at
        // shallow/negative zoom, and honour the cap at extreme depth.
        assert_eq!(adaptive_max_iter(0.0), BASE_MAX_ITER);
        assert_eq!(adaptive_max_iter(-5.0), BASE_MAX_ITER); // never below base
        let mut prev = 0u32;
        for &z in &[-5.0, 0.0, 1.0, 5.0, 20.0, 100.0, 400.0, 5000.0] {
            let v = adaptive_max_iter(z);
            assert!(v >= prev, "non-monotonic at zoom {z}: {v} < {prev}");
            prev = v;
        }
        // Strictly grows over a real zoom range.
        assert!(adaptive_max_iter(50.0) > adaptive_max_iter(10.0));
        // Capped at extreme depth.
        assert_eq!(adaptive_max_iter(1.0e9), 1 << 20);
    }

    #[test]
    fn tier_switches_at_threshold() {
        assert_eq!(tier_for_zoom(0.0), Tier::Direct);
        assert_eq!(tier_for_zoom(TIER_B_ZOOM_LOG10 - 0.1), Tier::Direct);
        assert_eq!(tier_for_zoom(TIER_B_ZOOM_LOG10), Tier::Perturb);
        assert_eq!(tier_for_zoom(30.0), Tier::Perturb);
    }


    #[test]
    fn orbit_uses_high_precision_center() {
        // A centre that needs more than f64 precision to name: 0.25 + 1e-25.
        // The orbit must reflect the tiny offset rather than snapping to 0.25.
        let mut c = HpComplex::from_f64_parts(0.25, 0.0, PREC);
        c.add_f64(1e-25, 0.0);
        let orbit = ReferenceOrbit::compute(&c, 4, 2.0, 0.0, Formula::PowerMandelbrot);
        // Z_1 = C = 0.25 + 1e-25 (re downcasts to 0.25 for storage, fine).
        assert!(rel_close(orbit.z_re[1], 0.25, 1e-15));
        // The high-precision centre.re retains the offset even though its f64
        // downcast is 0.25; verified indirectly via the orbit computing cleanly.
        assert_eq!(orbit.len(), 4);
    }

    #[test]
    fn int_complex_pow_i_fourth_is_one() {
        // (0 + 1i)^4 = 1 + 0i (i^2 = -1, i^4 = 1).
        let re = BigFloat::from_f64(0.0, PREC);
        let im = BigFloat::from_f64(1.0, PREC);
        let (pr, pi) = hp_cpow_int(&re, &im, 4, PREC);
        assert!(
            rel_close(bf_to_f64(&pr), 1.0, 1e-30),
            "re {}",
            bf_to_f64(&pr)
        );
        assert!(bf_to_f64(&pi).abs() < 1e-30, "im {}", bf_to_f64(&pi));
    }

    #[test]
    fn orbit_pow3_of_zero_stays_zero() {
        let c = HpComplex::from_f64_parts(0.0, 0.0, PREC);
        let orbit = ReferenceOrbit::compute(&c, 8, 3.0, 0.0, Formula::PowerMandelbrot);
        assert_eq!(orbit.len(), 8); // never escapes
        assert!(orbit.z_re.iter().all(|&r| r == 0.0));
        assert!(orbit.z_im.iter().all(|&i| i == 0.0));
    }

    #[test]
    fn orbit_pow3_known_small_c() {
        // p = 3, real c = 0.1: Z0 = 0, Z1 = c = 0.1, Z2 = c^3 + c = 0.101.
        // (The p = 2 orbit would give Z2 = c^2 + c = 0.11, so this pins power.)
        let c = HpComplex::from_f64_parts(0.1, 0.0, PREC);
        let orbit = ReferenceOrbit::compute(&c, 4, 3.0, 0.0, Formula::PowerMandelbrot);
        assert!(rel_close(orbit.z_re[1], 0.1, 1e-13), "Z1 {}", orbit.z_re[1]);
        assert!(
            rel_close(orbit.z_re[2], 0.101, 1e-12),
            "Z2 {}",
            orbit.z_re[2]
        );
        assert!(orbit.z_im.iter().all(|&i| i.abs() < 1e-13));
    }

    #[test]
    fn smooth_mu_pn_matches_p2_at_base2() {
        // base = 2 must reduce bit-identically to the classic p = 2 formula.
        for &(n, m2) in &[(3usize, 70000.0f64), (10, 1.0e9), (0, 66000.0)] {
            let log_zn = 0.5 * m2.ln();
            let expected =
                n as f64 + 1.0 - (log_zn / std::f64::consts::LN_2).ln() / std::f64::consts::LN_2;
            assert_eq!(smooth_mu_pn(n, m2, 2.0), expected, "n={n} m2={m2}");
        }
    }

    #[test]
    fn smooth_mu_hp_pow3_changes_set_membership() {
        // c = 0 never escapes for any power -> interior.
        let c0 = HpComplex::from_f64_parts(0.0, 0.0, PREC);
        assert_eq!(
            smooth_mu_hp(&c0, 256, 65536.0, 3.0, 0.0, Formula::PowerMandelbrot),
            None
        );
        // c = -1.5 lies in the order-2 Mandelbrot real slice [-2, 0.25], so it is
        // interior under squaring; but under cubing the order-3 multibrot is
        // narrower and it escapes (0 -> -1.5 -> -4.875 -> ...). The membership
        // flip proves the orbit actually raises to the requested power rather
        // than always squaring. (Smooth counts are NOT comparable across powers:
        // the base-p normalization makes p=3's mu larger even when it escapes in
        // fewer integer iterations.)
        let c = HpComplex::from_f64_parts(-1.5, 0.0, PREC);
        assert_eq!(
            smooth_mu_hp(&c, 4000, 65536.0, 2.0, 0.0, Formula::PowerMandelbrot),
            None,
            "p=2 c=-1.5 is interior"
        );
        assert!(
            smooth_mu_hp(&c, 4000, 65536.0, 3.0, 0.0, Formula::PowerMandelbrot).is_some(),
            "p=3 c=-1.5 escapes"
        );
    }

    #[test]
    fn powc_of_one_is_one_for_any_power() {
        // 1^p = 1 for every complex p (log 1 = 0). Guards the ln|z|/atan2 path
        // returning garbage at z = 1 (r2 = 1, theta = 0).
        let one = HpComplex::from_f64_parts(1.0, 0.0, PREC);
        for &(a, b) in &[(2.0, 0.0), (2.5, 0.0), (2.0, 1.0), (0.0, 1.0), (3.7, -1.3)] {
            let r = one.powc(a, b);
            let (re, im) = r.to_f64_parts();
            assert!(rel_close(re, 1.0, 1e-25), "1^({a}+{b}i) re = {re}");
            assert!(im.abs() < 1e-25, "1^({a}+{b}i) im = {im}");
        }
    }

    #[test]
    fn powc_fractional_real_root_is_sqrt() {
        // 4^(0.5) = 2 exercises the transcendental branch (0.5 is not an integer
        // power, so it goes through exp(0.5*ln 4) = exp(ln 2) = 2). Catches a
        // ln/exp base error or a dropped 0.5 factor.
        let four = HpComplex::from_f64_parts(4.0, 0.0, PREC);
        let (re, im) = four.powc(0.5, 0.0).to_f64_parts();
        assert!(rel_close(re, 2.0, 1e-12), "4^0.5 re = {re}");
        assert!(im.abs() < 1e-12, "4^0.5 im = {im}");
    }

    #[test]
    fn powc_i_to_the_i_is_exp_neg_half_pi() {
        // i^i = exp(-pi/2) ~= 0.207879576 (real, principal branch). Exercises the
        // full complex log (theta = pi/2) + exp path; a wrong atan2 quadrant or a
        // swapped mag/phase term would move this off the known constant.
        let i = HpComplex::from_f64_parts(0.0, 1.0, PREC);
        let (re, im) = i.powc(0.0, 1.0).to_f64_parts();
        let expected = (-std::f64::consts::FRAC_PI_2).exp();
        assert!(
            rel_close(re, expected, 1e-12),
            "i^i re = {re}, want {expected}"
        );
        assert!(im.abs() < 1e-12, "i^i im = {im}");
    }

    #[test]
    fn powc_matches_integer_repeated_multiply_at_p3() {
        // The transcendental exp(p*log z) must agree with the exact integer
        // repeated-multiply at whole real p, off the real axis. Guards a phase or
        // magnitude error that a real-axis-only test would miss.
        let zre = BigFloat::from_f64(0.3, PREC);
        let zim = BigFloat::from_f64(0.7, PREC);
        let (ir, ii) = hp_cpow_int(&zre, &zim, 3, PREC);
        let (cr, ci) = hp_cpow_c(&zre, &zim, 3.0, 0.0, PREC);
        assert!(
            rel_close(bf_to_f64(&cr), bf_to_f64(&ir), 1e-12),
            "re: powc {} vs int {}",
            bf_to_f64(&cr),
            bf_to_f64(&ir)
        );
        assert!(
            rel_close(bf_to_f64(&ci), bf_to_f64(&ii), 1e-12),
            "im: powc {} vs int {}",
            bf_to_f64(&ci),
            bf_to_f64(&ii)
        );
    }

    #[test]
    fn burning_ship_orbit_known_values() {
        // z -> (|Re z| + i|Im z|)^2 + c for c = (-0.5, -0.5), hand-computed:
        //   Z0 = 0
        //   Z1 = c                     = (-0.5, -0.5)
        //   Z2: g(-0.5,-0.5) = (x^2-y^2, 2|x||y|) = (0, 0.5); +c = (-0.5, 0.0)
        //   Z3: g(-0.5, 0.0) = (0.25, 0.0);            +c = (-0.25, -0.5)
        // The 2|x||y| (vs Mandelbrot's 2xy) is what pins the Burning Ship fold.
        let c = HpComplex::from_f64_parts(-0.5, -0.5, PREC);
        let orbit = ReferenceOrbit::compute(&c, 8, 2.0, 0.0, Formula::BurningShip);
        let want = [(0.0, 0.0), (-0.5, -0.5), (-0.5, 0.0), (-0.25, -0.5)];
        for (n, &(er, ei)) in want.iter().enumerate() {
            assert!(
                rel_close(orbit.z_re[n], er, 1e-13),
                "Z{n} re {}",
                orbit.z_re[n]
            );
            assert!(
                rel_close(orbit.z_im[n], ei, 1e-13),
                "Z{n} im {}",
                orbit.z_im[n]
            );
        }
    }

    #[test]
    fn tricorn_orbit_known_values() {
        // z -> conj(z)^2 + c = (x^2-y^2, -2xy) + c for c = (0.5, 0.5):
        //   Z1 = c                     = (0.5, 0.5)
        //   Z2: g(0.5,0.5) = (0, -0.5); +c = (0.5, 0.0)
        //   Z3: g(0.5,0.0) = (0.25, 0.0); +c = (0.75, 0.5)
        // The negated cross term (-2xy) is the conjugation that pins the Tricorn.
        let c = HpComplex::from_f64_parts(0.5, 0.5, PREC);
        let orbit = ReferenceOrbit::compute(&c, 8, 2.0, 0.0, Formula::Tricorn);
        let want = [(0.0, 0.0), (0.5, 0.5), (0.5, 0.0), (0.75, 0.5)];
        for (n, &(er, ei)) in want.iter().enumerate() {
            assert!(
                rel_close(orbit.z_re[n], er, 1e-13),
                "Z{n} re {}",
                orbit.z_re[n]
            );
            assert!(
                rel_close(orbit.z_im[n], ei, 1e-13),
                "Z{n} im {}",
                orbit.z_im[n]
            );
        }
    }

    #[test]
    fn celtic_orbit_absolute_value_on_real_part() {
        // Celtic: (|x^2 - y^2|, 2xy) + c. Pick c = (-1.0, 0.5) so the real output
        // x^2-y^2 goes negative before the abs, distinguishing Celtic from
        // Mandelbrot. Z1 = c = (-1.0, 0.5).
        //   g(-1.0, 0.5): x^2-y^2 = 1.0 - 0.25 = 0.75 (abs no-op here), 2xy = -1.0.
        //   Z2 = (0.75 - 1.0, -1.0 + 0.5) = (-0.25, -0.5).
        //   g(-0.25, -0.5): x^2-y^2 = 0.0625 - 0.25 = -0.1875 -> abs 0.1875;
        //                   2xy = 2*(-0.25)*(-0.5) = 0.25.
        //   Z3 = (0.1875 - 1.0, 0.25 + 0.5) = (-0.8125, 0.75).
        let c = HpComplex::from_f64_parts(-1.0, 0.5, PREC);
        let orbit = ReferenceOrbit::compute(&c, 8, 2.0, 0.0, Formula::Celtic);
        let want = [(0.0, 0.0), (-1.0, 0.5), (-0.25, -0.5), (-0.8125, 0.75)];
        for (n, &(er, ei)) in want.iter().enumerate() {
            assert!(
                rel_close(orbit.z_re[n], er, 1e-13),
                "Z{n} re {}",
                orbit.z_re[n]
            );
            assert!(
                rel_close(orbit.z_im[n], ei, 1e-13),
                "Z{n} im {}",
                orbit.z_im[n]
            );
        }
    }

    #[test]
    fn abs_formulas_diverge_from_mandelbrot_orbit() {
        // Each abs-fold must produce a genuinely different orbit from the plain
        // Mandelbrot map. Since Z1 = c is identical for all, the divergence appears
        // at Z2 = g(c) + c; each centre below is chosen so that formula's specific
        // fold (opposite-sign cross term, or a negative x^2-y^2) bites at c.
        // Deterministic and guards against a formula silently squaring.
        let cases = [
            (Formula::BurningShip, (0.3, -0.5)), // 2|xy| vs 2xy (opposite signs)
            (Formula::Tricorn, (0.3, 0.5)),      // -2xy vs 2xy
            (Formula::Celtic, (0.3, 0.5)),       // |x^2-y^2| (negative here)
            (Formula::Buffalo, (0.3, -0.5)),     // both folds bite
            (Formula::Heart, (-0.3, 0.5)),       // 2|x|y differs when x < 0
            (Formula::Perpendicular, (0.3, -0.5)), // 2x|y| differs when y < 0
        ];
        for (f, (cr, ci)) in cases {
            let c = HpComplex::from_f64_parts(cr, ci, PREC);
            let mandel = ReferenceOrbit::compute(&c, 8, 2.0, 0.0, Formula::PowerMandelbrot);
            let o = ReferenceOrbit::compute(&c, 8, 2.0, 0.0, f);
            let dz = (o.z_re[2] - mandel.z_re[2]).abs() + (o.z_im[2] - mandel.z_im[2]).abs();
            assert!(dz > 1e-6, "{f:?} Z2 matched Mandelbrot (dz={dz})");
        }
    }

    #[test]
    fn phoenix_orbit_uses_previous_term() {
        // Phoenix: Z_{n+1} = Z_n^2 + c + p*Z_{n-1}, p = 0.5. c = (0.3, 0.4).
        //   Z1 = c = (0.3, 0.4)
        //   Z2 = Z1^2 + c + p*Z0 = (-0.07, 0.24) + c = (0.23, 0.64)
        //   Z3 = Z2^2 + c + p*Z1 = (-0.3567, 0.2944) + (0.3,0.4) + (0.15,0.20)
        //      = (0.0933, 0.8944)   <-- the p*Z_{n-1} term first bites here
        // Guards the second-order step + the z_prev tracking in compute (a plain
        // z^2 map would give Z3 = (-0.0667, 0.6944), which this rejects).
        let c = HpComplex::from_f64_parts(0.3, 0.4, PREC);
        let orbit = ReferenceOrbit::compute(&c, 8, 0.5, 0.0, Formula::Phoenix);
        let want = [(0.0, 0.0), (0.3, 0.4), (0.23, 0.64), (0.0933, 0.8944)];
        for (n, &(er, ei)) in want.iter().enumerate() {
            assert!(
                rel_close(orbit.z_re[n], er, 1e-12),
                "Z{n} re {}",
                orbit.z_re[n]
            );
            assert!(
                rel_close(orbit.z_im[n], ei, 1e-12),
                "Z{n} im {}",
                orbit.z_im[n]
            );
        }
        // z_prev[n] must equal Z_{n-1} (the second-buffer contract); z_prev[0] = 0.
        assert_eq!(orbit.z_prev_re[0], 0.0);
        assert_eq!(orbit.z_prev_im[0], 0.0);
        assert!(rel_close(orbit.z_prev_re[2], 0.3, 1e-12));
        assert!(rel_close(orbit.z_prev_im[2], 0.4, 1e-12));
    }

    #[test]
    fn polynomial_orbit_cubic_term() {
        // Cubic z -> z^2 + k*z^3 + c, k = 1. c = (0.2, 0.1).
        //   Z1 = c = (0.2, 0.1)
        //   Z2 = Z1^2 + Z1^3 + c = (0.03,0.04) + (0.002,0.011) + (0.2,0.1)
        //      = (0.232, 0.151)
        // Guards the z^3 term (a plain z^2 map gives Z2 = (0.23, 0.14)).
        let c = HpComplex::from_f64_parts(0.2, 0.1, PREC);
        let orbit = ReferenceOrbit::compute(&c, 8, 2.0, 0.0, Formula::Polynomial);
        let want = [(0.0, 0.0), (0.2, 0.1), (0.232, 0.151)];
        for (n, &(er, ei)) in want.iter().enumerate() {
            assert!(
                rel_close(orbit.z_re[n], er, 1e-12),
                "Z{n} re {}",
                orbit.z_re[n]
            );
            assert!(
                rel_close(orbit.z_im[n], ei, 1e-12),
                "Z{n} im {}",
                orbit.z_im[n]
            );
        }
        // Non-Phoenix orbits carry no previous-term buffer.
        assert!(orbit.z_prev_re.is_empty());
    }

    #[test]
    fn nova_converges_to_root_zero_at_c_zero() {
        // At c = 0, z_0 = 1 is already a root of z^3 - 1 (the Newton correction is
        // zero), so the orbit converges instantly to the angle-0 root -> root
        // index 0 and a near-zero smooth sub-count. mu must land in [0, 1).
        let c = HpComplex::from_f64_parts(0.0, 0.0, PREC);
        let mu = nova_mu_hp(&c, 256, BAILOUT2).expect("c=0 must converge");
        assert!((0.0..1.0).contains(&mu), "root-0 basin band, got {mu}");
        assert!(mu < 0.5, "instant convergence => tiny sub-count, got {mu}");
    }

    #[test]
    fn nova_produces_all_three_root_basins() {
        // The signature of the p=3 Nova map is three interleaved root basins. Over
        // a c-grid the converged pixels must populate all three root indices
        // {0,1,2} (the distinct petal colours), each mu inside its [k, k+1) band.
        // Guards the root-index colouring end-to-end.
        let mut seen = [false; 3];
        let mut converged = 0usize;
        let n = 40;
        for iy in 0..n {
            for ix in 0..n {
                let cr = -1.0 + 2.0 * ix as f64 / (n - 1) as f64;
                let ci = -1.0 + 2.0 * iy as f64 / (n - 1) as f64;
                let c = HpComplex::from_f64_parts(cr, ci, PREC);
                if let Some(mu) = nova_mu_hp(&c, 400, BAILOUT2) {
                    converged += 1;
                    let k = mu.floor() as i32;
                    assert!((0..3).contains(&k), "mu {mu} outside root bands");
                    let sub = mu - mu.floor();
                    assert!((0.0..1.0).contains(&sub), "sub out of band: {sub}");
                    seen[k as usize] = true;
                }
            }
        }
        assert!(
            converged > 200,
            "too few Nova basins converged: {converged}"
        );
        assert!(seen == [true, true, true], "missing a root basin: {seen:?}");
    }

    #[test]
    fn nova_non_convergence_is_none() {
        // Too few iterations to converge => interior/black (None), never a stray
        // finite mu. Guards the "no escape radius" convergence contract.
        let c = HpComplex::from_f64_parts(0.5, 0.5, PREC);
        assert_eq!(nova_mu_hp(&c, 1, BAILOUT2), None);
    }

    #[test]
    fn magnet_has_a_convergent_bulb() {
        // Magnet's fixed point z = 1 is parabolic exactly on the body boundary
        // (e.g. c = 0), but strictly inside a bulb the orbit converges
        // geometrically. Over a c-grid at least a healthy fraction must return a
        // finite convergence count (the metallic bulbs), proving convergence
        // colouring fires -- not everything is escape/interior.
        let mut converged = 0usize;
        let n = 40;
        for iy in 0..n {
            for ix in 0..n {
                let cr = -1.5 + 3.0 * ix as f64 / (n - 1) as f64;
                let ci = -1.5 + 3.0 * iy as f64 / (n - 1) as f64;
                let c = HpComplex::from_f64_parts(cr, ci, PREC);
                if magnet_mu_hp(&c, 400, BAILOUT2).is_some() {
                    converged += 1;
                }
            }
        }
        assert!(
            converged > 50,
            "Magnet found too few stopping pixels: {converged}"
        );
    }

    #[test]
    fn magnet_non_stopping_is_none() {
        // One iteration from z_0 = 0 at c = 0 neither converges nor escapes, so the
        // pixel is interior (None).
        let c = HpComplex::from_f64_parts(0.0, 0.0, PREC);
        assert_eq!(magnet_mu_hp(&c, 1, BAILOUT2), None);
    }

    #[test]
    fn nova_reference_starts_at_one_and_holds_the_root() {
        // Nova's z_0 = 1 is already a root of z^3 - 1 at c = 0 (Newton correction
        // is zero), so the reference orbit is the constant 1: it must start at 1,
        // stay at 1, and never escape -> full max_iter length (the fixed-point
        // tail the tier-B kernel iterates against). Guards the z_0 = 1 init and
        // the g(Z) + C rational step.
        let c = HpComplex::from_f64_parts(0.0, 0.0, PREC);
        let orbit = ReferenceOrbit::compute(&c, 64, 3.0, 0.0, Formula::Nova);
        assert_eq!(
            orbit.len(),
            64,
            "convergent Nova reference must run full length"
        );
        assert!(
            rel_close(orbit.z_re[0], 1.0, 1e-12),
            "z_0 must be 1, got {}",
            orbit.z_re[0]
        );
        assert!(orbit.z_im[0].abs() < 1e-12, "z_0 imaginary must be 0");
        let last = orbit.len() - 1;
        assert!(
            rel_close(orbit.z_re[last], 1.0, 1e-12),
            "tail must hold the root 1"
        );
        assert!(orbit.z_im[last].abs() < 1e-12, "tail imaginary must be 0");
    }

    #[test]
    fn magnet_reference_matches_hand_computed_orbit() {
        // Magnet at c = 0: z_0 = 0; z_1 = ((0-1)/(0-2))^2 = (1/2)^2 = 0.25;
        // z_2 = ((0.25^2-1)/(2*0.25-2))^2 = (-0.9375/-1.5)^2 = 0.625^2 = 0.390625.
        // The orbit stays bounded (converges to the z = 1 fixed point), so the
        // reference runs full length. Guards the R^2 - C step + z_0 = 0 init.
        let c = HpComplex::from_f64_parts(0.0, 0.0, PREC);
        let orbit = ReferenceOrbit::compute(&c, 64, 2.0, 0.0, Formula::Magnet);
        assert_eq!(
            orbit.len(),
            64,
            "convergent Magnet reference must run full length"
        );
        assert!(
            orbit.z_re[0].abs() < 1e-12 && orbit.z_im[0].abs() < 1e-12,
            "z_0 = 0"
        );
        assert!(
            rel_close(orbit.z_re[1], 0.25, 1e-12),
            "z_1 = 0.25, got {}",
            orbit.z_re[1]
        );
        assert!(orbit.z_im[1].abs() < 1e-12, "z_1 real-axis");
        assert!(
            rel_close(orbit.z_re[2], 0.390625, 1e-12),
            "z_2 = 0.390625, got {}",
            orbit.z_re[2]
        );
    }

    #[test]
    fn sinz_escapes_when_first_iterate_blows_up_imaginary() {
        // z_0 = pi/2, sin(pi/2) = 1, so z_1 = c. With Im(c) = 60 > SIN_IM_BAILOUT
        // the orbit crosses on the first iterate (i = 0): the transcendental
        // |Im z| > R escape must fire, giving a continuous count in [0, 1) whose
        // fraction is the linear crossing (50-0)/(60-0). Guards the sine bailout.
        let c = HpComplex::from_f64_parts(0.0, 60.0, PREC);
        let mu = sinz_mu_hp(&c, 200).expect("Im(c)=60 must escape");
        assert!(
            (0.0..1.0).contains(&mu),
            "first-iterate escape band, got {mu}"
        );
        assert!(
            (mu - 5.0 / 6.0).abs() < 1e-3,
            "crossing frac 50/60, got {mu}"
        );
    }

    #[test]
    fn sinz_interior_at_c_zero_is_none() {
        // c = 0 => z_1 = 0*sin(z) = 0 for all n: the orbit never leaves the real
        // axis, |Im z| stays 0, so the pixel is interior (None), never a stray count.
        let c = HpComplex::from_f64_parts(0.0, 0.0, PREC);
        assert_eq!(sinz_mu_hp(&c, 200), None);
    }

    #[test]
    fn sinz_grid_has_both_escape_and_interior() {
        // Over a c-grid the sine map must produce both escaping (finite count) and
        // interior (None) pixels -- structure, not a uniform field. Guards that the
        // bailout is neither always-on nor always-off.
        let (mut escaped, mut interior) = (0usize, 0usize);
        let n = 30;
        for iy in 0..n {
            for ix in 0..n {
                let cr = -3.0 + 6.0 * ix as f64 / (n - 1) as f64;
                let ci = -3.0 + 6.0 * iy as f64 / (n - 1) as f64;
                let c = HpComplex::from_f64_parts(cr, ci, PREC);
                match sinz_mu_hp(&c, 200) {
                    Some(_) => escaped += 1,
                    None => interior += 1,
                }
            }
        }
        assert!(escaped > 50, "too few sine escapers: {escaped}");
        assert!(interior > 50, "too few sine interior pixels: {interior}");
    }

    #[test]
    fn expz_escapes_when_first_iterate_blows_up_real() {
        // z_0 = 0, exp(0) = 1, so z_1 = c. With Re(c) = 60 > EXP_RE_BAILOUT the
        // orbit crosses on the first iterate: the Re z > R escape must fire, with a
        // continuous count in [0, 1) at crossing fraction (50-0)/(60-0). Guards the
        // exponential bailout direction.
        let c = HpComplex::from_f64_parts(60.0, 0.0, PREC);
        let mu = expz_mu_hp(&c, 200).expect("Re(c)=60 must escape");
        assert!(
            (0.0..1.0).contains(&mu),
            "first-iterate escape band, got {mu}"
        );
        assert!(
            (mu - 5.0 / 6.0).abs() < 1e-3,
            "crossing frac 50/60, got {mu}"
        );
    }

    #[test]
    fn expz_interior_for_contracting_c_is_none() {
        // c = -0.5: z_1 = -0.5, z_{n+1} = -0.5 e^{z_n} settles to a bounded fixed
        // point with Re z well below EXP_RE_BAILOUT, so Re z never exceeds R and the
        // pixel is interior (None). Guards that non-escaping orbits stay black.
        let c = HpComplex::from_f64_parts(-0.5, 0.0, PREC);
        assert_eq!(expz_mu_hp(&c, 200), None);
    }

    #[test]
    fn expz_grid_has_both_escape_and_interior() {
        // The exponential map must produce both escaping and interior pixels over a
        // c-grid (structured, not uniform). Guards the bailout classification.
        let (mut escaped, mut interior) = (0usize, 0usize);
        let n = 30;
        for iy in 0..n {
            for ix in 0..n {
                let cr = -3.0 + 6.0 * ix as f64 / (n - 1) as f64;
                let ci = -3.0 + 6.0 * iy as f64 / (n - 1) as f64;
                let c = HpComplex::from_f64_parts(cr, ci, PREC);
                match expz_mu_hp(&c, 200) {
                    Some(_) => escaped += 1,
                    None => interior += 1,
                }
            }
        }
        assert!(escaped > 30, "too few exponential escapers: {escaped}");
        assert!(
            interior > 30,
            "too few exponential interior pixels: {interior}"
        );
    }
}
