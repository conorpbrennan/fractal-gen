// Solve pass: iterate the fractal and write the smooth iteration count (mu) to
// an r32float target. Colour is applied later by shade.wgsl, so this pass runs
// only when the view geometry changes -- palette cycling never re-solves
// (SPEC 6, decoupled compute/colour).
//
// Two tiers, selected by `u.tier`:
//   A (direct): iterate z -> z^2 + c in f32. Collapses past ~1e5 zoom.
//   B (perturbation, SPEC 3.3-3.4): iterate a per-pixel delta d against a high-
//     precision reference orbit Z_n (uploaded in `reference`), with Zhuoran
//     rebasing to keep d significant. d, dc and Z_m are held as double-float
//     (two f32, ~48-bit / ~14-digit) so the delta survives to ~1e30 zoom.

struct Uniforms {
    center: vec2<f32>,      // complex coordinate at viewport center
    resolution: vec2<f32>,  // framebuffer size in pixels
    scale_m: vec2<f32>,     // scale mantissa as a double-float (floatexp, SPEC 3.6)
    max_iter: f32,          // iteration cap
    bailout2: f32,          // escape radius squared
    color_offset: f32,      // (used by shade pass)
    color_density: f32,     // (used by shade pass)
    tier: f32,              // 0 = direct (A), 1 = perturbation (B)
    ref_len: f32,           // number of valid entries in `reference` (tier B)
    scale_exp: i32,         // scale binary exponent: scale = (scale_m.x+scale_m.y)*2^scale_exp
    p_re: f32,              // fractal power p = p_re + p_im*i (SPEC 13.6)
    p_im: f32,
    de_shading: f32,        // 0 = off; !=0 tracks dz/dc and writes the DE channel
    formula: u32,           // formula discriminant (FORMULAS.md Tier 1; 0 = power Mandelbrot)
    fpad0: u32,             // pad: keep the following vec4 blocks 16-byte aligned
    fpad1: u32,
    fpad2: u32,
    // Series approximation (tier C, integer p, SPEC 3.5). Coefficients A/B/C of
    // d ~= A*dc + B*dc^2 + C*dc^3 as floatexp complex: each mantissa is a
    // double-float packed (re_hi, re_lo, im_hi, im_lo); exponents in sa_exp0/1.
    // sa_exp1.z is n_skip (0 disables SA). Only the integer tier-B path reads it.
    sa_a_m: vec4<f32>,
    sa_b_m: vec4<f32>,
    sa_c_m: vec4<f32>,
    sa_exp0: vec4<i32>,     // (a_re_e, a_im_e, b_re_e, b_im_e)
    sa_exp1: vec4<i32>,     // (c_re_e, c_im_e, n_skip, debug_flags)
    center_df: vec4<f32>,   // reference point as df complex (re_hi, re_lo, im_hi, im_lo); Magnet only
    // Reference offset (centre - reference point) as df complex, plane units
    // (re_hi, re_lo, im_hi, im_lo). Tier B adds it into each pixel's dc so the
    // delta is measured from the (possibly off-centre) reference point, not the
    // view centre (reference-point selection). Zero for a centre reference.
    ref_off_df: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
// Reference orbit Z_n at the view centre (tier B), each entry a double-float
// complex value packed as (re_hi, re_lo, im_hi, im_lo). Unused in tier A, but
// always bound so the pipeline layout is uniform.
@group(0) @binding(1) var<storage, read> reference: array<vec4<f32>>;
// Per-step power Z_n^p (double-float complex, same packing as `reference`), the
// leading coefficient of the complex/fractional tier-B delta (SPEC 3.3). Only
// read by the complex kernel; a dummy 1-element buffer is bound for integer p.
@group(0) @binding(2) var<storage, read> reference_p: array<vec4<f32>>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

// Full-screen triangle from vertex index; no vertex buffer.
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    out.pos = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

// Sentinel written for non-escaping (interior) pixels. Chosen far above any
// real mu (< max_iter <= 2^20) so shade can detect it without a flag channel.
const MU_INTERIOR: f32 = 1.0e30;

// Periodicity (interior) detection (SPEC 9.5, M8): a non-escaping orbit that
// revisits an earlier point within this squared tolerance is on an attracting
// cycle, so the pixel is interior and we stop early instead of grinding to
// max_iter. The threshold (|dz-diff| < 1e-8) sits far below where any exterior
// orbit coincidentally revisits, so escaping pixels are never misflagged.
const PERIOD_EPS2: f32 = 1.0e-16;

// Pauldelbrot glitch criterion (SPEC 3.4): a perturbation pixel is glitched when
// the true value |Z_m + d| falls far below the reference |Z_m| it is measured
// against, i.e. |z|^2 < GLITCH_TOL2 * |Z_m|^2 -- the delta then carries almost no
// significant bits (catastrophic cancellation in Z_m + d). Rebasing prevents this
// (it re-anchors whenever |z| < |d|, which fires long before this ratio), so a
// well-referenced pixel never trips it. tol = 1e-3 is the standard value.
const GLITCH_TOL2: f32 = 1.0e-6;

// ---------------------------------------------------------------------------
// Double-float (two f32) primitives. Error-free transforms after Dekker/Knuth,
// no FMA assumed. A double-float is a vec2<f32> = (hi, lo) with |lo| <= ulp(hi)/2
// so hi + lo carries ~48 significant bits.
// ---------------------------------------------------------------------------

fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let e = b - (s - a);
    return vec2<f32>(s, e);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    return vec2<f32>(s, e);
}

// Veltkamp split of an f32 into two 12-bit halves (2^12 + 1 = 4097).
fn split(a: f32) -> vec2<f32> {
    let c = 4097.0 * a;
    let hi = c - (c - a);
    let lo = a - hi;
    return vec2<f32>(hi, lo);
}

fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let aa = split(a);
    let bb = split(b);
    let e = ((aa.x * bb.x - p) + aa.x * bb.y + aa.y * bb.x) + aa.y * bb.y;
    return vec2<f32>(p, e);
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    var s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    s.y = s.y + t.x;
    s = quick_two_sum(s.x, s.y);
    s.y = s.y + t.y;
    s = quick_two_sum(s.x, s.y);
    return s;
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    var p = two_prod(a.x, b.x);
    p.y = p.y + (a.x * b.y + a.y * b.x);
    p = quick_two_sum(p.x, p.y);
    return p;
}

fn df_neg(a: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(-a.x, -a.y);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, df_neg(b));
}

// Double-float division after the QD (Bailey) long-division scheme: three
// Newton-style quotient digits, each correcting the running remainder.
fn df_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q1 = a.x / b.x;
    var r = df_sub(a, df_mul(b, vec2<f32>(q1, 0.0)));
    let q2 = r.x / b.x;
    r = df_sub(r, df_mul(b, vec2<f32>(q2, 0.0)));
    let q3 = r.x / b.x;
    let s = quick_two_sum(q1, q2);
    return df_add(s, vec2<f32>(q3, 0.0));
}

// ---------------------------------------------------------------------------
// floatexp (SPEC 3.6): value = (m.x + m.y) * 2^e, mantissa `m` a double-float
// normalized so |m.x| in [0.5, 1). The explicit i32 exponent decouples zoom
// depth from f32's ~1e-38 underflow, so tier-B deltas survive toward ~1e300
// while keeping the double-float ~48-bit mantissa (no precision regression).
// ---------------------------------------------------------------------------

struct FE {
    m: vec2<f32>,
    e: i32,
};

// Renormalize a (mantissa, exponent) pair so |m.x| in [0.5, 1). Scaling both
// mantissa components by an exact power of two (ldexp) is error-free.
fn fe_norm(m: vec2<f32>, e: i32) -> FE {
    if (m.x == 0.0) {
        return FE(vec2<f32>(0.0, 0.0), 0);
    }
    let r = frexp(m.x);          // m.x = r.fract * 2^r.exp, |r.fract| in [0.5,1)
    let s = ldexp(1.0, -r.exp);  // 2^-r.exp, exact
    return FE(vec2<f32>(m.x * s, m.y * s), e + r.exp);
}

fn fe_zero() -> FE {
    return FE(vec2<f32>(0.0, 0.0), 0);
}

fn fe_from_f32(x: f32) -> FE {
    return fe_norm(vec2<f32>(x, 0.0), 0);
}

fn fe_from_df(d: vec2<f32>) -> FE {
    return fe_norm(d, 0);
}

fn fe_neg(a: FE) -> FE {
    return FE(vec2<f32>(-a.m.x, -a.m.y), a.e);
}

// Multiply by two: exact, bump the exponent.
fn fe_two(a: FE) -> FE {
    return FE(a.m, a.e + 1);
}

// Align the smaller operand to the larger exponent, then add the mantissas.
// A term more than ~60 binary orders smaller than the other is negligible
// against the ~48-bit mantissa and is dropped.
fn fe_add(a: FE, b: FE) -> FE {
    if (a.m.x == 0.0) { return b; }
    if (b.m.x == 0.0) { return a; }
    if (a.e >= b.e) {
        let d = b.e - a.e;   // <= 0
        if (d < -60) { return a; }
        let bm = vec2<f32>(ldexp(b.m.x, d), ldexp(b.m.y, d));
        return fe_norm(df_add(a.m, bm), a.e);
    } else {
        let d = a.e - b.e;   // < 0
        if (d < -60) { return b; }
        let am = vec2<f32>(ldexp(a.m.x, d), ldexp(a.m.y, d));
        return fe_norm(df_add(am, b.m), b.e);
    }
}

fn fe_mul(a: FE, b: FE) -> FE {
    if (a.m.x == 0.0 || b.m.x == 0.0) {
        return fe_zero();
    }
    return fe_norm(df_mul(a.m, b.m), a.e + b.e);
}

// |a| < |b|, robust across the full exponent range (compare exponents first,
// then the dominant mantissa part). Used for the bailout and rebase tests.
fn fe_lt_abs(a: FE, b: FE) -> bool {
    let az = a.m.x == 0.0;
    let bz = b.m.x == 0.0;
    if (az || bz) { return az && !bz; }
    if (a.e != b.e) { return a.e < b.e; }
    return abs(a.m.x) < abs(b.m.x);
}

// Collapse to f32 (for the escaped magnitude fed to smooth_mu). Only called on
// O(1) escape values, where the exponent is near zero and ldexp is exact.
fn fe_to_f32(a: FE) -> f32 {
    return ldexp(a.m.x + a.m.y, a.e);
}

fn fe_sub(a: FE, b: FE) -> FE {
    return fe_add(a, fe_neg(b));
}

// Exact multiply/divide by two: only the exponent moves.
fn fe_half(a: FE) -> FE {
    if (a.m.x == 0.0) { return a; }
    return FE(a.m, a.e - 1);
}

fn fe_div(a: FE, b: FE) -> FE {
    if (a.m.x == 0.0) { return fe_zero(); }
    return fe_norm(df_div(a.m, b.m), a.e - b.e);
}

// Absolute value: flip the whole double-float mantissa when negative.
fn fe_abs(a: FE) -> FE {
    if (a.m.x < 0.0) { return FE(vec2<f32>(-a.m.x, -a.m.y), a.e); }
    return a;
}

// Do `a` and `b` share a sign? Treats zero as non-negative, so a component
// exactly at 0 is not counted as a sign flip (used for the abs-fold delta).
fn fe_same_sign(a: FE, b: FE) -> bool {
    return (a.m.x >= 0.0) == (b.m.x >= 0.0);
}

// Return `a` with the sign of `s` applied as a multiplier (sign(s)*|... a's own
// sign is unchanged when s>=0, negated when s<0). Computes `sign(s)*a` for the
// abs-fold linear term `sx*dx`.
fn fe_copysign_from(a: FE, s: FE) -> FE {
    if (s.m.x < 0.0) { return fe_neg(a); }
    return a;
}

// ---------------------------------------------------------------------------
// floatexp transcendentals for the complex/fractional tier-B delta (SPEC 3.6).
// The tier-B delta must hold ~48-bit (double-float) precision every iteration;
// a lingering near-boundary orbit takes thousands of steps, so a per-step error
// at the f32 (~1e-7) level would amplify catastrophically. These evaluate to
// double-float precision in three regimes: truly tiny args keep the leading term
// explicit in floatexp (exact to any zoom depth, no underflow); O(1)-but-<1 args
// use double-float Taylor/atanh series; only |x|>=1 (rare, near escape) falls
// back to the native f32 intrinsic.
// ---------------------------------------------------------------------------

// ln 2 and pi as double-floats, so range reduction keeps its bits at depth.
const LN2_HI: f32 = 0.6931472;
const LN2_LO: f32 = -1.9046542e-9;
const PI_HI: f32 = 3.1415927;
const PI_LO: f32 = -8.742278e-8;
const HALF_PI: f32 = 1.5707964;
const TWO_PI: f32 = 6.2831855;

// Below ~2^-7 the 4-term floatexp series is already at the double-float floor.
const TINY_E: i32 = -7;

fn ln2_fe() -> FE { return fe_from_df(vec2<f32>(LN2_HI, LN2_LO)); }
fn pi_fe() -> FE { return fe_from_df(vec2<f32>(PI_HI, PI_LO)); }
fn two_pi_fe() -> FE { return fe_two(pi_fe()); }

// Collapse an O(1)-magnitude floatexp to a double-float (exact for modest |e|).
fn fe_small_df(x: FE) -> vec2<f32> {
    return vec2<f32>(ldexp(x.m.x, x.e), ldexp(x.m.y, x.e));
}

// Double-float Taylor/atanh cores for |f| < 1 (enough terms for ~1e-13).
fn df_expm1_taylor(f: vec2<f32>) -> vec2<f32> {
    var term = f;
    var sum = f;
    for (var k: i32 = 2; k <= 16; k = k + 1) {
        term = df_div(df_mul(term, f), vec2<f32>(f32(k), 0.0));
        sum = df_add(sum, term);
    }
    return sum;
}
fn df_sin_taylor(f: vec2<f32>) -> vec2<f32> {
    let x2 = df_mul(f, f);
    var term = f;
    var sum = f;
    for (var j: i32 = 1; j <= 9; j = j + 1) {
        let d = f32((2 * j) * (2 * j + 1));
        term = df_div(df_mul(term, df_neg(x2)), vec2<f32>(d, 0.0));
        sum = df_add(sum, term);
    }
    return sum;
}
fn df_cos_taylor(f: vec2<f32>) -> vec2<f32> {
    let x2 = df_mul(f, f);
    var term = vec2<f32>(1.0, 0.0);
    var sum = vec2<f32>(1.0, 0.0);
    for (var j: i32 = 1; j <= 9; j = j + 1) {
        let d = f32((2 * j - 1) * (2 * j));
        term = df_div(df_mul(term, df_neg(x2)), vec2<f32>(d, 0.0));
        sum = df_add(sum, term);
    }
    return sum;
}
// ln(1+x) = 2*atanh(x/(2+x)); the atanh series converges fast for |x| < 1.
fn df_ln1p_taylor(x: vec2<f32>) -> vec2<f32> {
    let s = df_div(x, df_add(vec2<f32>(2.0, 0.0), x));
    let s2 = df_mul(s, s);
    var term = s;
    var sum = s;
    for (var j: i32 = 1; j <= 12; j = j + 1) {
        term = df_mul(term, s2);
        sum = df_add(sum, df_div(term, vec2<f32>(f32(2 * j + 1), 0.0)));
    }
    return df_mul(vec2<f32>(2.0, 0.0), sum);
}
fn df_atan_taylor(x: vec2<f32>) -> vec2<f32> {
    let x2 = df_mul(x, x);
    var term = x;
    var sum = x;
    for (var j: i32 = 1; j <= 14; j = j + 1) {
        term = df_mul(term, df_neg(x2));
        sum = df_add(sum, df_div(term, vec2<f32>(f32(2 * j + 1), 0.0)));
    }
    return sum;
}

// Natural log of a positive floatexp, double-float precise: ln = e*ln2 + ln(m),
// m the mantissa in [0.5,1), via the atanh series.
fn fe_ln(x: FE) -> FE {
    let ln_m = df_ln1p_taylor(df_sub(x.m, vec2<f32>(1.0, 0.0)));
    let e_ln2 = df_mul(vec2<f32>(f32(x.e), 0.0), vec2<f32>(LN2_HI, LN2_LO));
    return fe_from_df(df_add(e_ln2, ln_m));
}

// exp of a floatexp real argument, full-range result: reduce x = k*ln2 + f with
// |f| <= ln2/2, exp(x) = exp(f)*2^k. Double-float precise (native picks only k).
fn fe_exp(x: FE) -> FE {
    let k = round(fe_to_f32(x) / LN2_HI);
    let f = fe_sub(x, fe_mul(fe_from_f32(k), ln2_fe()));
    let ef = df_add(vec2<f32>(1.0, 0.0), df_expm1_taylor(fe_small_df(f)));
    return fe_norm(ef, i32(k));
}

// (sin b, cos b) for any b: reduce mod 2pi to [-pi,pi], then to [-pi/2,pi/2]
// (sign flip), then double-float Taylor (converges across [-pi/2,pi/2]). This is
// the large-argument range reduction for the p_im*ln|Z| phase (SPEC 3.6).
struct SinCos { s: FE, c: FE };
fn fe_sincos(b: FE) -> SinCos {
    let n = round(fe_to_f32(b) / TWO_PI);
    let r = fe_sub(b, fe_mul(fe_from_f32(n), two_pi_fe()));
    let rf = fe_to_f32(r);
    var rr = r;
    var sgn = 1.0;
    if (rf > HALF_PI) {
        rr = fe_sub(r, pi_fe());
        sgn = -1.0;
    } else if (rf < -HALF_PI) {
        rr = fe_add(r, pi_fe());
        sgn = -1.0;
    }
    let rdf = fe_small_df(rr);
    let s = df_sin_taylor(rdf);
    let c = df_cos_taylor(rdf);
    return SinCos(fe_from_df(vec2<f32>(sgn * s.x, sgn * s.y)),
                  fe_from_df(vec2<f32>(sgn * c.x, sgn * c.y)));
}

// log1p(x) = ln(1+x): tiny -> floatexp 4-term series (exact to any depth);
// moderate (|x| in ~[0.008,1)) -> double-float atanh; big |x|>=1 -> native.
fn fe_log1p_real(x: FE) -> FE {
    if (x.m.x == 0.0) { return x; }
    if (x.e >= 1) { return fe_ln(fe_add(fe_from_f32(1.0), x)); }
    if (x.e > TINY_E) { return fe_from_df(df_ln1p_taylor(fe_small_df(x))); }
    let x2 = fe_mul(x, x);
    let x3 = fe_mul(x2, x);
    let x4 = fe_mul(x3, x);
    var s = x;
    s = fe_sub(s, fe_mul(fe_from_f32(0.5), x2));
    s = fe_add(s, fe_mul(fe_from_f32(1.0 / 3.0), x3));
    s = fe_sub(s, fe_mul(fe_from_f32(0.25), x4));
    return s;
}

// expm1(x) = exp(x) - 1, same three regimes.
fn fe_expm1_real(x: FE) -> FE {
    if (x.m.x == 0.0) { return x; }
    if (x.e >= 1) { return fe_from_f32(exp(fe_to_f32(x)) - 1.0); }
    if (x.e > TINY_E) { return fe_from_df(df_expm1_taylor(fe_small_df(x))); }
    let x2 = fe_mul(x, x);
    let x3 = fe_mul(x2, x);
    let x4 = fe_mul(x3, x);
    var s = x;
    s = fe_add(s, fe_mul(fe_from_f32(0.5), x2));
    s = fe_add(s, fe_mul(fe_from_f32(1.0 / 6.0), x3));
    s = fe_add(s, fe_mul(fe_from_f32(1.0 / 24.0), x4));
    return s;
}

fn fe_sin_real(x: FE) -> FE {
    if (x.m.x == 0.0) { return x; }
    if (x.e >= 1) { return fe_from_f32(sin(fe_to_f32(x))); }
    if (x.e > TINY_E) { return fe_from_df(df_sin_taylor(fe_small_df(x))); }
    let x2 = fe_mul(x, x);
    let x3 = fe_mul(x2, x);
    let x5 = fe_mul(x3, x2);
    var s = x;
    s = fe_sub(s, fe_mul(fe_from_f32(1.0 / 6.0), x3));
    s = fe_add(s, fe_mul(fe_from_f32(1.0 / 120.0), x5));
    return s;
}

fn fe_atan_real(x: FE) -> FE {
    if (x.m.x == 0.0) { return x; }
    if (x.e >= 1) { return fe_from_f32(atan(fe_to_f32(x))); }
    if (x.e > TINY_E) { return fe_from_df(df_atan_taylor(fe_small_df(x))); }
    let x2 = fe_mul(x, x);
    let x3 = fe_mul(x2, x);
    let x5 = fe_mul(x3, x2);
    var s = x;
    s = fe_sub(s, fe_mul(fe_from_f32(1.0 / 3.0), x3));
    s = fe_add(s, fe_mul(fe_from_f32(0.2), x5));
    return s;
}

// ---------------------------------------------------------------------------
// floatexp complex. re/im are each a floatexp.
// ---------------------------------------------------------------------------

struct FEC {
    re: FE,
    im: FE,
};

fn fec_zero() -> FEC {
    return FEC(fe_zero(), fe_zero());
}

fn fec_one() -> FEC {
    return FEC(fe_from_f32(1.0), fe_zero());
}

// Scale a complex floatexp by a real floatexp `s`.
fn fec_scale(s: FE, a: FEC) -> FEC {
    return FEC(fe_mul(s, a.re), fe_mul(s, a.im));
}

fn fec_add(a: FEC, b: FEC) -> FEC {
    return FEC(fe_add(a.re, b.re), fe_add(a.im, b.im));
}

fn fec_mul(a: FEC, b: FEC) -> FEC {
    // (ar + ai i)(br + bi i) = (ar*br - ai*bi) + (ar*bi + ai*br) i
    let rr = fe_add(fe_mul(a.re, b.re), fe_neg(fe_mul(a.im, b.im)));
    let ii = fe_add(fe_mul(a.re, b.im), fe_mul(a.im, b.re));
    return FEC(rr, ii);
}

// |z|^2 as a floatexp (keeps range for the deep-zoom rebase/bailout tests).
fn fec_abs2(z: FEC) -> FE {
    return fe_add(fe_mul(z.re, z.re), fe_mul(z.im, z.im));
}

// Reference Z_m (stored as a double-float complex) promoted to floatexp.
fn ref_fec(m: u32) -> FEC {
    let r = reference[m];
    return FEC(fe_from_df(vec2<f32>(r.x, r.y)), fe_from_df(vec2<f32>(r.z, r.w)));
}

// Reference Z_m^p (stored as a double-float complex) promoted to floatexp.
fn ref_zpow_fec(m: u32) -> FEC {
    let r = reference_p[m];
    return FEC(fe_from_df(vec2<f32>(r.x, r.y)), fe_from_df(vec2<f32>(r.z, r.w)));
}

fn fec_conj(z: FEC) -> FEC {
    return FEC(z.re, fe_neg(z.im));
}

fn fec_sub(a: FEC, b: FEC) -> FEC {
    return FEC(fe_sub(a.re, b.re), fe_sub(a.im, b.im));
}

// Complex floatexp division a/b = a*conj(b) / |b|^2.
fn fec_div(a: FEC, b: FEC) -> FEC {
    let denom = fec_abs2(b);
    let num = fec_mul(a, fec_conj(b));
    return FEC(fe_div(num.re, denom), fe_div(num.im, denom));
}

// arg(z) via the native atan2 on a common-exponent collapse. atan2 is invariant
// to a shared positive scale, so factoring out the larger exponent keeps neither
// component from underflowing f32 at deep zoom.
fn fec_arg(z: FEC) -> f32 {
    var k = z.re.e;
    if (z.im.m.x != 0.0 && (z.re.m.x == 0.0 || z.im.e > z.re.e)) {
        k = z.im.e;
    }
    let rf = ldexp(z.re.m.x + z.re.m.y, z.re.e - k);
    let imf = ldexp(z.im.m.x + z.im.m.y, z.im.e - k);
    return atan2(imf, rf);
}

// Complex log1p(w) = ln(1+w) with the leading term kept explicit for tiny w.
//   Re = 0.5*log1p(2*wr + wr^2 + wi^2)   (= ln|1+w|)
//   Im = atan(wi/(1+wr))                 (arg is in the right half-plane: |w|<1)
fn fec_log1p(w: FEC) -> FEC {
    let wr = w.re;
    let wi = w.im;
    let t = fe_add(fe_two(wr), fe_add(fe_mul(wr, wr), fe_mul(wi, wi)));
    let lr = fe_half(fe_log1p_real(t));
    let onepwr = fe_add(fe_from_f32(1.0), wr);
    let li = fe_atan_real(fe_div(wi, onepwr));
    return FEC(lr, li);
}

// Complex expm1(q) = exp(q) - 1 (SPEC 3.6), cancellation-stable for small q:
//   Re = expm1(qr)*cos(qi) - 2*sin^2(qi/2),  Im = (expm1(qr)+1)*sin(qi)
// with cos(qi) = 1 - 2*sin^2(qi/2).
fn fec_expm1(q: FEC) -> FEC {
    let one = fe_from_f32(1.0);
    let em1 = fe_expm1_real(q.re);
    let sy = fe_sin_real(q.im);
    let sh = fe_sin_real(fe_half(q.im));
    let s2 = fe_two(fe_mul(sh, sh));
    let er = fe_sub(fe_mul(em1, fe_sub(one, s2)), s2);
    let ei = fe_mul(fe_add(em1, one), sy);
    return FEC(er, ei);
}

// Multiply by the fractal power p = p_re + p_im*i.
fn fec_mul_p(a: FEC) -> FEC {
    let pr = fe_from_f32(u.p_re);
    let pi = fe_from_f32(u.p_im);
    let rr = fe_sub(fe_mul(pr, a.re), fe_mul(pi, a.im));
    let ii = fe_add(fe_mul(pr, a.im), fe_mul(pi, a.re));
    return FEC(rr, ii);
}

// Principal complex power d^p = exp(p * log d) in floatexp, for the post-rebase
// Z_m = 0 step (where (Z_m + d)^p - Z_m^p = d^p). log d = ln|d| + i*arg d; the
// magnitude exp(p_re*ln|d| - p_im*arg) needs floatexp range (|d| is tiny), while
// the phase p_re*arg + p_im*ln|d| stays in the native sin/cos range at any
// headlessly reachable depth.
fn fec_pow_p(d: FEC) -> FEC {
    let abs2 = fec_abs2(d);
    if (abs2.m.x == 0.0) {
        return fec_zero();
    }
    let ln_d = fe_half(fe_ln(abs2));   // floatexp, double-float precise
    let arg_d = fec_arg(d);            // bounded angle (native atan2 is fine)
    // p*log d = (p_re*ln_d - p_im*arg_d) + i*(p_re*arg_d + p_im*ln_d).
    let a = fe_sub(fe_mul(fe_from_f32(u.p_re), ln_d), fe_from_f32(u.p_im * arg_d));
    let b = fe_add(fe_from_f32(u.p_re * arg_d), fe_mul(fe_from_f32(u.p_im), ln_d));
    let mag = fe_exp(a);
    let sc = fe_sincos(b);
    return FEC(fe_mul(mag, sc.c), fe_mul(mag, sc.s));
}

// Smooth (normalized) iteration count for z -> z^p + c from the escape iteration
// `n`, the escaped magnitude squared `m2`, and `base = Re(p)` (SPEC 3.2). At
// base == 2 this matches the classic p = 2 formula.
fn smooth_mu(n: u32, m2: f32, base: f32) -> f32 {
    let log_zn = 0.5 * log(m2);
    let nu = log(log_zn / log(2.0)) / log(base);
    return f32(n) + 1.0 - nu;
}

// f32 complex multiply.
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// f32 complex divide a/b = a*conj(b)/|b|^2. Caller guards |b|^2 != 0 (Tier 3 pole).
fn cdiv_f32(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let d = dot(b, b);
    return vec2<f32>(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / d;
}

// Integer complex power z^k (k >= 1) by repeated multiply. k == 2 reproduces
// the closed-form (x^2-y^2, 2xy) value.
fn cpow_int(z: vec2<f32>, k: i32) -> vec2<f32> {
    var acc = z;
    var j: i32 = 1;
    loop {
        if (j >= k) { break; }
        acc = cmul(acc, z);
        j = j + 1;
    }
    return acc;
}

// Binomial coefficient C(n, k) as f32. n <= 8 here, so the result is exact.
fn binom(n: i32, k: i32) -> f32 {
    var num: f32 = 1.0;
    var den: f32 = 1.0;
    for (var i: i32 = 1; i <= k; i = i + 1) {
        num = num * f32(n - k + i);
        den = den * f32(i);
    }
    return num / den;
}

// True when p = p_re + p_im*i is a real integer power >= 2 (integer fast paths).
fn power_is_integer() -> bool {
    return u.p_im == 0.0 && u.p_re >= 2.0 && round(u.p_re) == u.p_re;
}

// Abs-fold flags for the quadratic-class formulas (FORMULAS.md Tier 1). The same
// decode lives in `Formula::flags` on the CPU; keep the two in sync.
//   1 BurningShip  2 Tricorn  3 Celtic  4 Buffalo  5 Heart  6 Perpendicular
fn fold_x_of(f: u32) -> bool { return f == 1u || f == 4u || f == 5u; }
fn fold_y_of(f: u32) -> bool { return f == 1u || f == 4u || f == 6u; }
fn abs_re_of(f: u32) -> bool { return f == 3u || f == 4u; }
fn neg_im_of(f: u32) -> bool { return f == 2u; }

// One step of the folded quadratic g(z) in f32 (direct tier A). The real output
// is always x^2 - y^2 (a square is sign-blind to the input fold), optionally
// wrapped in abs; the fold reshapes the imaginary cross term 2*u*v, optionally
// negated (conjugation). Mirrors `hp_quad_step` on the CPU.
fn quad_step_f32(z: vec2<f32>, fx: bool, fy: bool, are: bool, nim: bool) -> vec2<f32> {
    var rx = z.x * z.x - z.y * z.y;
    if (are) { rx = abs(rx); }
    let uu = select(z.x, abs(z.x), fx);
    let vv = select(z.y, abs(z.y), fy);
    var ry = 2.0 * uu * vv;
    if (nim) { ry = -ry; }
    return vec2<f32>(rx, ry);
}

// f32 complex power z^p = exp(p * log z), principal branch (p = pr + pi*i).
// z == 0 maps to 0 (valid for Re(p) > 0). Used by the direct tier for
// fractional/complex powers; the deep (tier B) path is integer-only for now.
fn cpow_c(z: vec2<f32>, pr: f32, pi: f32) -> vec2<f32> {
    let r2 = dot(z, z);
    if (r2 == 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let ln_r = 0.5 * log(r2);
    let theta = atan2(z.y, z.x);
    let re_arg = pr * ln_r - pi * theta;
    let im_arg = pr * theta + pi * ln_r;
    let mag = exp(re_arg);
    return vec2<f32>(mag * cos(im_arg), mag * sin(im_arg));
}

// Tier A: direct iteration of z -> z^p + c. Integer p uses repeated multiply;
// fractional/complex p uses the exp(p*log z) form. Returns (mu, de_px): mu is
// the smooth count and de_px the exterior distance estimate in pixels
// (de = |z|*ln|z|/|dz| plane units / scale, dz tracked by dz'=p*z^{p-1}*dz+1).
// Interior pixels (max_iter or a detected cycle) return (MU_INTERIOR, 0).
// Returns vec4 (mu, de_px, glitch, 0); tier A has no reference, so glitch = 0.
fn solve_direct(c: vec2<f32>, scale: f32) -> vec4<f32> {
    let P = i32(round(u.p_re));
    let is_int = power_is_integer();
    // Abs-fold formulas (FORMULAS.md Tier 1) run the folded quadratic; they are
    // degree 2, ignore p, and (for now) do not track DE.
    let is_abs = u.formula != 0u;
    let fx = fold_x_of(u.formula);
    let fy = fold_y_of(u.formula);
    let are = abs_re_of(u.formula);
    let nim = neg_im_of(u.formula);
    let base = select(u.p_re, 2.0, is_abs);
    let track_de = u.de_shading != 0.0 && !is_abs;
    var z = vec2<f32>(0.0, 0.0);
    var dz = vec2<f32>(0.0, 0.0);
    let max_i = u32(u.max_iter);
    var i: u32 = 0u;
    var m2: f32 = 0.0;
    var interior = false;
    // Brent periodicity detection: compare z to a saved earlier orbit point.
    var z_chk = vec2<f32>(0.0, 0.0);
    var chk_valid = false;
    var chk_ctr: u32 = 0u;
    var chk_period: u32 = 8u;
    loop {
        if (i >= max_i) { break; }
        // Derivative dz' = p*z^{p-1}*dz + 1, using z at the current step (z_i).
        if (track_de) {
            if (is_int) {
                let zpm1 = cpow_int(z, P - 1);
                dz = cmul(vec2<f32>(u.p_re, 0.0), cmul(zpm1, dz)) + vec2<f32>(1.0, 0.0);
            } else {
                let zpm1 = cpow_c(z, u.p_re - 1.0, u.p_im);
                dz = cmul(vec2<f32>(u.p_re, u.p_im), cmul(zpm1, dz)) + vec2<f32>(1.0, 0.0);
            }
        }
        if (is_abs) {
            z = quad_step_f32(z, fx, fy, are, nim) + c;
        } else if (is_int) {
            z = cpow_int(z, P) + c;
        } else {
            z = cpow_c(z, u.p_re, u.p_im) + c;
        }
        m2 = dot(z, z);
        if (m2 > u.bailout2) { break; }
        // Periodicity: a converged cycle means the pixel is interior.
        if (chk_valid) {
            let dchk = z - z_chk;
            if (dot(dchk, dchk) < PERIOD_EPS2) { interior = true; break; }
        }
        chk_ctr = chk_ctr + 1u;
        if (chk_ctr >= chk_period) {
            z_chk = z;
            chk_valid = true;
            chk_ctr = 0u;
            chk_period = chk_period * 2u;
        }
        i = i + 1u;
    }
    if (i >= max_i || interior) {
        return vec4<f32>(MU_INTERIOR, 0.0, 0.0, 0.0);
    }
    let mu = smooth_mu(i, m2, base);
    if (!track_de) {
        return vec4<f32>(mu, 0.0, 0.0, 0.0);
    }
    let abs_z = sqrt(m2);
    let de_px = abs_z * log(abs_z) / (length(dz) * scale);
    return vec4<f32>(mu, de_px, 0.0, 0.0);
}

// Fixed cubic coefficient of the lacunary polynomial z -> z^2 + k*z^3 + c
// (FORMULAS.md Tier 2). Mirrors POLY_K in src/formula.rs; keep the two in sync.
const POLY_K: f32 = 1.0;

// Tier A: direct f32 iteration of the Phoenix map z_{n+1} = z_n^2 + c + p*z_{n-1}
// (FORMULAS.md Tier 2), p = (p_re, p_im) reusing the power uniform. Second-order
// (carries z_prev), degree 2, no DE. Interior = reached max_iter (no periodicity
// short-cut: a true cycle needs (z, z_prev) to repeat, and dropping it keeps the
// classification identical to the BigFloat oracle, which also runs to max_iter).
fn solve_direct_phoenix(c: vec2<f32>) -> vec4<f32> {
    let pc = vec2<f32>(u.p_re, u.p_im);
    var z = vec2<f32>(0.0, 0.0);
    var zprev = vec2<f32>(0.0, 0.0);
    let max_i = u32(u.max_iter);
    var i: u32 = 0u;
    var m2: f32 = 0.0;
    loop {
        if (i >= max_i) { break; }
        let znew = cmul(z, z) + c + cmul(pc, zprev);
        zprev = z;
        z = znew;
        m2 = dot(z, z);
        if (m2 > u.bailout2) { break; }
        i = i + 1u;
    }
    if (i >= max_i) {
        return vec4<f32>(MU_INTERIOR, 0.0, 0.0, 0.0);
    }
    return vec4<f32>(smooth_mu(i, m2, 2.0), 0.0, 0.0, 0.0);
}

// Tier A: direct f32 iteration of the lacunary cubic z -> z^2 + k*z^3 + c
// (FORMULAS.md Tier 2). Degree 3 (its z^3 term dominates past the bailout radius),
// so smooth_mu uses base 3. Interior = reached max_iter (oracle-consistent).
fn solve_direct_poly(c: vec2<f32>) -> vec4<f32> {
    var z = vec2<f32>(0.0, 0.0);
    let max_i = u32(u.max_iter);
    var i: u32 = 0u;
    var m2: f32 = 0.0;
    loop {
        if (i >= max_i) { break; }
        let z2 = cmul(z, z);
        let z3 = cmul(z2, z);
        z = z2 + POLY_K * z3 + c;
        m2 = dot(z, z);
        if (m2 > u.bailout2) { break; }
        i = i + 1u;
    }
    if (i >= max_i) {
        return vec4<f32>(MU_INTERIOR, 0.0, 0.0, 0.0);
    }
    return vec4<f32>(smooth_mu(i, m2, 3.0), 0.0, 0.0, 0.0);
}

// --- Tier 3 rational maps (FORMULAS.md Tier 3). Direct tier A only: no escape
// radius -- colour by root-convergence. Constants mirror src/reference.rs. -------
const RAT_CONV_EPS2: f32 = 1.0e-10; // |z_{n+1}-z_n|^2 below which converged
const RAT_POLE_EPS2: f32 = 1.0e-16; // |denominator|^2 below which we are at a pole
const NOVA_SQUASH_K: f32 = 8.0;     // Nova sub-count squash s = n/(n+K)

// Continuous crossing fraction of the convergence threshold between two
// successive squared steps (before/after). Mirrors reference::conv_frac.
fn conv_frac(d2_prev: f32, d2: f32, eps2: f32) -> f32 {
    if (!(d2_prev > eps2) || !(d2 > 0.0) || !(d2_prev > d2)) {
        return 0.0;
    }
    return clamp(log(d2_prev / eps2) / log(d2_prev / d2), 0.0, 1.0);
}

// Tier A: Nova / relaxed Newton z -> z - (z^3-1)/(3 z^2) + c, z_0 = 1 (p=3, a=1).
// mu = root_index + squashed smooth convergence sub-count in [0,1): the integer
// part is the basin colour (nearest cube root of unity by angle), the fraction
// the watercolour convergence gradient. Pole / divergence / non-convergence ->
// MU_INTERIOR (black). Mirrors reference::nova_mu_hp exactly (same iteration
// index and d2_prev bookkeeping so the CPU oracle and GPU agree).
fn solve_direct_nova(c: vec2<f32>) -> vec4<f32> {
    var z = vec2<f32>(1.0, 0.0);
    let max_i = u32(u.max_iter);
    var i: u32 = 0u;
    var d2_prev: f32 = 1.0e30;
    var d2: f32 = 0.0;
    var converged = false;
    loop {
        if (i >= max_i) { break; }
        let z2 = cmul(z, z);
        let z3 = cmul(z2, z);
        let den = 3.0 * z2;              // 3 z^2
        if (dot(den, den) < RAT_POLE_EPS2) { break; } // pole guard (z -> 0)
        let corr = cdiv_f32(z3 - vec2<f32>(1.0, 0.0), den);
        let znew = z - corr + c;
        let delta = znew - z;
        d2 = dot(delta, delta);
        z = znew;
        if (d2 < RAT_CONV_EPS2) { converged = true; break; }
        if (dot(z, z) > u.bailout2) { break; } // divergence: not a basin -> black
        d2_prev = d2;
        i = i + 1u;
    }
    if (!converged) {
        return vec4<f32>(MU_INTERIOR, 0.0, 0.0, 0.0);
    }
    let frac = conv_frac(d2_prev, d2, RAT_CONV_EPS2);
    let smooth_n = max(0.0, f32(i) - 1.0 + frac);
    let sub = smooth_n / (smooth_n + NOVA_SQUASH_K);
    // Nearest cube root of unity by angle: roots at 0, +-2pi/3 -> {0, 1, 2}.
    let kf = round(atan2(z.y, z.x) / (6.283185307179586 / 3.0));
    let k = kf - floor(kf / 3.0) * 3.0;
    return vec4<f32>(k + sub, 0.0, 0.0, 0.0);
}

// Tier A: Magnet I z -> ((z^2 + c - 1)/(2 z + c - 2))^2, z_0 = 0. Colour by the
// smooth count of the first stopping event (converge to a fixed point OR escape);
// pole / max_iter -> MU_INTERIOR. Mirrors reference::magnet_mu_hp exactly.
fn solve_direct_magnet(c: vec2<f32>) -> vec4<f32> {
    var z = vec2<f32>(0.0, 0.0);
    let cm1 = c - vec2<f32>(1.0, 0.0);
    let cm2 = c - vec2<f32>(2.0, 0.0);
    let max_i = u32(u.max_iter);
    var i: u32 = 0u;
    var d2_prev: f32 = 1.0e30;
    var d2: f32 = 0.0;
    var m2: f32 = 0.0;
    var converged = false;
    var escaped = false;
    loop {
        if (i >= max_i) { break; }
        let num = cmul(z, z) + cm1;     // z^2 + c - 1
        let den = 2.0 * z + cm2;        // 2 z + c - 2
        if (dot(den, den) < RAT_POLE_EPS2) { break; } // pole guard
        let r = cdiv_f32(num, den);
        let znew = cmul(r, r);          // (num/den)^2
        let delta = znew - z;
        d2 = dot(delta, delta);
        z = znew;
        m2 = dot(z, z);
        if (d2 < RAT_CONV_EPS2) { converged = true; break; }
        if (m2 > u.bailout2) { escaped = true; break; }
        d2_prev = d2;
        i = i + 1u;
    }
    if (converged) {
        let frac = conv_frac(d2_prev, d2, RAT_CONV_EPS2);
        return vec4<f32>(max(0.0, f32(i) - 1.0 + frac), 0.0, 0.0, 0.0);
    }
    if (escaped) {
        return vec4<f32>(smooth_mu(i, m2, 2.0), 0.0, 0.0, 0.0);
    }
    return vec4<f32>(MU_INTERIOR, 0.0, 0.0, 0.0);
}

// --- Tier 4 transcendental maps (FORMULAS.md Tier 4), direct-tier gallery mode.
// UNBOUNDED orbits with NO |z|>R escape radius: escape is detected on the
// direction the map blows up. Mirror reference::sinz_mu_hp / expz_mu_hp exactly.
const SIN_IM_BAILOUT: f32 = 50.0; // |Im z| escape for c*sin(z)
const EXP_RE_BAILOUT: f32 = 50.0; // Re z escape for c*exp(z)

// f32 complex sine sin(x+iy) = (sin x cosh y, cos x sinh y). cosh/sinh from exp.
fn csin(z: vec2<f32>) -> vec2<f32> {
    let ey = exp(z.y);
    let eny = exp(-z.y);
    return vec2<f32>(sin(z.x) * 0.5 * (ey + eny), cos(z.x) * 0.5 * (ey - eny));
}

// f32 complex exponential exp(x+iy) = e^x (cos y, sin y).
fn cexp(z: vec2<f32>) -> vec2<f32> {
    let ex = exp(z.x);
    return vec2<f32>(ex * cos(z.y), ex * sin(z.y));
}

// Linear crossing fraction of a transcendental escape threshold r between the
// previous boundary value and the current one (which crossed above r). Mirrors
// reference::trans_cross_frac; degenerate (non-increasing) steps yield 0.
fn trans_cross_frac(prev: f32, cur: f32, r: f32) -> f32 {
    if (cur > prev) {
        return clamp((r - prev) / (cur - prev), 0.0, 1.0);
    }
    return 0.0;
}

// Tier A: sine parameter plane z -> c*sin(z), z_0 = pi/2 (critical point of sin).
// Escape on |Im z| > R (sin blows up exponentially in Im); mu = i + crossing
// fraction. Non-escape -> MU_INTERIOR (black). Mirrors reference::sinz_mu_hp.
fn solve_direct_sinz(c: vec2<f32>) -> vec4<f32> {
    var z = vec2<f32>(1.5707963267948966, 0.0); // pi/2
    let max_i = u32(u.max_iter);
    var prev: f32 = 0.0; // |Im z_0| = 0
    var i: u32 = 0u;
    loop {
        if (i >= max_i) { break; }
        z = cmul(c, csin(z));
        let cur = abs(z.y);
        if (cur > SIN_IM_BAILOUT) {
            return vec4<f32>(f32(i) + trans_cross_frac(prev, cur, SIN_IM_BAILOUT), 0.0, 0.0, 0.0);
        }
        prev = cur;
        i = i + 1u;
    }
    return vec4<f32>(MU_INTERIOR, 0.0, 0.0, 0.0);
}

// Tier A: exponential map z -> c*exp(z), z_0 = 0 (asymptotic value). Escape on
// Re z > R (exp blows up in Re); mu = i + crossing fraction. Non-escape ->
// MU_INTERIOR (black). Mirrors reference::expz_mu_hp.
fn solve_direct_expz(c: vec2<f32>) -> vec4<f32> {
    var z = vec2<f32>(0.0, 0.0);
    let max_i = u32(u.max_iter);
    var prev: f32 = 0.0; // Re z_0 = 0
    var i: u32 = 0u;
    loop {
        if (i >= max_i) { break; }
        z = cmul(c, cexp(z));
        let cur = z.x;
        if (cur > EXP_RE_BAILOUT) {
            return vec4<f32>(f32(i) + trans_cross_frac(prev, cur, EXP_RE_BAILOUT), 0.0, 0.0, 0.0);
        }
        prev = cur;
        i = i + 1u;
    }
    return vec4<f32>(MU_INTERIOR, 0.0, 0.0, 0.0);
}

// Series-approximation seed (tier C, integer p, SPEC 3.5): the delta at
// iteration n_skip as the truncated series A*dc + B*dc^2 + C*dc^3, evaluated in
// floatexp complex. Coefficients are read from the uniform (mantissa pairs +
// exponents); at deep zoom they exceed f32 range (they grow like 1/dc^k), which
// is exactly why they are carried as floatexp.
fn sa_seed(dc: FEC) -> FEC {
    let a = FEC(FE(u.sa_a_m.xy, u.sa_exp0.x), FE(u.sa_a_m.zw, u.sa_exp0.y));
    let b = FEC(FE(u.sa_b_m.xy, u.sa_exp0.z), FE(u.sa_b_m.zw, u.sa_exp0.w));
    let c = FEC(FE(u.sa_c_m.xy, u.sa_exp1.x), FE(u.sa_c_m.zw, u.sa_exp1.y));
    let dc2 = fec_mul(dc, dc);
    let dc3 = fec_mul(dc2, dc);
    return fec_add(fec_add(fec_mul(a, dc), fec_mul(b, dc2)), fec_mul(c, dc3));
}

// Derivative of the series seed w.r.t. c: d(d)/dc = A + 2*B*dc + 3*C*dc^2 (M8
// distance estimation). Seeds dz at n_skip so DE works under series
// approximation (tier C); dc = c - center so d(dc)/dc = 1.
fn sa_seed_deriv(dc: FEC) -> FEC {
    let a = FEC(FE(u.sa_a_m.xy, u.sa_exp0.x), FE(u.sa_a_m.zw, u.sa_exp0.y));
    let b = FEC(FE(u.sa_b_m.xy, u.sa_exp0.z), FE(u.sa_b_m.zw, u.sa_exp0.w));
    let c = FEC(FE(u.sa_c_m.xy, u.sa_exp1.x), FE(u.sa_c_m.zw, u.sa_exp1.y));
    let dc2 = fec_mul(dc, dc);
    let bt = fec_scale(fe_from_f32(2.0), fec_mul(b, dc));
    let ct = fec_scale(fe_from_f32(3.0), fec_mul(c, dc2));
    return fec_add(a, fec_add(bt, ct));
}

// Tier B: perturbation in floatexp. `dc` is this pixel's offset from the
// reference centre. For integer power P the delta recurrence is the finite
// binomial expansion of (Z_m + d)^P - Z_m^P, which is cancellation-free:
//   d -> sum_{j=1..P} C(P,j) * Z_m^{P-j} * d^j + dc
// (P == 2 reduces term-for-term to 2*Z_m*d + d^2 + dc). Rebasing (d <- Z_m + d;
// m <- 0) fires when the full value |Z_m + d| < |d| or the reference orbit runs
// out, keeping the delta from losing all its bits even at extreme depth.
// Carrying d/z/dc as floatexp adds the exponent range the raw double-float
// lacked (survives past ~1e35).
fn solve_perturb(dc: FEC, scale: FE) -> vec4<f32> {
    let max_i = u32(u.max_iter);
    let ref_len = u32(u.ref_len);
    let bail = fe_from_f32(u.bailout2);
    let P = i32(round(u.p_re));
    let track_de = u.de_shading != 0.0;
    // Debug/validation flags packed in the free sa_exp1.w slot.
    let no_rebase = (u.sa_exp1.w & 1) != 0;
    let glitch_report = (u.sa_exp1.w & 2) != 0;
    var glitched = false;
    var d = fec_zero();
    var dz = fec_zero();  // derivative d(d)/dc = d(z)/dc (M8 distance estimation)
    var m: u32 = 0u;   // reference index for the current delta
    var n: u32 = 0u;   // true pixel iteration count
    var z = fec_zero();
    var m2: f32 = 0.0;
    var abs2_z = fe_zero();
    var interior = false;
    // Brent periodicity detection (interior): compare z to a saved orbit point.
    var z_chk = fec_zero();
    var chk_valid = false;
    var chk_ctr: u32 = 0u;
    var chk_period: u32 = 8u;
    let eps2 = fe_from_f32(PERIOD_EPS2);
    // Series approximation (tier C, SPEC 3.5): if the CPU found a valid skip,
    // seed d directly from the truncated series at iteration n_skip and start
    // the exact iteration there. n_skip < ref_len is guaranteed by the CPU, so
    // Z_{n_skip} exists (m tracks n until the first rebase).
    let n_skip = u32(max(0, u.sa_exp1.z));
    if (n_skip > 0u) {
        d = sa_seed(dc);
        if (track_de) { dz = sa_seed_deriv(dc); }
        n = n_skip;
        m = n_skip;
    }
    loop {
        if (n >= max_i) { break; }
        let zm = ref_fec(m);
        // Derivative dz' = p*z_n^{p-1}*dz + 1, using the full value z_n = Z_m + d
        // (before this step's delta update).
        if (track_de) {
            let z_full = fec_add(zm, d);
            var zpm1 = fec_one();
            for (var i: i32 = 1; i < P; i = i + 1) {
                zpm1 = fec_mul(zpm1, z_full);
            }
            dz = fec_add(fec_scale(fe_from_f32(u.p_re), fec_mul(zpm1, dz)), fec_one());
        }
        // Powers of Z_m: zpow[i] = Z_m^i for i = 0..P-1 (P <= 8).
        var zpow: array<FEC, 8>;
        zpow[0] = fec_one();
        for (var i: i32 = 1; i < P; i = i + 1) {
            zpow[i] = fec_mul(zpow[i - 1], zm);
        }
        // d' = dc + sum_{j=1..P} C(P,j) * Z_m^{P-j} * d^j
        var acc = dc;
        var dj = fec_one();  // running d^j
        for (var j: i32 = 1; j <= P; j = j + 1) {
            dj = fec_mul(dj, d);
            let coeff = fe_from_f32(binom(P, j));
            acc = fec_add(acc, fec_scale(coeff, fec_mul(zpow[P - j], dj)));
        }
        d = acc;
        m = m + 1u;
        n = n + 1u;

        if (m >= ref_len) {
            // Reference ended: rebase against Z_0 = 0, so the full value is d.
            z = d;
            m = 0u;
            abs2_z = fec_abs2(z);
        } else {
            z = fec_add(ref_fec(m), d);
            abs2_z = fec_abs2(z);
            if (!no_rebase && fe_lt_abs(abs2_z, fec_abs2(d))) {
                d = z;   // magnitude preserved, delta re-anchored to Z_0
                m = 0u;
            }
        }

        // Pauldelbrot glitch check against the (post-rebase) reference m. With
        // rebasing on this never fires (after a rebase Z_m = 0; otherwise
        // |z| >= 0.5|Z_m| >> tol|Z_m|); with rebasing disabled a dipping orbit
        // trips it, so the counter rises -- the instrumentation's whole point.
        let zref2 = fec_abs2(ref_fec(m));
        if (fe_lt_abs(abs2_z, fe_mul(fe_from_f32(GLITCH_TOL2), zref2))) {
            glitched = true;
        }

        if (fe_lt_abs(bail, abs2_z)) {
            m2 = fe_to_f32(abs2_z);
            break;
        }
        // Periodicity: the full value revisiting a saved point means interior.
        if (chk_valid) {
            if (fe_lt_abs(fec_abs2(fec_sub(z, z_chk)), eps2)) {
                interior = true;
                break;
            }
        }
        chk_ctr = chk_ctr + 1u;
        if (chk_ctr >= chk_period) {
            z_chk = z;
            chk_valid = true;
            chk_ctr = 0u;
            chk_period = chk_period * 2u;
        }
    }
    let gflag = select(0.0, 1.0, glitched && glitch_report);
    if (n >= max_i || interior) {
        return vec4<f32>(MU_INTERIOR, 0.0, gflag, 0.0);
    }
    // n was incremented before the escape test, so the escaped value is z_n;
    // tier A reports the pre-increment count, so subtract one to match it.
    let mu = smooth_mu(n - 1u, m2, u.p_re);
    if (!track_de) {
        return vec4<f32>(mu, 0.0, gflag, 0.0);
    }
    // Exterior distance estimate in pixels, in log space to keep floatexp range:
    // de_px = |z|*ln|z| / (|dz|*scale). ln|z| = 0.5*ln|z|^2 > 0 (|z| > bailout).
    let ln_absz = fe_half(fe_ln(abs2_z));
    let ln_lnabsz = fe_ln(ln_absz);
    let ln_absdz = fe_half(fe_ln(fec_abs2(dz)));
    let ln_scale = fe_ln(scale);
    let ln_de = fe_sub(fe_sub(fe_add(ln_absz, ln_lnabsz), ln_absdz), ln_scale);
    return vec4<f32>(mu, exp(fe_to_f32(ln_de)), gflag, 0.0);
}

// Tier B for fractional/complex power p (SPEC 3.3). The delta recurrence has no
// finite binomial, so it uses the closed form
//   d' = Z_m^p * expm1(p * log1p(d/Z_m)) + dc
// with Z_m^p read from the precomputed `reference_p` buffer. Rebasing sets
// m = 0 (Z_m = Z_0 = 0); that step degenerates to d' = d^p + dc, evaluated via
// the principal complex power. All arithmetic is floatexp so the tiny delta
// neither underflows nor loses its leading bits, and log1p is only reached for
// |d/Z_m| < 1 (guaranteed by rebasing), keeping the principal branch valid.
fn solve_perturb_complex(dc: FEC) -> vec4<f32> {
    let max_i = u32(u.max_iter);
    let ref_len = u32(u.ref_len);
    let bail = fe_from_f32(u.bailout2);
    let no_rebase = (u.sa_exp1.w & 1) != 0;
    let glitch_report = (u.sa_exp1.w & 2) != 0;
    var glitched = false;
    var d = fec_zero();
    var m: u32 = 0u;   // reference index for the current delta
    var n: u32 = 0u;   // true pixel iteration count
    var z = fec_zero();
    var m2: f32 = 0.0;
    loop {
        if (n >= max_i) { break; }
        let zm = ref_fec(m);
        var dd: FEC;
        if (zm.re.m.x == 0.0 && zm.im.m.x == 0.0) {
            // Z_m = 0 (post-rebase / Z_0): (Z_m + d)^p - Z_m^p = d^p.
            dd = fec_add(fec_pow_p(d), dc);
        } else {
            let w = fec_div(d, zm);
            let l = fec_log1p(w);
            var q = fec_mul_p(l);
            // Branch fix: the fractal uses the principal power each step, but the
            // factored form Z_m^p*(1+w)^p follows the analytic continuation. When
            // Arg(Z_m+d) = Arg(Z_m) + arg(1+w) leaves (-pi,pi], the principal
            // value differs by exp(-2*pi*i*k*p); fold that wrap into q so expm1
            // yields the principal (Z_m+d)^p - Z_m^p. For real p the factor has
            // unit magnitude (a phase); for complex p it rescales the delta, so
            // omitting it makes the magnitude drift catastrophically at depth.
            let ksum = fec_arg(zm) + fe_to_f32(l.im);
            let k = round(ksum / TWO_PI);
            if (k != 0.0) {
                let tp = TWO_PI * k;
                q.re = fe_add(q.re, fe_from_f32(tp * u.p_im));
                q.im = fe_sub(q.im, fe_from_f32(tp * u.p_re));
            }
            let e = fec_expm1(q);
            dd = fec_add(fec_mul(ref_zpow_fec(m), e), dc);
        }
        d = dd;
        m = m + 1u;
        n = n + 1u;

        var abs2_z: FE;
        if (m >= ref_len) {
            z = d;
            m = 0u;
            abs2_z = fec_abs2(z);
        } else {
            z = fec_add(ref_fec(m), d);
            abs2_z = fec_abs2(z);
            if (!no_rebase && fe_lt_abs(abs2_z, fec_abs2(d))) {
                d = z;
                m = 0u;
            }
        }

        // Pauldelbrot glitch check against the (post-rebase) reference m.
        let zref2 = fec_abs2(ref_fec(m));
        if (fe_lt_abs(abs2_z, fe_mul(fe_from_f32(GLITCH_TOL2), zref2))) {
            glitched = true;
        }

        if (fe_lt_abs(bail, abs2_z)) {
            m2 = fe_to_f32(abs2_z);
            break;
        }
    }
    let gflag = select(0.0, 1.0, glitched && glitch_report);
    if (n >= max_i) {
        return vec4<f32>(MU_INTERIOR, 0.0, gflag, 0.0);
    }
    // DE is not yet implemented for the complex/fractional kernel (M8 remaining);
    // report de = 0 so shade leaves those pixels un-darkened.
    return vec4<f32>(smooth_mu(n - 1u, m2, u.p_re), 0.0, gflag, 0.0);
}

// Tier B for the quadratic abs-fold formulas (FORMULAS.md Tier 1: Burning Ship,
// Tricorn, Celtic, Buffalo, Heart, Perpendicular). The map folds z with abs on
// selected components before/after squaring, which is non-holomorphic, so there
// is no complex-derivative delta -- but it is still piecewise the quadratic, and
// the perturbation delta is cancellation-free once each folded component's delta
// is formed with the reference component's sign:
//   folded input delta du = |Zx + dx| - |Zx|  (= sign(Zx)*dx while no sign flip;
//     the exact |.|-|.| difference on a flip, the regime rebasing then handles)
//   d(X^2 - Y^2) = 2 Zx dx + dx^2 - 2 Zy dy - dy^2      (real, pre-abs)
//   d(2 u v)     = 2 (U dv + V du + du dv)               (imag, pre-conj)
// with U/V the folded reference components. abs_re wraps the real output in abs
// (Celtic/Buffalo, same sign-flip trick against Zx^2-Zy^2); neg_im conjugates
// (Tricorn). Rebasing works because g(0) = 0 for every fold, so after a rebase
// (Z_m = 0) the step degenerates to g(d) + dc. All arithmetic is floatexp, so
// the delta neither underflows nor loses its leading bits at depth. Series
// approximation does not apply (non-holomorphic), and DE is not tracked here
// (de = 0; shade leaves those pixels un-darkened).
fn solve_perturb_absquad(dc: FEC, scale: FE) -> vec4<f32> {
    let max_i = u32(u.max_iter);
    let ref_len = u32(u.ref_len);
    let bail = fe_from_f32(u.bailout2);
    let no_rebase = (u.sa_exp1.w & 1) != 0;
    let glitch_report = (u.sa_exp1.w & 2) != 0;
    let fx = fold_x_of(u.formula);
    let fy = fold_y_of(u.formula);
    let are = abs_re_of(u.formula);
    let nim = neg_im_of(u.formula);
    var glitched = false;
    var d = fec_zero();
    var m: u32 = 0u;
    var n: u32 = 0u;
    var z = fec_zero();
    var m2: f32 = 0.0;
    var abs2_z = fe_zero();
    var interior = false;
    var z_chk = fec_zero();
    var chk_valid = false;
    var chk_ctr: u32 = 0u;
    var chk_period: u32 = 8u;
    let eps2 = fe_from_f32(PERIOD_EPS2);
    loop {
        if (n >= max_i) { break; }
        let zm = ref_fec(m);
        let zx = zm.re;
        let zy = zm.im;
        let dx = d.re;
        let dy = d.im;
        // Folded input deltas du/dv and the folded reference components U/V.
        var du = dx;
        var uu = zx;
        if (fx) {
            uu = fe_abs(zx);
            let xf = fe_add(zx, dx);
            if (fe_same_sign(xf, zx)) { du = fe_copysign_from(dx, zx); }
            else { du = fe_sub(fe_abs(xf), uu); }
        }
        var dv = dy;
        var vv = zy;
        if (fy) {
            vv = fe_abs(zy);
            let yf = fe_add(zy, dy);
            if (fe_same_sign(yf, zy)) { dv = fe_copysign_from(dy, zy); }
            else { dv = fe_sub(fe_abs(yf), vv); }
        }
        // Pre-abs real delta: d(X^2 - Y^2) = 2 Zx dx + dx^2 - 2 Zy dy - dy^2.
        let rdx = fe_sub(
            fe_add(fe_mul(fe_two(zx), dx), fe_mul(dx, dx)),
            fe_add(fe_mul(fe_two(zy), dy), fe_mul(dy, dy)));
        // Pre-conj imag delta: d(2 u v) = 2 (U dv + V du + du dv).
        let rdy = fe_two(fe_add(fe_add(fe_mul(uu, dv), fe_mul(vv, du)), fe_mul(du, dv)));
        var real_delta = rdx;
        if (are) {
            // Output real = |X^2 - Y^2|; delta vs reference |Zx^2 - Zy^2| with the
            // same sign-flip handling (the reference stored |Zx^2-Zy^2|).
            let rref = fe_sub(fe_mul(zx, zx), fe_mul(zy, zy));
            let rfull = fe_add(rref, rdx);
            if (fe_same_sign(rfull, rref)) { real_delta = fe_copysign_from(rdx, rref); }
            else { real_delta = fe_sub(fe_abs(rfull), fe_abs(rref)); }
        }
        var imag_delta = rdy;
        if (nim) { imag_delta = fe_neg(rdy); }
        d = FEC(fe_add(real_delta, dc.re), fe_add(imag_delta, dc.im));
        m = m + 1u;
        n = n + 1u;

        if (m >= ref_len) {
            z = d;
            m = 0u;
            abs2_z = fec_abs2(z);
        } else {
            z = fec_add(ref_fec(m), d);
            abs2_z = fec_abs2(z);
            if (!no_rebase && fe_lt_abs(abs2_z, fec_abs2(d))) {
                d = z;
                m = 0u;
            }
        }

        let zref2 = fec_abs2(ref_fec(m));
        if (fe_lt_abs(abs2_z, fe_mul(fe_from_f32(GLITCH_TOL2), zref2))) {
            glitched = true;
        }

        if (fe_lt_abs(bail, abs2_z)) {
            m2 = fe_to_f32(abs2_z);
            break;
        }
        if (chk_valid) {
            if (fe_lt_abs(fec_abs2(fec_sub(z, z_chk)), eps2)) {
                interior = true;
                break;
            }
        }
        chk_ctr = chk_ctr + 1u;
        if (chk_ctr >= chk_period) {
            z_chk = z;
            chk_valid = true;
            chk_ctr = 0u;
            chk_period = chk_period * 2u;
        }
    }
    let gflag = select(0.0, 1.0, glitched && glitch_report);
    if (n >= max_i || interior) {
        return vec4<f32>(MU_INTERIOR, 0.0, gflag, 0.0);
    }
    // All abs-fold formulas are degree 2, so smooth_mu uses base 2.
    return vec4<f32>(smooth_mu(n - 1u, m2, 2.0), 0.0, gflag, 0.0);
}

// Tier B for the Phoenix map z_{n+1} = z_n^2 + c + p*z_{n-1} (FORMULAS.md Tier 2).
// The p*z_{n-1} term cancels between the true orbit and the reference recurrence
// Z_{n+1} = Z_n^2 + C + p*Z_{n-1}, so the perturbation delta is cancellation-free
// and second-order in the delta alone:
//   d' = 2*Z_m*d + d^2 + dc + p*d_prev
// It reads only Z_m from the reference; d/d_prev are carried locally. Rebasing is
// the two-term analogue: when the current full value |Z_m + d| < |d|, re-anchor
// BOTH deltas to Z_0 = 0 / Z_{-1} = 0 -- d <- Z_m + d, d_prev <- Z_{m-1} + d_prev
// -- so the next step (Z_0 = 0) degenerates to d' = d^2 + dc + p*d_prev, which is
// exactly g(z_n) + c with z_n = d, z_{n-1} = d_prev (g(0) = 0 preserves it). The
// previous reference term Z_{m-1} is read from the second buffer (reference_p,
// carrying z_prev for Phoenix) via ref_zpow_fec(m) = Z_{m-1}. All floatexp, so
// the delta keeps its bits at depth. SA/DE do not apply; interior = max_iter.
fn solve_perturb_phoenix(dc: FEC) -> vec4<f32> {
    let max_i = u32(u.max_iter);
    let ref_len = u32(u.ref_len);
    let bail = fe_from_f32(u.bailout2);
    let no_rebase = (u.sa_exp1.w & 1) != 0;
    let glitch_report = (u.sa_exp1.w & 2) != 0;
    let pc = FEC(fe_from_f32(u.p_re), fe_from_f32(u.p_im));
    var glitched = false;
    var d = fec_zero();
    var dprev = fec_zero();
    var m: u32 = 0u;
    var n: u32 = 0u;
    var abs2_z = fe_zero();
    var m2: f32 = 0.0;
    loop {
        if (n >= max_i) { break; }
        let zm = ref_fec(m);
        let two_zm = fec_scale(fe_from_f32(2.0), zm);
        // d' = dc + 2*Z_m*d + d^2 + p*d_prev.
        let dnew = fec_add(
            fec_add(fec_add(dc, fec_mul(two_zm, d)), fec_mul(d, d)),
            fec_mul(pc, dprev));
        dprev = d;
        d = dnew;
        m = m + 1u;
        n = n + 1u;

        if (m >= ref_len) {
            // Reference ended (its centre escaped): re-anchor to Z_0 = 0 (mirrors
            // the sibling kernels). Chosen deep windows keep the reference bounded
            // so this fallback is not the accuracy-critical path.
            m = 0u;
            abs2_z = fec_abs2(d);
        } else {
            let z = fec_add(ref_fec(m), d);
            abs2_z = fec_abs2(z);
            if (!no_rebase && fe_lt_abs(abs2_z, fec_abs2(d))) {
                // Two-term rebase: both deltas become full values vs Z_0/Z_{-1}=0.
                dprev = fec_add(ref_zpow_fec(m), dprev); // Z_{m-1} + d_prev
                d = z;                                   // Z_m + d
                m = 0u;
            }
        }

        let zref2 = fec_abs2(ref_fec(m));
        if (fe_lt_abs(abs2_z, fe_mul(fe_from_f32(GLITCH_TOL2), zref2))) {
            glitched = true;
        }
        if (fe_lt_abs(bail, abs2_z)) {
            m2 = fe_to_f32(abs2_z);
            break;
        }
    }
    let gflag = select(0.0, 1.0, glitched && glitch_report);
    if (n >= max_i) {
        return vec4<f32>(MU_INTERIOR, 0.0, gflag, 0.0);
    }
    return vec4<f32>(smooth_mu(n - 1u, m2, 2.0), 0.0, gflag, 0.0);
}

// Tier B for the lacunary cubic z -> z^2 + k*z^3 + c (FORMULAS.md Tier 2). The
// delta is the finite binomial sum of (Z_m + d)^2 + k*(Z_m + d)^3 - (Z_m^2 +
// k*Z_m^3), cancellation-free:
//   d' = (2*Z_m + 3k*Z_m^2) d + (1 + 3k*Z_m) d^2 + k*d^3 + dc
// Rebasing is standard (first-order): g(0) = 0, so the post-rebase step (Z_0 = 0)
// degenerates to d' = d^2 + k*d^3 + dc. Degree 3 -> smooth_mu base 3. Holomorphic,
// but SA is declined on the CPU (no cubic coefficient path); DE not tracked.
fn solve_perturb_poly(dc: FEC) -> vec4<f32> {
    let max_i = u32(u.max_iter);
    let ref_len = u32(u.ref_len);
    let bail = fe_from_f32(u.bailout2);
    let no_rebase = (u.sa_exp1.w & 1) != 0;
    let glitch_report = (u.sa_exp1.w & 2) != 0;
    let k3 = fe_from_f32(3.0 * POLY_K);
    let kk = fe_from_f32(POLY_K);
    var glitched = false;
    var d = fec_zero();
    var m: u32 = 0u;
    var n: u32 = 0u;
    var abs2_z = fe_zero();
    var m2: f32 = 0.0;
    loop {
        if (n >= max_i) { break; }
        let zm = ref_fec(m);
        let zm2 = fec_mul(zm, zm);
        let d2 = fec_mul(d, d);
        let d3 = fec_mul(d2, d);
        // c1 = 2*Z + 3k*Z^2 ; c2 = 1 + 3k*Z.
        let c1 = fec_add(fec_scale(fe_from_f32(2.0), zm), fec_scale(k3, zm2));
        let c2 = fec_add(fec_one(), fec_scale(k3, zm));
        let dnew = fec_add(
            fec_add(fec_add(dc, fec_mul(c1, d)), fec_mul(c2, d2)),
            fec_scale(kk, d3));
        d = dnew;
        m = m + 1u;
        n = n + 1u;

        if (m >= ref_len) {
            m = 0u;
            abs2_z = fec_abs2(d);
        } else {
            let z = fec_add(ref_fec(m), d);
            abs2_z = fec_abs2(z);
            if (!no_rebase && fe_lt_abs(abs2_z, fec_abs2(d))) {
                d = z;
                m = 0u;
            }
        }

        let zref2 = fec_abs2(ref_fec(m));
        if (fe_lt_abs(abs2_z, fe_mul(fe_from_f32(GLITCH_TOL2), zref2))) {
            glitched = true;
        }
        if (fe_lt_abs(bail, abs2_z)) {
            m2 = fe_to_f32(abs2_z);
            break;
        }
    }
    let gflag = select(0.0, 1.0, glitched && glitch_report);
    if (n >= max_i) {
        return vec4<f32>(MU_INTERIOR, 0.0, gflag, 0.0);
    }
    return vec4<f32>(smooth_mu(n - 1u, m2, 3.0), 0.0, gflag, 0.0);
}

// Tier B: Nova / relaxed Newton z -> z - (z^3-1)/(3 z^2) + c (FORMULAS.md Tier 3),
// z_0 = 1, in floatexp perturbation. z = Z_m + d; the correction telescopes
// ((z^3-1)/z^2 = z - 1/z^2, 1/Z^2 - 1/z^2 = d(2Z+d)/(Z^2 z^2)) to
//   d' = (2/3) d + dc - (1/3) d (2Z + d) / (Z^2 z^2).
// This form has a SPURIOUS pole at the reference Z_m = 0 (not a true pole): when
// the shared reference orbit grazes near its Z=0 pole, Z_{m+1} = (2/3)Z+1/(3Z^2)+C
// spikes huge, so the delta spikes and the next z = Z_m + d loses all bits to
// cancellation -- poisoning every pixel at that centre. The cure is Zhuoran
// rebasing (as in the power/abs kernels): when the reference is a poor local guide
// (|z| < |d|) re-anchor the delta to Z_0 (= 1 for Nova, so d := z - Z_0) and reset
// the reference index m to 0, keeping |d| ~ O(1). `m` (reference index) is thus
// decoupled from `n` (iteration count). Pole guard on the TRUE denominator 3 z^2.
// The convergence step z_{n+1}-z_n is the full-value difference: both are O(1) near
// the fixed point, so the double-float subtraction floors at ~1e-14, far below the
// 1e-5 convergence threshold (eps2 = 1e-10). mu / root / sub-count encoding mirror
// solve_direct_nova.
fn solve_perturb_nova(dc: FEC) -> vec4<f32> {
    let max_i = u32(u.max_iter);
    let ref_len = u32(u.ref_len);
    let no_rebase = (u.sa_exp1.w & 1) != 0;
    let glitch_report = (u.sa_exp1.w & 2) != 0;
    let z0 = ref_fec(0u);                            // Z_0 = 1
    let c23 = fe_from_f32(2.0 / 3.0);
    let c13 = fe_from_f32(1.0 / 3.0);
    let f2 = fe_from_f32(2.0);
    let f3 = fe_from_f32(3.0);
    var d = fec_zero();
    var m: u32 = 0u;                                 // reference index
    var n: u32 = 0u;                                 // iteration count
    var z = z0;                                      // full value z_n = Z_m + d
    var z_prev = z;
    var d2_prev: f32 = 1.0e30;
    var d2: f32 = 0.0;
    var converged = false;
    var glitched = false;
    loop {
        if (n >= max_i) { break; }
        let zref = ref_fec(m);                       // Z_m
        let z2 = fec_mul(z, z);                       // z is the current full value
        let den = fec_scale(f3, z2);                  // true denominator 3 z^2
        if (fe_to_f32(fec_abs2(den)) < RAT_POLE_EPS2) { glitched = true; break; }
        // d' = (2/3) d + dc - (1/3) d (2 Z_m + d) / (Z_m^2 z^2).
        let zref2 = fec_mul(zref, zref);
        let two_z_d = fec_add(fec_scale(f2, zref), d);
        let ratio = fec_div(fec_mul(d, two_z_d), fec_mul(zref2, z2));
        d = fec_sub(fec_add(fec_scale(c23, d), dc), fec_scale(c13, ratio));
        m = m + 1u;
        // Advance the full value; rebase to Z_0 when the reference is a poor local
        // guide (|z| < |d|, e.g. after the shared orbit grazes its Z=0 pole) or when
        // it runs past the stored tail (which for a convergence orbit is constant).
        if (m >= ref_len) {
            z = fec_add(ref_fec(ref_len - 1u), d);
            d = fec_sub(z, z0);
            m = 0u;
        } else {
            z = fec_add(ref_fec(m), d);
            if (!no_rebase && fe_lt_abs(fec_abs2(z), fec_abs2(d))) {
                d = fec_sub(z, z0);
                m = 0u;
            }
        }
        // Convergence step from full values (safe: see header).
        let step = fec_sub(z, z_prev);
        d2 = fe_to_f32(fec_abs2(step));
        z_prev = z;
        if (d2 < RAT_CONV_EPS2) { converged = true; break; }
        if (fe_to_f32(fec_abs2(z)) > u.bailout2) { break; } // divergence -> black
        d2_prev = d2;
        n = n + 1u;
    }
    let gflag = select(0.0, 1.0, glitched && glitch_report);
    if (!converged) {
        return vec4<f32>(MU_INTERIOR, 0.0, gflag, 0.0);
    }
    let frac = conv_frac(d2_prev, d2, RAT_CONV_EPS2);
    let smooth_n = max(0.0, f32(n) - 1.0 + frac);
    let sub = smooth_n / (smooth_n + NOVA_SQUASH_K);
    // Nearest cube root of unity by angle: roots at 0, +-2pi/3 -> {0, 1, 2}.
    let kf = round(fec_arg(z) / (6.283185307179586 / 3.0));
    let k = kf - floor(kf / 3.0) * 3.0;
    return vec4<f32>(k + sub, 0.0, gflag, 0.0);
}

// Tier B: Magnet I z -> ((z^2 + c - 1)/(2 z + c - 2))^2 (FORMULAS.md Tier 3),
// z_0 = 0, in floatexp perturbation. c sits nonlinearly inside the map, so the
// view centre C rides in as a double-float uniform (u.center_df). With the O(1)
// reference quantities N_Z = Z^2+C-1, D_Z = 2Z+C-2, R_Z = N_Z/D_Z (all well
// conditioned -- the reference orbit truncates before any centre pole):
//   dN = 2 Z d + d^2 + dc ,  dD = 2 d + dc
//   dR = (dN - R_Z dD) / (D_Z + dD) ,  d' = dR (2 R_Z + dR)
// Pole guard on the TRUE denominator D_Z + dD = 2 z + c - 2. R_Z = N_Z/D_Z has a
// SPURIOUS pole at the reference D_Z = 2Z+C-2 = 0 (not a true pole): a reference
// grazing there makes R_Z and the delta spike, so -- exactly as for Nova -- the
// kernel rebases to Z_0 (= 0 for Magnet, so d := z) when |z| < |d|, decoupling the
// reference index m from the iteration count n. Magnet is a convergence-or-escape
// map: converged pixels colour by smooth convergence count, escaped by
// smooth_mu(base 2). Bookkeeping mirrors solve_direct_magnet.
fn solve_perturb_magnet(dc: FEC) -> vec4<f32> {
    let max_i = u32(u.max_iter);
    let ref_len = u32(u.ref_len);
    let no_rebase = (u.sa_exp1.w & 1) != 0;
    let glitch_report = (u.sa_exp1.w & 2) != 0;
    let cc = FEC(fe_from_df(u.center_df.xy), fe_from_df(u.center_df.zw)); // C
    let z0 = ref_fec(0u);                            // Z_0 = 0
    let one = fec_one();
    let ctwo = FEC(fe_from_f32(2.0), fe_zero());
    let f2 = fe_from_f32(2.0);
    var d = fec_zero();
    var m: u32 = 0u;                                 // reference index
    var n: u32 = 0u;                                 // iteration count
    var z = z0;                                      // full value z_n = Z_m + d
    var z_prev = z;
    var d2_prev: f32 = 1.0e30;
    var d2: f32 = 0.0;
    var mag2: f32 = 0.0;
    var converged = false;
    var escaped = false;
    var glitched = false;
    loop {
        if (n >= max_i) { break; }
        let zref = ref_fec(m);                       // Z_m
        let zref2 = fec_mul(zref, zref);
        let n_z = fec_sub(fec_add(zref2, cc), one);  // N_Z = Z^2 + C - 1
        let d_z = fec_sub(fec_add(fec_scale(f2, zref), cc), ctwo); // D_Z = 2Z + C - 2
        let dn = fec_add(fec_add(fec_mul(fec_scale(f2, zref), d), fec_mul(d, d)), dc);
        let dd = fec_add(fec_scale(f2, d), dc);
        let true_den = fec_add(d_z, dd);             // 2 z + c - 2
        if (fe_to_f32(fec_abs2(true_den)) < RAT_POLE_EPS2) { glitched = true; break; }
        let r_z = fec_div(n_z, d_z);                 // may spike at the spurious pole
        let dr = fec_div(fec_sub(dn, fec_mul(r_z, dd)), true_den);
        d = fec_mul(dr, fec_add(fec_scale(f2, r_z), dr)); // d' = dR (2 R_Z + dR)
        m = m + 1u;
        if (m >= ref_len) {
            z = fec_add(ref_fec(ref_len - 1u), d);
            d = fec_sub(z, z0);
            m = 0u;
        } else {
            z = fec_add(ref_fec(m), d);
            if (!no_rebase && fe_lt_abs(fec_abs2(z), fec_abs2(d))) {
                d = fec_sub(z, z0);
                m = 0u;
            }
        }
        let step = fec_sub(z, z_prev);
        d2 = fe_to_f32(fec_abs2(step));
        z_prev = z;
        mag2 = fe_to_f32(fec_abs2(z));
        if (d2 < RAT_CONV_EPS2) { converged = true; break; }
        if (mag2 > u.bailout2) { escaped = true; break; }
        d2_prev = d2;
        n = n + 1u;
    }
    let gflag = select(0.0, 1.0, glitched && glitch_report);
    if (converged) {
        let frac = conv_frac(d2_prev, d2, RAT_CONV_EPS2);
        return vec4<f32>(max(0.0, f32(n) - 1.0 + frac), 0.0, gflag, 0.0);
    }
    if (escaped) {
        return vec4<f32>(smooth_mu(n, mag2, 2.0), 0.0, gflag, 0.0);
    }
    return vec4<f32>(MU_INTERIOR, 0.0, gflag, 0.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Pixel -> offset from viewport centre. frag pos origin is top-left; flip y
    // for the imaginary axis. Output: (mu, de_px, glitch, 0).
    let off = in.pos.xy - 0.5 * u.resolution;
    if (u.tier < 0.5) {
        // Tier A is shallow: reconstruct plain scale from floatexp (exact here).
        let s = ldexp(u.scale_m.x + u.scale_m.y, u.scale_exp);
        let c = vec2<f32>(u.center.x + off.x * s, u.center.y - off.y * s);
        // Tier 2 maps (FORMULAS.md) take dedicated direct kernels.
        if (u.formula == 7u) { return solve_direct_phoenix(c); }
        if (u.formula == 8u) { return solve_direct_poly(c); }
        // Tier 3 rational maps (FORMULAS.md): direct-tier-only root-convergence.
        if (u.formula == 9u) { return solve_direct_nova(c); }
        if (u.formula == 10u) { return solve_direct_magnet(c); }
        // Tier 4 transcendental maps (FORMULAS.md): direct-tier-only gallery mode.
        if (u.formula == 11u) { return solve_direct_sinz(c); }
        if (u.formula == 12u) { return solve_direct_expz(c); }
        return solve_direct(c, s);
    }
    // Tier B: dc is the pixel offset from the reference point (plane units),
    // built in floatexp so deep-zoom pixel steps neither underflow nor lose bits.
    // The reference may sit off the view centre (reference-point selection), so
    // add the centre->reference offset: dc = pixel_off*scale + (centre - ref).
    let scale_fe = FE(u.scale_m, u.scale_exp);
    let dc_re = fe_add(fe_mul(fe_from_f32(off.x), scale_fe), fe_from_df(u.ref_off_df.xy));
    let dc_im = fe_add(fe_mul(fe_from_f32(-off.y), scale_fe), fe_from_df(u.ref_off_df.zw));
    // Tier 2 maps (FORMULAS.md) take their dedicated deep-zoom kernels.
    if (u.formula == 7u) { return solve_perturb_phoenix(FEC(dc_re, dc_im)); }
    if (u.formula == 8u) { return solve_perturb_poly(FEC(dc_re, dc_im)); }
    // Tier 3 rational maps (FORMULAS.md): deep-zoom root-convergence perturbation.
    if (u.formula == 9u) { return solve_perturb_nova(FEC(dc_re, dc_im)); }
    if (u.formula == 10u) { return solve_perturb_magnet(FEC(dc_re, dc_im)); }
    // Abs-fold formulas (FORMULAS.md Tier 1) take the dedicated folded kernel.
    if (u.formula != 0u) {
        return solve_perturb_absquad(FEC(dc_re, dc_im), scale_fe);
    }
    if (power_is_integer()) {
        return solve_perturb(FEC(dc_re, dc_im), scale_fe);
    }
    return solve_perturb_complex(FEC(dc_re, dc_im));
}
