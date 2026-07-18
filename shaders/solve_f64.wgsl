// UNVERIFIED f64 solve variant (SPEC 7.4, RenderProfile::F64).
//
// This is the native-f64 counterpart to solve.wgsl's emulated double-float path,
// intended for discrete GPUs that both advertise SHADER_F64 *and* win the startup
// micro-benchmark against double-float (rare on consumer parts, which throttle
// f64 ~1/16-1/32; SPEC 15). It is NEVER built on adapters without SHADER_F64, so
// on this project's dev box (Intel Arc iGPU, SHADER_F64=false) it is compiled
// into the binary as text (include_str!) but never handed to the GPU.
//
// *** UNVERIFIED ***: there is no f64-capable GPU in this environment, so this
// kernel has not been executed or validated. It is committed as the buildable
// design artifact the benchmark/profile gate would select on an f64 adapter.
// Plain f64 (~15-16 digits, exponent to ~1e308) reaches ~1e300 zoom on tier B
// without the floatexp mantissa the f32 path needs; floatexp(f64) for beyond
// ~1e300 is future work (SPEC 3.6). Scope of this scaffold: tier A (all p) and
// tier B integer-p perturbation with rebasing. Complex/fractional tier B falls
// back to direct f64 iteration (moderate depth) -- a full f64 transcendental
// delta mirrors solve.wgsl's fe_* suite and is deferred until an f64 GPU exists.

// Uniform layout is byte-identical to solve.wgsl so the same bind group layout,
// buffers, and Uniforms::build feed both kernels unchanged.
struct Uniforms {
    center: vec2<f32>,
    resolution: vec2<f32>,
    scale_m: vec2<f32>,
    max_iter: f32,
    bailout2: f32,
    color_offset: f32,
    color_density: f32,
    tier: f32,
    ref_len: f32,
    scale_exp: i32,
    p_re: f32,
    p_im: f32,
    de_shading: f32,
    sa_a_m: vec4<f32>,
    sa_b_m: vec4<f32>,
    sa_c_m: vec4<f32>,
    sa_exp0: vec4<i32>,
    sa_exp1: vec4<i32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> reference: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> reference_p: array<vec4<f32>>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    out.pos = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

const MU_INTERIOR: f32 = 1.0e30;
const GLITCH_TOL2: f64 = 1.0e-6;

// f64 complex helpers.
fn cmul64(a: vec2<f64>, b: vec2<f64>) -> vec2<f64> {
    return vec2<f64>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
fn cpow_int64(z: vec2<f64>, k: i32) -> vec2<f64> {
    var acc = z;
    var j: i32 = 1;
    loop {
        if (j >= k) { break; }
        acc = cmul64(acc, z);
        j = j + 1;
    }
    return acc;
}
fn abs2_64(z: vec2<f64>) -> f64 {
    return z.x * z.x + z.y * z.y;
}
fn binom64(n: i32, k: i32) -> f64 {
    var num: f64 = 1.0;
    var den: f64 = 1.0;
    for (var i: i32 = 1; i <= k; i = i + 1) {
        num = num * f64(n - k + i);
        den = den * f64(i);
    }
    return num / den;
}
fn power_is_integer() -> bool {
    return u.p_im == 0.0 && u.p_re >= 2.0 && round(u.p_re) == u.p_re;
}
fn smooth_mu64(n: u32, m2: f64, base: f64) -> f32 {
    let log_zn = 0.5 * log(m2);
    let nu = log(log_zn / log(f64(2.0))) / log(base);
    return f32(f64(n) + 1.0 - nu);
}
// Reference Z_m (double-float f32 quads) promoted to f64.
fn ref64(m: u32) -> vec2<f64> {
    let r = reference[m];
    return vec2<f64>(f64(r.x) + f64(r.y), f64(r.z) + f64(r.w));
}

// Tier A: direct iteration z -> z^p + c in f64 (integer p only in this scaffold;
// complex p uses the same integer path is not valid, so route complex to a
// float exp/log form). Returns (mu, 0, 0, 0).
fn solve_direct64(c: vec2<f64>) -> vec4<f32> {
    let P = i32(round(u.p_re));
    let is_int = power_is_integer();
    let max_i = u32(u.max_iter);
    let bail = f64(u.bailout2);
    var z = vec2<f64>(0.0, 0.0);
    var i: u32 = 0u;
    var m2: f64 = 0.0;
    loop {
        if (i >= max_i) { break; }
        if (is_int) {
            z = cpow_int64(z, P) + c;
        } else {
            // Complex/fractional p: principal power exp(p*log z) in f64.
            let r2 = abs2_64(z);
            if (r2 == 0.0) {
                z = c;
            } else {
                let ln_r = 0.5 * log(r2);
                let th = atan2(z.y, z.x);
                let a = f64(u.p_re) * ln_r - f64(u.p_im) * th;
                let b = f64(u.p_re) * th + f64(u.p_im) * ln_r;
                let mag = exp(a);
                z = vec2<f64>(mag * cos(b), mag * sin(b)) + c;
            }
        }
        m2 = abs2_64(z);
        if (m2 > bail) { break; }
        i = i + 1u;
    }
    if (i >= max_i) {
        return vec4<f32>(MU_INTERIOR, 0.0, 0.0, 0.0);
    }
    return vec4<f32>(smooth_mu64(i, m2, f64(u.p_re)), 0.0, 0.0, 0.0);
}

// Tier B: integer-p perturbation in f64 with Zhuoran rebasing (SPEC 3.3-3.4).
// The finite binomial delta d' = dc + sum_{j=1..P} C(P,j) Z_m^{P-j} d^j; rebase
// when |Z_m + d| < |d|. Plain f64 reaches ~1e300 without a floatexp mantissa.
fn solve_perturb64(dc: vec2<f64>) -> vec4<f32> {
    let max_i = u32(u.max_iter);
    let ref_len = u32(u.ref_len);
    let bail = f64(u.bailout2);
    let P = i32(round(u.p_re));
    let no_rebase = (u.sa_exp1.w & 1) != 0;
    let glitch_report = (u.sa_exp1.w & 2) != 0;
    var glitched = false;
    var d = vec2<f64>(0.0, 0.0);
    var m: u32 = 0u;
    var n: u32 = 0u;
    var z = vec2<f64>(0.0, 0.0);
    var m2: f64 = 0.0;
    loop {
        if (n >= max_i) { break; }
        let zm = ref64(m);
        // zpow[i] = Z_m^i.
        var zpow: array<vec2<f64>, 8>;
        zpow[0] = vec2<f64>(1.0, 0.0);
        for (var i: i32 = 1; i < P; i = i + 1) {
            zpow[i] = cmul64(zpow[i - 1], zm);
        }
        var acc = dc;
        var dj = vec2<f64>(1.0, 0.0);
        for (var j: i32 = 1; j <= P; j = j + 1) {
            dj = cmul64(dj, d);
            acc = acc + binom64(P, j) * cmul64(zpow[P - j], dj);
        }
        d = acc;
        m = m + 1u;
        n = n + 1u;

        var abs2_z: f64;
        if (m >= ref_len) {
            z = d;
            m = 0u;
            abs2_z = abs2_64(z);
        } else {
            z = ref64(m) + d;
            abs2_z = abs2_64(z);
            if (!no_rebase && abs2_z < abs2_64(d)) {
                d = z;
                m = 0u;
            }
        }
        let zref2 = abs2_64(ref64(m));
        if (abs2_z < GLITCH_TOL2 * zref2) { glitched = true; }
        if (abs2_z > bail) {
            m2 = abs2_z;
            break;
        }
    }
    let gflag = select(0.0, 1.0, glitched && glitch_report);
    if (n >= max_i) {
        return vec4<f32>(MU_INTERIOR, 0.0, gflag, 0.0);
    }
    return vec4<f32>(smooth_mu64(n - 1u, m2, f64(u.p_re)), 0.0, gflag, 0.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let off = in.pos.xy - 0.5 * u.resolution;
    // Reconstruct scale in f64 (floatexp mantissa * 2^exp). f64 range covers the
    // tier-A / moderate tier-B depths this scaffold targets.
    let scale = ldexp(f64(u.scale_m.x) + f64(u.scale_m.y), u.scale_exp);
    if (u.tier < 0.5) {
        let c = vec2<f64>(f64(u.center.x) + f64(off.x) * scale,
                          f64(u.center.y) - f64(off.y) * scale);
        return solve_direct64(c);
    }
    let dc = vec2<f64>(f64(off.x) * scale, f64(-off.y) * scale);
    if (power_is_integer()) {
        return solve_perturb64(dc);
    }
    // Complex/fractional tier B in f64 is deferred; fall back to direct so a view
    // still renders (moderate depth). A full f64 transcendental delta is future.
    let c = vec2<f64>(f64(u.center.x) + dc.x, f64(u.center.y) + dc.y);
    return solve_direct64(c);
}
