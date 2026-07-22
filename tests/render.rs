//! End-to-end GPU tests: render the fractal offscreen and inspect pixels.
//! Requires a working GPU adapter (present on the dev machine).

use fractal_gen::caps::probe_default_adapter;
use fractal_gen::color::Palette;
use fractal_gen::formula::Formula;
use fractal_gen::headless::{
    render_glitch_count_tier, render_mu_tier, render_mu_tier_chunked, render_mu_tier_sa,
    render_rg_tier, render_to_rgba, render_to_rgba_tier,
};
use fractal_gen::reference::{
    adaptive_max_iter, expz_mu_hp, magnet_mu_hp, nova_mu_hp, sinz_mu_hp, smooth_and_de_direct,
    smooth_mu_hp, ReferenceOrbit, Tier,
};
use fractal_gen::renderer::RenderParams;
use fractal_gen::series::SeriesApprox;
use fractal_gen::view::ViewState;

fn pixel(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * w + x) * 4) as usize;
    [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
}

#[test]
fn center_is_interior_and_corner_is_exterior() {
    let (w, h) = (128u32, 128u32);
    // Frame the whole set: 3.5 units across the width.
    let view = ViewState::at(-0.5, 0.0, 3.5 / w as f64);
    let params = RenderParams {
        max_iter: 512,
        ..Default::default()
    };
    let buf = render_to_rgba(w, h, &view, &params, &Palette::default_cyclic());
    assert_eq!(buf.len(), (w * h * 4) as usize);

    // Center sits inside the main cardioid -> interior -> black.
    let c = pixel(&buf, w, w / 2, h / 2);
    assert!(
        c[0] < 12 && c[1] < 12 && c[2] < 12,
        "center should be interior/black, got {c:?}"
    );

    // Corner is far outside the set -> escapes immediately -> coloured.
    let corner = pixel(&buf, w, 1, 1);
    let maxc = corner[0].max(corner[1]).max(corner[2]);
    assert!(
        maxc > 10,
        "corner should be exterior/coloured, got {corner:?}"
    );
}

#[test]
fn probe_reports_sane_capabilities() {
    let caps = probe_default_adapter().expect("a GPU adapter (present on the dev machine)");
    assert!(!caps.adapter_name.is_empty(), "adapter name should be set");
    assert!(
        caps.max_texture_dim > 0,
        "max texture dim should be positive"
    );
    // The struct field must reflect the adapter's advertised feature, not a
    // hard-coded value; re-probing the same adapter is deterministic here.
    let again = probe_default_adapter().expect("adapter");
    assert_eq!(
        caps.shader_f64, again.shader_f64,
        "capability probe should be stable"
    );
}

#[test]
fn color_offset_changes_output() {
    let (w, h) = (96u32, 96u32);
    let view = ViewState::at(-0.745, 0.115, 0.02 / w as f64);
    let base = RenderParams {
        color_offset: 0.0,
        ..Default::default()
    };
    let shifted = RenderParams {
        color_offset: 0.5,
        ..Default::default()
    };
    let a = render_to_rgba(w, h, &view, &base, &Palette::default_cyclic());
    let b = render_to_rgba(w, h, &view, &shifted, &Palette::default_cyclic());
    assert!(
        a != b,
        "changing color_offset should change the coloured image"
    );
}

#[test]
fn perturbation_matches_direct_at_moderate_zoom() {
    // At moderate zoom the direct f32 solver (tier A) is still an accurate
    // ground truth, so the perturbation solver (tier B) must reproduce it. Any
    // disagreement is confined to a thin boundary band where two f32 methods
    // legitimately round the chaotic escape count differently.
    let (w, h) = (96u32, 96u32);
    let scale = (3.5 / 1280.0) / 30.0; // ~30x zoom onto an upper-antenna minibrot
    let view = ViewState::at(-0.16, 1.035, scale);
    let params = RenderParams {
        max_iter: 1500,
        ..Default::default()
    };
    let pal = Palette::default_cyclic();
    let a = render_to_rgba_tier(w, h, &view, &params, &pal, Tier::Direct);
    let b = render_to_rgba_tier(w, h, &view, &params, &pal, Tier::Perturb);

    // The reference image must have structure or the comparison is vacuous.
    let is_black = |p: [u8; 4]| p[0] < 8 && p[1] < 8 && p[2] < 8;
    let (mut black, mut coloured) = (0usize, 0usize);
    for x in 0..w {
        for y in 0..h {
            if is_black(pixel(&a, w, x, y)) {
                black += 1;
            } else {
                coloured += 1;
            }
        }
    }
    assert!(
        black > 100 && coloured > 100,
        "direct image lacks structure: black={black} coloured={coloured}"
    );

    // The correctness signal is that the two solvers make the same escape /
    // interior decision almost everywhere -- a thin boundary band aside, where
    // two independent f32 orbits legitimately round the escape count apart.
    // (f32-reference noise there is exactly what M3.4's double-float tightens.)
    // Overall colour similarity is checked with a mean difference, which a thin
    // noisy band cannot dominate.
    let total = (w * h) as usize;
    let mut class_mismatch = 0usize;
    let mut sum_diff = 0u64;
    for i in 0..total {
        let pa = [a[i * 4], a[i * 4 + 1], a[i * 4 + 2], 255];
        let pb = [b[i * 4], b[i * 4 + 1], b[i * 4 + 2], 255];
        if is_black(pa) != is_black(pb) {
            class_mismatch += 1;
        }
        for k in 0..3 {
            sum_diff += (pa[k] as i32 - pb[k] as i32).unsigned_abs() as u64;
        }
    }
    let class_frac = class_mismatch as f64 / total as f64;
    let mean_diff = sum_diff as f64 / (total * 3) as f64;
    eprintln!(
        "black={black} coloured={coloured} class_frac={class_frac:.4} mean_diff={mean_diff:.2}"
    );
    assert!(
        class_frac < 0.02,
        "interior/exterior disagrees on {:.1}% of pixels",
        class_frac * 100.0
    );
    assert!(
        mean_diff < 12.0,
        "mean colour difference too large: {mean_diff:.2}"
    );
}

#[test]
fn perturbation_mu_matches_hp_oracle_at_deep_zoom() {
    // At ~1e8 zoom the direct f32 solver has collapsed, so tier B's double-float
    // delta is the only thing holding structure. Validate it numerically against
    // a full high-precision CPU orbit (the oracle): for the same pixel coordinate
    // the GPU smooth-iteration count must match the BigFloat count.
    let (w, h) = (64u32, 64u32);
    let scale = (3.5 / 1280.0) / 1.0e8; // ~1e8 zoom into the seahorse valley
    let view = ViewState::at(-0.743_643_887_037_151, 0.131_825_904_205_33, scale);
    let params = RenderParams {
        max_iter: 4000,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;

    let gpu = render_mu_tier(w, h, &view, &params, Tier::Perturb);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    // Sample a coarse grid (the oracle is expensive) and compare where both the
    // GPU and the oracle agree the pixel escapes.
    let stride = 8u32;
    let (mut escaped, mut close, mut class_ok, mut class_total) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            // Match the shader's pixel->dc mapping (frag centre = pixel + 0.5).
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = smooth_mu_hp(
                &c,
                params.max_iter as usize,
                bailout2,
                2.0,
                0.0,
                Formula::PowerMandelbrot,
            );

            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;

            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                escaped += 1;
                let diff = (mu as f64 - o).abs();
                worst = worst.max(diff);
                if diff < 1.0 {
                    close += 1;
                }
            }
        }
    }

    eprintln!(
        "deep oracle: class_ok={class_ok}/{class_total} escaped={escaped} close={close} worst={worst:.3}"
    );
    // The comparison must not be vacuous: a real chunk of the grid escapes.
    assert!(
        escaped > 10,
        "too few escaping pixels to validate: {escaped}"
    );
    // Interior/exterior classification must agree almost everywhere.
    assert!(
        class_ok * 10 >= class_total * 9,
        "classification agrees on only {class_ok}/{class_total}"
    );
    // Where both escape, the smooth counts must match to well under one
    // iteration for the overwhelming majority (a rare boundary pixel may flip).
    assert!(
        close * 10 >= escaped * 9,
        "only {close}/{escaped} escaping pixels matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn perturbation_mu_matches_hp_oracle_beyond_double_float() {
    // At 1e50 the raw double-float `scale` (~2.7e-53) underflows f32 to zero, so
    // the pre-floatexp path is provably dead (dc = 0 everywhere, no structure);
    // the floatexp exponent (M4, SPEC 3.6) is the only thing keeping tier B alive.
    // Same seahorse-valley centre as the 1e8 oracle test, 42 orders deeper: every
    // sampled pixel escapes only after thousands of iterations, so the mu match
    // exercises the floatexp delta recurrence + rebasing hard. Validate the GPU
    // mu against the BigFloat oracle (exact at any depth once centre prec tracks
    // zoom).
    let (w, h) = (64u32, 64u32);
    let scale = (3.5 / 1280.0) / 1.0e50; // ~1e50 zoom, far past the f32 underflow
    let view = ViewState::at(-0.743_643_887_037_151, 0.131_825_904_205_33, scale);
    let params = RenderParams {
        max_iter: 4000,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;

    let gpu = render_mu_tier(w, h, &view, &params, Tier::Perturb);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 8u32;
    let (mut escaped, mut close, mut class_ok, mut class_total) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = smooth_mu_hp(
                &c,
                params.max_iter as usize,
                bailout2,
                2.0,
                0.0,
                Formula::PowerMandelbrot,
            );

            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;

            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                escaped += 1;
                let diff = (mu as f64 - o).abs();
                worst = worst.max(diff);
                if diff < 1.0 {
                    close += 1;
                }
            }
        }
    }

    eprintln!(
        "1e50 oracle: class_ok={class_ok}/{class_total} escaped={escaped} close={close} worst={worst:.3}"
    );
    assert!(
        escaped > 10,
        "too few escaping pixels to validate (floatexp likely dead): {escaped}"
    );
    assert!(
        class_ok * 10 >= class_total * 9,
        "classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= escaped * 9,
        "only {close}/{escaped} escaping pixels matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn floatexp_scale_keeps_tier_b_alive_past_f64_underflow() {
    // Item 1 (CPU floatexp scale). At ~1e350 zoom the equivalent f64 `scale`
    // (DEFAULT/1e350 ~ 3e-353) is *exactly zero* -- an f64 scale would make every
    // pixel's dc = 0, killing the reference-relative delta and all structure. The
    // floatexp CPU scale (SPEC 3.6) keeps the scale representable, so the GPU
    // tier-B mu still matches the BigFloat oracle at the identical pixel
    // coordinates (formed via HpComplex::add_scaled, which f64 add could not
    // express either). c = 0.28 (just past the real-axis cusp) escapes slowly, so
    // every sampled pixel escapes at a well-defined count.
    let (w, h) = (32u32, 32u32);
    let zoom = 350.0;
    let view = ViewState::at_zoom(0.28, 0.0, zoom);
    // Precondition: an f64 scale is dead here; only floatexp survives.
    assert_eq!(
        view.scale.to_f64(),
        0.0,
        "precondition: f64 scale must underflow to 0 at 1e{zoom} zoom"
    );
    let params = RenderParams {
        max_iter: 4000,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;

    let gpu = render_mu_tier(w, h, &view, &params, Tier::Perturb);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 8u32;
    let (mut escaped, mut close, mut class_ok, mut class_total) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            // Sub-f64 pixel offset: only add_scaled can express it (SPEC 3.6).
            c.add_scaled(offx, -offy, &view.scale);
            let oracle = smooth_mu_hp(
                &c,
                params.max_iter as usize,
                bailout2,
                2.0,
                0.0,
                Formula::PowerMandelbrot,
            );

            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;

            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                escaped += 1;
                let diff = (mu as f64 - o).abs();
                worst = worst.max(diff);
                if diff < 1.0 {
                    close += 1;
                }
            }
        }
    }

    eprintln!(
        "1e350 floatexp-scale oracle: class_ok={class_ok}/{class_total} escaped={escaped} close={close} worst={worst:.3}"
    );
    // Non-vacuous: pixels actually escape (the delta is alive, not dc=0).
    assert!(
        escaped > 10,
        "too few escaping pixels -- floatexp scale likely dead: {escaped}"
    );
    assert!(
        class_ok * 10 >= class_total * 9,
        "classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= escaped * 9,
        "only {close}/{escaped} escaping pixels matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn multibrot_p3_perturbation_matches_direct_at_moderate_zoom() {
    // p = 3 multibrot. At moderate zoom the direct f32 solver (tier A) is an
    // accurate ground truth, so the perturbation solver (tier B) with the finite
    // binomial delta must reproduce it. This window sits on the upper boundary of
    // the order-3 body (non-trivial reference orbit) and straddles it, so the
    // image is a rich mix of interior and exterior (~55/45).
    let (w, h) = (96u32, 96u32);
    let scale = 0.30 / w as f64; // ~0.3 units across, on the p=3 boundary
    let view = ViewState::at(0.25, 0.72, scale);
    let params = RenderParams {
        max_iter: 1500,
        p_re: 3.0,
        p_im: 0.0,
        ..Default::default()
    };
    let pal = Palette::default_cyclic();
    let a = render_to_rgba_tier(w, h, &view, &params, &pal, Tier::Direct);
    let b = render_to_rgba_tier(w, h, &view, &params, &pal, Tier::Perturb);

    let is_black = |p: [u8; 4]| p[0] < 8 && p[1] < 8 && p[2] < 8;
    let (mut black, mut coloured) = (0usize, 0usize);
    for x in 0..w {
        for y in 0..h {
            if is_black(pixel(&a, w, x, y)) {
                black += 1;
            } else {
                coloured += 1;
            }
        }
    }
    assert!(
        black > 100 && coloured > 100,
        "p3 direct image lacks structure: black={black} coloured={coloured}"
    );

    let total = (w * h) as usize;
    let mut class_mismatch = 0usize;
    let mut sum_diff = 0u64;
    for i in 0..total {
        let pa = [a[i * 4], a[i * 4 + 1], a[i * 4 + 2], 255];
        let pb = [b[i * 4], b[i * 4 + 1], b[i * 4 + 2], 255];
        if is_black(pa) != is_black(pb) {
            class_mismatch += 1;
        }
        for k in 0..3 {
            sum_diff += (pa[k] as i32 - pb[k] as i32).unsigned_abs() as u64;
        }
    }
    let class_frac = class_mismatch as f64 / total as f64;
    let mean_diff = sum_diff as f64 / (total * 3) as f64;
    eprintln!("p3 moderate: black={black} coloured={coloured} class_frac={class_frac:.4} mean_diff={mean_diff:.2}");
    assert!(
        class_frac < 0.02,
        "p3 interior/exterior disagrees on {:.1}% of pixels",
        class_frac * 100.0
    );
    assert!(
        mean_diff < 12.0,
        "p3 mean colour difference too large: {mean_diff:.2}"
    );
}

#[test]
fn multibrot_p3_mu_matches_hp_oracle_at_deep_zoom() {
    // p = 3 at ~1e8 zoom, just outside the positive-real-axis cusp so pixels
    // escape slowly (hundreds of iterations) -- a hard test of the finite
    // binomial delta + rebasing. The GPU tier-B smooth count must match the
    // BigFloat p=3 oracle for the same pixel coordinate.
    let (w, h) = (64u32, 64u32);
    let scale = (3.5 / 1280.0) / 1.0e8;
    let view = ViewState::at(0.385, 0.0, scale);
    let params = RenderParams {
        max_iter: 4000,
        p_re: 3.0,
        p_im: 0.0,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;

    let gpu = render_mu_tier(w, h, &view, &params, Tier::Perturb);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 8u32;
    let (mut escaped, mut close, mut class_ok, mut class_total) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = smooth_mu_hp(
                &c,
                params.max_iter as usize,
                bailout2,
                3.0,
                0.0,
                Formula::PowerMandelbrot,
            );

            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;

            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                escaped += 1;
                let diff = (mu as f64 - o).abs();
                worst = worst.max(diff);
                if diff < 1.0 {
                    close += 1;
                }
            }
        }
    }

    eprintln!(
        "p3 deep oracle: class_ok={class_ok}/{class_total} escaped={escaped} close={close} worst={worst:.3}"
    );
    assert!(
        escaped > 10,
        "too few escaping pixels to validate: {escaped}"
    );
    assert!(
        class_ok * 10 >= class_total * 9,
        "p3 classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= escaped * 9,
        "only {close}/{escaped} p3 escaping pixels matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn complex_p_direct_matches_hp_oracle_at_moderate_zoom() {
    // Arbitrary complex power p = 2 + 0.15i. The direct tier iterates z^p+c via
    // the f32 exp(p*log z) form; it must match the high-precision powc oracle
    // (exp(p*log z) in BigFloat) where both escape. This validates the complex
    // power kernel end-to-end (arbitrary/complex p renders on the direct tier;
    // the deep perturbation tier is integer-only for now). Whole-set frame so
    // there is a rich mix of interior and escaping pixels.
    let (w, h) = (64u32, 64u32);
    let (p_re, p_im) = (2.0f64, 0.15f64);
    let scale = 2.6 / w as f64;
    let view = ViewState::at(-0.4, 0.0, scale);
    // Modest iteration cap: the HP powc oracle runs ln/exp/sin/cos per step, so
    // the sampled grid is kept small and shallow (still classifies the boundary).
    let params = RenderParams {
        max_iter: 800,
        p_re: p_re as f32,
        p_im: p_im as f32,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;

    let gpu = render_mu_tier(w, h, &view, &params, Tier::Direct);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 8u32;
    let (mut escaped, mut close, mut class_ok, mut class_total) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = smooth_mu_hp(
                &c,
                params.max_iter as usize,
                bailout2,
                p_re,
                p_im,
                Formula::PowerMandelbrot,
            );

            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;

            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                escaped += 1;
                let diff = (mu as f64 - o).abs();
                worst = worst.max(diff);
                // f32 direct vs HP: allow a slightly looser band than the
                // double-float deep tests (this is single-f32 iteration).
                if diff < 2.0 {
                    close += 1;
                }
            }
        }
    }

    eprintln!(
        "complex-p oracle: class_ok={class_ok}/{class_total} escaped={escaped} close={close} worst={worst:.3}"
    );
    assert!(
        escaped > 10,
        "too few escaping pixels to validate: {escaped}"
    );
    assert!(
        class_ok * 20 >= class_total * 19,
        "complex-p classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= escaped * 9,
        "only {close}/{escaped} complex-p escaping pixels matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn fractional_p_perturbation_matches_hp_oracle_at_deep_zoom() {
    // Fractional real power p = 2.5 at ~1e8 zoom, on the real-axis boundary tip
    // of the order-2.5 multibrot. Past the f32 tier-A limit, so tier B's complex
    // delta (Z_m^p * expm1(p*log1p(d/Z_m)) + dc, with the d^p post-rebase step)
    // is the only thing holding structure. The GPU tier-B smooth count must match
    // the BigFloat powc oracle. Guards the whole floatexp complex transcendental
    // path (fe_div/log1p/expm1) for a non-integer power.
    let (w, h) = (64u32, 64u32);
    let (p_re, p_im) = (2.5f64, 0.0f64);
    let scale = (3.5 / 1280.0) / 1.0e8;
    let view = ViewState::at(0.325_741_288_539_303_4, 0.0, scale);
    let params = RenderParams {
        max_iter: 4000,
        p_re: p_re as f32,
        p_im: p_im as f32,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;

    let gpu = render_mu_tier(w, h, &view, &params, Tier::Perturb);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 8u32;
    let (mut escaped, mut close, mut class_ok, mut class_total) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = smooth_mu_hp(
                &c,
                params.max_iter as usize,
                bailout2,
                p_re,
                p_im,
                Formula::PowerMandelbrot,
            );

            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;

            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                escaped += 1;
                let diff = (mu as f64 - o).abs();
                worst = worst.max(diff);
                if diff < 1.0 {
                    close += 1;
                }
            }
        }
    }

    eprintln!(
        "frac-p2.5 deep oracle: class_ok={class_ok}/{class_total} escaped={escaped} close={close} worst={worst:.3}"
    );
    assert!(
        escaped > 10,
        "too few escaping pixels to validate: {escaped}"
    );
    assert!(
        class_ok * 10 >= class_total * 9,
        "frac-p classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= escaped * 9,
        "only {close}/{escaped} frac-p escaping pixels matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn complex_p_perturbation_matches_hp_oracle_at_deep_zoom() {
    // Arbitrary complex power p = 2 + 0.15i at ~1e8 zoom, straddling the boundary
    // near the real axis (~50/50 interior/exterior). Past the f32 tier-A limit,
    // so tier B's complex delta is validated against the BigFloat powc oracle.
    // The non-zero p_im exercises the phase terms (p_im*ln|Z|) in log1p/expm1 and
    // the d^p post-rebase step -- the part with no integer analogue.
    let (w, h) = (64u32, 64u32);
    let (p_re, p_im) = (2.0f64, 0.15f64);
    let scale = (3.5 / 1280.0) / 1.0e6;
    // Just outside the p=2+0.15i boundary (off the real axis), found by
    // bisection. Escaping pixels leave after up to ~190 iterations of the complex
    // delta + rebasing -- a genuine deep-zoom stress of the log1p/expm1/pow_p
    // path, at counts the double-float delta resolves exactly against the oracle.
    // (A window camped on the boundary itself escapes only after thousands of
    // steps, below the ~48-bit delta's resolution, and would fail regardless of
    // kernel correctness -- a fundamental precision limit, not a bug.)
    let view = ViewState::at(-0.468_075_057, -0.345, scale);
    let params = RenderParams {
        max_iter: 1500,
        p_re: p_re as f32,
        p_im: p_im as f32,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;

    let gpu = render_mu_tier(w, h, &view, &params, Tier::Perturb);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 8u32;
    let (mut escaped, mut close, mut class_ok, mut class_total) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = smooth_mu_hp(
                &c,
                params.max_iter as usize,
                bailout2,
                p_re,
                p_im,
                Formula::PowerMandelbrot,
            );

            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;

            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                escaped += 1;
                let diff = (mu as f64 - o).abs();
                worst = worst.max(diff);
                if diff < 1.0 {
                    close += 1;
                }
            }
        }
    }

    eprintln!(
        "complex-p2+0.15i deep oracle: class_ok={class_ok}/{class_total} escaped={escaped} close={close} worst={worst:.3}"
    );
    assert!(
        escaped > 10,
        "too few escaping pixels to validate: {escaped}"
    );
    assert!(
        class_ok * 10 >= class_total * 9,
        "complex-p classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= escaped * 9,
        "only {close}/{escaped} complex-p escaping pixels matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn complex_p_auto_tier_deep_zoom_renders_structure() {
    // Full auto-tier render path (render_to_rgba -> tier_for_zoom picks tier B ->
    // solve_perturb_complex -> shade) for complex p at ~1e6 zoom. Guards the tier
    // selection (complex p now deep-zooms on tier B, not forced to direct) and
    // that the end-to-end pipeline produces a structured image (interior +
    // exterior), not a uniform field or NaN garbage.
    let (w, h) = (96u32, 96u32);
    let scale = (3.5 / 1280.0) / 1.0e6;
    let view = ViewState::at(-0.468_075_057, -0.34, scale);
    let params = RenderParams {
        max_iter: 1500,
        p_re: 2.0,
        p_im: 0.15,
        ..Default::default()
    };
    let buf = render_to_rgba(w, h, &view, &params, &Palette::default_cyclic());
    let is_black = |p: [u8; 4]| p[0] < 8 && p[1] < 8 && p[2] < 8;
    let (mut black, mut coloured) = (0usize, 0usize);
    for x in 0..w {
        for y in 0..h {
            if is_black(pixel(&buf, w, x, y)) {
                black += 1;
            } else {
                coloured += 1;
            }
        }
    }
    assert!(
        black > 100 && coloured > 100,
        "complex-p deep auto-tier image lacks structure: black={black} coloured={coloured}"
    );
}

/// Compare a tier-C (SA-seeded) mu field against the plain tier-B field and the
/// BigFloat oracle over a coarse grid. Returns (n_skip, class_ok, class_total,
/// escaped, close_oracle, worst_oracle, sa_vs_b_close, sa_vs_b_worst).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn compare_sa(
    w: u32,
    h: u32,
    view: &ViewState,
    params: &RenderParams,
    scale: f64,
    p_re: f64,
    p_im: f64,
) -> (usize, usize, usize, usize, usize, f64, usize, f64) {
    // n_skip actually chosen for this view (recompute the orbit + SA on the CPU).
    let orbit = ReferenceOrbit::compute(
        &view.center,
        params.max_iter as usize,
        p_re,
        p_im,
        Formula::PowerMandelbrot,
    );
    let n_skip =
        SeriesApprox::for_view(&orbit, p_re, p_im, scale, w, h, Formula::PowerMandelbrot, 0.0, 0.0)
            .map(|s| s.n_skip)
            .unwrap_or(0);

    let bailout2 = (params.bailout * params.bailout) as f64;
    let gpu_sa = render_mu_tier_sa(w, h, view, params, Tier::Perturb);
    let gpu_b = render_mu_tier(w, h, view, params, Tier::Perturb);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 8u32;
    let (mut escaped, mut close, mut class_ok, mut class_total) = (0usize, 0usize, 0usize, 0usize);
    let mut sab_close = 0usize;
    let (mut worst, mut sab_worst) = (0.0f64, 0.0f64);
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = smooth_mu_hp(
                &c,
                params.max_iter as usize,
                bailout2,
                p_re,
                p_im,
                Formula::PowerMandelbrot,
            );

            let idx = (py * w + px) as usize;
            let mu = gpu_sa[idx];
            let mub = gpu_b[idx];
            let sa_interior = mu >= MU_SENTINEL_MIN;
            let b_interior = mub >= MU_SENTINEL_MIN;

            class_total += 1;
            if sa_interior == oracle.is_none() {
                class_ok += 1;
            }
            // SA-seeded result must reproduce the plain tier-B result: an
            // optimization, not a new answer.
            if !sa_interior && !b_interior {
                let d = (mu as f64 - mub as f64).abs();
                sab_worst = sab_worst.max(d);
                if d < 1.0 {
                    sab_close += 1;
                }
            }
            if let (false, Some(o)) = (sa_interior, oracle) {
                escaped += 1;
                let diff = (mu as f64 - o).abs();
                worst = worst.max(diff);
                if diff < 1.0 {
                    close += 1;
                }
            }
        }
    }
    (
        n_skip,
        class_ok,
        class_total,
        escaped,
        close,
        worst,
        sab_close,
        sab_worst,
    )
}

#[test]
fn series_approx_matches_tier_b_and_oracle_p2() {
    // Tier C (SA), p = 2, ~1e8 seahorse valley -- the same deep view as the plain
    // tier-B oracle test. Series approximation must (a) skip a meaningful number
    // of early iterations, (b) reproduce the plain tier-B mu (it is an
    // optimization), and (c) match the BigFloat oracle. Guards the whole tier-C
    // seeding path (floatexp coefficient upload + in-shader series eval).
    let (w, h) = (64u32, 64u32);
    let scale = (3.5 / 1280.0) / 1.0e8;
    let view = ViewState::at(-0.743_643_887_037_151, 0.131_825_904_205_33, scale);
    let params = RenderParams {
        max_iter: 4000,
        ..Default::default()
    };
    let (n_skip, class_ok, class_total, escaped, close, worst, sab_close, sab_worst) =
        compare_sa(w, h, &view, &params, scale, 2.0, 0.0);
    eprintln!(
        "SA p2 1e8: n_skip={n_skip} class_ok={class_ok}/{class_total} escaped={escaped} \
         close={close} worst={worst:.3} sa_vs_b_close={sab_close} sa_vs_b_worst={sab_worst:.3}"
    );
    assert!(
        n_skip >= 10,
        "SA did not skip a meaningful count: n_skip={n_skip}"
    );
    assert!(
        escaped > 10,
        "too few escaping pixels to validate: {escaped}"
    );
    assert!(
        class_ok * 10 >= class_total * 9,
        "SA classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= escaped * 9,
        "only {close}/{escaped} SA pixels matched the oracle (worst {worst:.3})"
    );
    // SA vs plain tier B: essentially identical (a rare boundary pixel may flip).
    assert!(
        sab_close * 10 >= escaped * 9,
        "SA vs plain tier B agreed on only {sab_close} (worst {sab_worst:.3})"
    );
}

#[test]
fn series_approx_matches_tier_b_and_oracle_p3() {
    // Tier C (SA) for a second integer power, p = 3, at ~1e8 just outside the
    // real-axis cusp (slow escapes) -- the same deep view as the plain p3 oracle
    // test. Validates the general-p coefficient recurrence (Z^{p-2}/Z^{p-3}
    // terms) end-to-end on the GPU.
    let (w, h) = (64u32, 64u32);
    let scale = (3.5 / 1280.0) / 1.0e8;
    let view = ViewState::at(0.385, 0.0, scale);
    let params = RenderParams {
        max_iter: 4000,
        p_re: 3.0,
        p_im: 0.0,
        ..Default::default()
    };
    let (n_skip, class_ok, class_total, escaped, close, worst, sab_close, sab_worst) =
        compare_sa(w, h, &view, &params, scale, 3.0, 0.0);
    eprintln!(
        "SA p3 1e8: n_skip={n_skip} class_ok={class_ok}/{class_total} escaped={escaped} \
         close={close} worst={worst:.3} sa_vs_b_close={sab_close} sa_vs_b_worst={sab_worst:.3}"
    );
    assert!(
        n_skip >= 10,
        "SA did not skip a meaningful count: n_skip={n_skip}"
    );
    assert!(
        escaped > 10,
        "too few escaping pixels to validate: {escaped}"
    );
    assert!(
        class_ok * 10 >= class_total * 9,
        "p3 SA classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= escaped * 9,
        "only {close}/{escaped} p3 SA pixels matched the oracle (worst {worst:.3})"
    );
    assert!(
        sab_close * 10 >= escaped * 9,
        "p3 SA vs plain tier B agreed on only {sab_close} (worst {sab_worst:.3})"
    );
}

#[test]
fn series_approx_is_noop_when_too_shallow() {
    // When the zoom is too shallow for a worthwhile skip (SA declines), the
    // tier-C path must be bit-for-bit identical to plain tier B: SA is a strict
    // no-op there, never seeding garbage. ~30x is well below the skip threshold.
    let (w, h) = (96u32, 96u32);
    let scale = (3.5 / 1280.0) / 30.0;
    let view = ViewState::at(-0.16, 1.035, scale);
    let params = RenderParams {
        max_iter: 1500,
        ..Default::default()
    };
    // Confirm SA really declined at this depth (otherwise the test is vacuous).
    let orbit = ReferenceOrbit::compute(
        &view.center,
        params.max_iter as usize,
        2.0,
        0.0,
        Formula::PowerMandelbrot,
    );
    assert_eq!(
        SeriesApprox::for_view(&orbit, 2.0, 0.0, scale, w, h, Formula::PowerMandelbrot, 0.0, 0.0),
        None,
        "expected SA to decline at ~30x"
    );
    let sa = render_mu_tier_sa(w, h, &view, &params, Tier::Perturb);
    let plain = render_mu_tier(w, h, &view, &params, Tier::Perturb);
    assert_eq!(
        sa, plain,
        "SA path diverged from tier B when no skip applies"
    );
}

#[test]
fn interior_detected_and_exterior_not() {
    // M8 periodicity/interior detection. A known interior point (c = -1, the
    // period-2 centre of the leftmost bulb: orbit 0, -1, 0, -1, ...) must be
    // flagged interior (mu sentinel); a clearly exterior point must escape with a
    // finite smooth count. Guards that the cycle test flags true interior points
    // and never misclassifies exterior ones.
    const MU_SENTINEL_MIN: f32 = 0.5e30;
    let (w, h) = (32u32, 32u32);
    // Tight view on the period-2 bulb centre.
    let view = ViewState::at(-1.0, 0.0, 0.05 / w as f64);
    let params = RenderParams {
        max_iter: 5000,
        ..Default::default()
    };
    let rg = render_rg_tier(w, h, &view, &params, Tier::Perturb);
    let center = ((h / 2) * w + w / 2) as usize;
    assert!(
        rg[center][0] >= MU_SENTINEL_MIN,
        "c=-1 must be interior, got mu={}",
        rg[center][0]
    );

    // A far-exterior point escapes with a finite count.
    let ext = render_rg_tier(
        w,
        h,
        &ViewState::at(2.0, 2.0, 0.05 / w as f64),
        &params,
        Tier::Direct,
    );
    assert!(
        ext[center][0] < MU_SENTINEL_MIN && ext[center][0].is_finite(),
        "exterior point must escape, got mu={}",
        ext[center][0]
    );
}

#[test]
fn de_channel_matches_direct_oracle() {
    // M8 distance estimation, tier A. With de_shading on, the solve pass writes
    // the exterior distance estimate to the mu target's .y channel (in pixels).
    // It must match the CPU oracle de_plane/scale where both escape, and be 0 on
    // interior pixels. Guards the derivative recurrence + DE formula end-to-end.
    let (w, h) = (64u32, 64u32);
    let scale = 3.5 / w as f64; // whole set
    let (cre0, cim0) = (-0.5f64, 0.0f64);
    let view = ViewState::at(cre0, cim0, scale);
    let params = RenderParams {
        max_iter: 2000,
        de_shading: true,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;
    let rg = render_rg_tier(w, h, &view, &params, Tier::Direct);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 8u32;
    let (mut checked, mut close) = (0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let cre = cre0 + offx * scale;
            let cim = cim0 - offy * scale;
            let oracle = smooth_and_de_direct(cre, cim, params.max_iter as usize, bailout2, 2);
            let idx = (py * w + px) as usize;
            let mu = rg[idx][0];
            let de = rg[idx][1] as f64;
            if let (false, Some((_, de_plane))) = (mu >= MU_SENTINEL_MIN, oracle) {
                let expected = de_plane / scale;
                assert!(de.is_finite() && de > 0.0, "DE must be positive: {de}");
                checked += 1;
                let rel = (de - expected).abs() / expected.abs().max(1e-6);
                worst = worst.max(rel);
                if rel < 0.1 {
                    close += 1;
                }
            }
        }
    }
    eprintln!("DE tier A: checked={checked} close={close} worst_rel={worst:.4}");
    assert!(
        checked > 10,
        "too few exterior pixels to validate: {checked}"
    );
    assert!(
        close * 20 >= checked * 17,
        "only {close}/{checked} DE pixels matched the oracle (worst rel {worst:.4})"
    );
    // A deep-interior pixel carries no DE.
    let center = ((h / 2) * w + w / 2) as usize;
    assert!(
        rg[center][0] >= MU_SENTINEL_MIN,
        "center should be interior"
    );
    assert_eq!(rg[center][1], 0.0, "interior DE must be 0");
}

#[test]
fn de_perturb_matches_direct_oracle_at_moderate_zoom() {
    // M8 distance estimation on the deep-zoom (tier B, integer) kernel. At ~30x
    // the f64 direct oracle is still accurate, so the floatexp DE (computed in
    // log space from the perturbation derivative) must reproduce de_plane/scale.
    // Guards the tier-B dz recurrence + fe_ln/exp DE path.
    let (w, h) = (64u32, 64u32);
    let scale = (3.5 / 1280.0) / 30.0;
    let view = ViewState::at(-0.16, 1.035, scale);
    let params = RenderParams {
        max_iter: 1500,
        de_shading: true,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;
    let rg = render_rg_tier(w, h, &view, &params, Tier::Perturb);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 4u32;
    let (mut checked, mut close) = (0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let (cre, cim) = c.to_f64_parts();
            let oracle = smooth_and_de_direct(cre, cim, params.max_iter as usize, bailout2, 2);
            let idx = (py * w + px) as usize;
            let mu = rg[idx][0];
            let de = rg[idx][1] as f64;
            if let (false, Some((_, de_plane))) = (mu >= MU_SENTINEL_MIN, oracle) {
                let expected = de_plane / scale;
                checked += 1;
                let rel = (de - expected).abs() / expected.abs().max(1e-6);
                worst = worst.max(rel);
                if rel < 0.15 {
                    close += 1;
                }
            }
        }
    }
    eprintln!("DE tier B: checked={checked} close={close} worst_rel={worst:.4}");
    assert!(
        checked > 10,
        "too few exterior pixels to validate: {checked}"
    );
    // The bulk must match; near-boundary slow-escape pixels have huge |dz| where
    // floatexp and the f64 oracle legitimately diverge (a shading heuristic, not
    // an exact count).
    assert!(
        close * 4 >= checked * 3,
        "only {close}/{checked} tier-B DE pixels matched the oracle (worst rel {worst:.4})"
    );
}

#[test]
fn chunked_solve_matches_unchunked() {
    // M8 TDR iteration chunking (SPEC 7.5): splitting the solve into banded
    // dispatches must produce a bit-identical mu field to the single-dispatch
    // solve -- the per-pixel math is unchanged, only the dispatch granularity.
    // Deep ~1e8 seahorse view so the heavy tier-B path is exercised.
    let (w, h) = (64u32, 64u32);
    let scale = (3.5 / 1280.0) / 1.0e8;
    let view = ViewState::at(-0.743_643_887_037_151, 0.131_825_904_205_33, scale);
    let params = RenderParams {
        max_iter: 4000,
        ..Default::default()
    };
    let single = render_mu_tier(w, h, &view, &params, Tier::Perturb);
    let chunked = render_mu_tier_chunked(w, h, &view, &params, Tier::Perturb, 8);
    assert_eq!(
        single, chunked,
        "banded solve must be bit-identical to the single-dispatch solve"
    );
}

#[test]
fn glitch_count_zero_on_good_reference_positive_without_rebasing() {
    // Item 2 (explicit Pauldelbrot glitch sentinel + count, SPEC 3.4). Zhuoran
    // rebasing (M3) keeps glitches ~0 on a well-referenced deep view -- the
    // counter validates that. Disabling rebasing lets the true orbit dip far
    // below the reference it is measured against (catastrophic cancellation in
    // Z_m + d), so the Pauldelbrot criterion |z|^2 < tol^2*|Z_m|^2 fires and the
    // count rises. ~1e5 seahorse valley: deep enough that the delta relies on
    // rebasing, with per-pixel dc large enough that disabling rebasing lets the
    // true orbit dip far below the reference (a tighter 1e8 view has dc so small
    // every pixel tracks the reference, so no glitch arises either way).
    let (w, h) = (64u32, 64u32);
    let scale = (3.5 / 1280.0) / 1.0e5;
    let view = ViewState::at(-0.743_643_887_037_151, 0.131_825_904_205_33, scale);
    let params = RenderParams {
        max_iter: 3000,
        ..Default::default()
    };
    let good = render_glitch_count_tier(w, h, &view, &params, Tier::Perturb);
    let bad_params = RenderParams {
        no_rebase: true,
        ..params
    };
    let bad = render_glitch_count_tier(w, h, &view, &bad_params, Tier::Perturb);
    eprintln!(
        "glitch counts: good(rebasing)={good} bad(no rebasing)={bad} of {}",
        w * h
    );
    // Well-referenced (rebasing on): rebasing fires long before the Pauldelbrot
    // ratio, so no residual glitch survives.
    assert_eq!(
        good, 0,
        "well-referenced deep view should have 0 glitches, got {good}"
    );
    // Rebasing off: many pixels glitch (the whole point of the instrumentation).
    assert!(
        bad > good,
        "disabling rebasing must raise the glitch count: bad={bad} good={good}"
    );
    assert!(
        bad > 100,
        "expected many glitches without rebasing, got only {bad}"
    );
}

#[test]
fn image_has_structure_not_uniform() {
    // A view straddling the boundary should contain both interior (black) and
    // exterior (coloured) pixels -> more than a handful of distinct colours.
    let (w, h) = (128u32, 128u32);
    let view = ViewState::at(-0.5, 0.0, 3.0 / w as f64);
    let buf = render_to_rgba(
        w,
        h,
        &view,
        &RenderParams::default(),
        &Palette::default_cyclic(),
    );
    let mut black = 0usize;
    let mut coloured = 0usize;
    for chunk in buf.chunks_exact(4) {
        if chunk[0] < 8 && chunk[1] < 8 && chunk[2] < 8 {
            black += 1;
        } else {
            coloured += 1;
        }
    }
    assert!(black > 50, "expected interior pixels, got {black}");
    assert!(coloured > 50, "expected exterior pixels, got {coloured}");
}

// ---------------------------------------------------------------------------
// FORMULAS.md Tier 1: Burning Ship, Tricorn, and the Celtic/Buffalo/Heart/
// Perpendicular abs-family. Deep-zoom oracle validation + structure checks.
// ---------------------------------------------------------------------------

/// Compare the GPU tier-B smooth count against the BigFloat oracle over a coarse
/// grid for an arbitrary [`Formula`]. Returns
/// (escaped, close_under_1, class_ok, class_total, worst). Mirrors the inline
/// loop the p2/p3 oracle tests use; the shader's pixel->dc mapping is the frag
/// centre = pixel + 0.5 convention.
fn formula_oracle(
    w: u32,
    h: u32,
    view: &ViewState,
    params: &RenderParams,
    scale: f64,
    formula: Formula,
) -> (usize, usize, usize, usize, f64) {
    const MU_SENTINEL_MIN: f32 = 0.5e30;
    let bailout2 = (params.bailout * params.bailout) as f64;
    let gpu = render_mu_tier(w, h, view, params, Tier::Perturb);
    let stride = 8u32;
    let (mut escaped, mut close, mut class_ok, mut class_total) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            // p reuses the power uniform (Phoenix constant for Tier 2); for the
            // abs family it is the default 2+0i and ignored.
            let oracle = smooth_mu_hp(
                &c,
                params.max_iter as usize,
                bailout2,
                params.p_re as f64,
                params.p_im as f64,
                formula,
            );
            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;
            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                escaped += 1;
                let diff = (mu as f64 - o).abs();
                worst = worst.max(diff);
                if diff < 1.0 {
                    close += 1;
                }
            }
        }
    }
    (escaped, close, class_ok, class_total, worst)
}

#[test]
fn burning_ship_perturbation_matches_hp_oracle_at_deep_zoom() {
    // Burning Ship at ~1e6 zoom on the antenna above the main hull -- past the f32
    // tier-A limit, so the folded-quadratic tier-B kernel (cancellation-free du =
    // sign(Zx)*dx delta with sign-flip handling + rebasing) is the only thing
    // holding structure. The GPU smooth count must match the BigFloat oracle
    // wherever both escape. This is the headline oracle validation for the fold.
    let (w, h) = (64u32, 64u32);
    let scale = (3.5 / 1280.0) / 1.0e5;
    // A well-referenced off-axis window where the abs fold genuinely bites (the
    // orbit crosses signs, so 2|xy| != 2xy) and every pixel escapes at ~100-140
    // iterations -- counts the folded ~48-bit double-float delta + sign-flip
    // handling + rebasing resolve against the oracle. A plain z^2 delta here
    // matches the oracle on only ~5/64 pixels (the fold is essential); the folded
    // kernel matches nearly all. (Deep burning-ship *boundary* pixels escape after
    // thousands of iterations, below the delta's resolution -- the same limit as
    // Mandelbrot's boundary outliers, worse here as the map is more chaotic -- so
    // the window is chosen off the boundary where escapes resolve.)
    let view = ViewState::at(-1.09010, -0.61790, scale);
    let params = RenderParams {
        max_iter: 4000,
        formula: Formula::BurningShip,
        ..Default::default()
    };
    let (escaped, close, class_ok, class_total, worst) =
        formula_oracle(w, h, &view, &params, scale, Formula::BurningShip);
    eprintln!(
        "burning-ship 1e5 oracle: class_ok={class_ok}/{class_total} escaped={escaped} close={close} worst={worst:.3}"
    );
    assert!(
        escaped > 10,
        "too few escaping pixels to validate: {escaped}"
    );
    // Set membership must agree everywhere (the strong correctness signal).
    assert!(
        class_ok * 10 >= class_total * 9,
        "classification agrees on only {class_ok}/{class_total}"
    );
    // Smooth counts: the large majority match the BigFloat oracle to <1 iteration.
    // The tolerance (>=80%) is looser than the Mandelbrot/Tricorn cases because
    // this window sits in a fold-active region (the orbit crosses signs, so the
    // abs fold genuinely bites) whose higher Lyapunov exponent burns the ~48-bit
    // double-float delta faster on the slowest-escaping pixels -- the same
    // boundary-resolution limit as Mandelbrot's p2 1e8 test, more prevalent here.
    // The residual is a precision limit, not a kernel error: the CPU f64 mirror
    // has fewer outliers at the identical point, and a plain z^2 delta (fold
    // disabled) matches on only ~5/64 -- the fold is essential and correct.
    assert!(
        close * 5 >= escaped * 4,
        "only {close}/{escaped} escaping pixels matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn tricorn_perturbation_matches_hp_oracle_at_deep_zoom() {
    // Tricorn / Mandelbar at ~1e6 zoom on the boundary off the real axis (the
    // conjugation only bites off-axis). Past the f32 tier-A limit, so the folded
    // tier-B kernel (neg_im branch) is validated against the BigFloat oracle.
    let (w, h) = (64u32, 64u32);
    let scale = (3.5 / 1280.0) / 1.0e6;
    // Off the real axis (Im ~ 0.09) so the conjugation genuinely bites: a plain
    // z^2 delta here matches the oracle on only ~8/64 pixels, the neg_im folded
    // delta on nearly all. Escapes resolve (~200-400 iters) so double-float holds.
    let view = ViewState::at(-0.79420, 0.08880, scale);
    let params = RenderParams {
        max_iter: 4000,
        formula: Formula::Tricorn,
        ..Default::default()
    };
    let (escaped, close, class_ok, class_total, worst) =
        formula_oracle(w, h, &view, &params, scale, Formula::Tricorn);
    eprintln!(
        "tricorn 1e6 oracle: class_ok={class_ok}/{class_total} escaped={escaped} close={close} worst={worst:.3}"
    );
    assert!(
        escaped > 10,
        "too few escaping pixels to validate: {escaped}"
    );
    assert!(
        class_ok * 10 >= class_total * 9,
        "classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= escaped * 9,
        "only {close}/{escaped} escaping pixels matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn phoenix_perturbation_matches_hp_oracle_at_deep_zoom() {
    // Phoenix z_{n+1}=z_n^2+c+p*z_{n-1}, p=-0.5, at ~1e5 zoom on the off-axis body
    // boundary (c ~ (0.4310175, 0.2), from zzz_probe_phoenix_boundary). Past the
    // f32 tier-A limit, so the second-order floatexp tier-B kernel (coupled delta
    // d'=2*Z*d+d^2+dc+p*d_prev + the two-term rebase) is the only thing holding
    // structure. Its smooth count must match the BigFloat oracle wherever both
    // escape. This is the headline oracle validation for the Phoenix delta.
    let (w, h) = (64u32, 64u32);
    let scale = (3.5 / 1280.0) / 1.0e5;
    // Exterior window ~1e-3 outside the im=0.2 body boundary: every pixel escapes
    // at ~170-175 iters (from zzz_probe), so the double-float delta resolves them
    // exactly -- isolating delta correctness from the boundary-resolution limit.
    let view = ViewState::at(0.432017506709672, 0.2, scale);
    let params = RenderParams {
        max_iter: 4000,
        formula: Formula::Phoenix,
        p_re: -0.5,
        p_im: 0.0,
        ..Default::default()
    };
    let (escaped, close, class_ok, class_total, worst) =
        formula_oracle(w, h, &view, &params, scale, Formula::Phoenix);
    eprintln!(
        "phoenix 1e5 oracle: class_ok={class_ok}/{class_total} escaped={escaped} close={close} worst={worst:.3}"
    );
    assert!(
        escaped > 10,
        "too few escaping pixels to validate: {escaped}"
    );
    assert!(
        class_ok * 10 >= class_total * 9,
        "classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= escaped * 9,
        "only {close}/{escaped} escaping pixels matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn phoenix_perturbation_matches_direct_at_moderate_zoom() {
    // Moderate zoom: the direct f32 Phoenix kernel (tier A) is accurate ground
    // truth, so the second-order perturbation kernel (tier B) must reproduce it --
    // the tier-A-vs-tier-B agreement check for Phoenix.
    let (w, h) = (96u32, 96u32);
    let scale = (3.0 / 1280.0) / 30.0;
    // ~30x on the im=0.2 body boundary (c_re ~ 0.431), so the window straddles
    // interior and exterior -- a real structured mix for the A/B comparison.
    let view = ViewState::at(0.431, 0.2, scale);
    let params = RenderParams {
        max_iter: 1500,
        formula: Formula::Phoenix,
        p_re: -0.5,
        p_im: 0.0,
        ..Default::default()
    };
    let pal = Palette::default_cyclic();
    let a = render_to_rgba_tier(w, h, &view, &params, &pal, Tier::Direct);
    let b = render_to_rgba_tier(w, h, &view, &params, &pal, Tier::Perturb);
    let is_black = |p: [u8; 4]| p[0] < 8 && p[1] < 8 && p[2] < 8;
    let (mut black, mut coloured) = (0usize, 0usize);
    for x in 0..w {
        for y in 0..h {
            if is_black(pixel(&a, w, x, y)) {
                black += 1;
            } else {
                coloured += 1;
            }
        }
    }
    assert!(
        black > 50 && coloured > 50,
        "phoenix direct image lacks structure: black={black} coloured={coloured}"
    );
    let total = (w * h) as usize;
    let mut class_mismatch = 0usize;
    for i in 0..total {
        let pa = [a[i * 4], a[i * 4 + 1], a[i * 4 + 2], 255];
        let pb = [b[i * 4], b[i * 4 + 1], b[i * 4 + 2], 255];
        if is_black(pa) != is_black(pb) {
            class_mismatch += 1;
        }
    }
    let class_frac = class_mismatch as f64 / total as f64;
    eprintln!("phoenix moderate: black={black} coloured={coloured} class_frac={class_frac:.4}");
    assert!(
        class_frac < 0.02,
        "phoenix interior/exterior disagrees on {:.1}% of pixels",
        class_frac * 100.0
    );
}

#[test]
fn polynomial_perturbation_matches_hp_oracle_at_deep_zoom() {
    // Lacunary cubic z->z^2+k*z^3+c (k=1) at ~1e5 zoom on the boundary. Past the
    // f32 tier-A limit, so the binomial-sum tier-B kernel (d'=(2Z+3kZ^2)d +
    // (1+3kZ)d^2 + k d^3 + dc) is validated against the BigFloat oracle. base 3.
    let (w, h) = (64u32, 64u32);
    let scale = (3.5 / 1280.0) / 1.0e5;
    // Exterior window ~3e-3 outside the im=0.3 boundary: every pixel escapes fast
    // (~37 iters, from zzz_probe), resolving exactly against the oracle.
    let view = ViewState::at(0.291460249281073, 0.3, scale);
    let params = RenderParams {
        max_iter: 4000,
        formula: Formula::Polynomial,
        ..Default::default()
    };
    let (escaped, close, class_ok, class_total, worst) =
        formula_oracle(w, h, &view, &params, scale, Formula::Polynomial);
    eprintln!(
        "cubic 1e5 oracle: class_ok={class_ok}/{class_total} escaped={escaped} close={close} worst={worst:.3}"
    );
    assert!(
        escaped > 10,
        "too few escaping pixels to validate: {escaped}"
    );
    assert!(
        class_ok * 10 >= class_total * 9,
        "classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= escaped * 9,
        "only {close}/{escaped} escaping pixels matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn burning_ship_perturbation_matches_direct_at_moderate_zoom() {
    // At moderate zoom the direct f32 solver (tier A folded quad) is an accurate
    // ground truth, so the perturbation solver (tier B folded delta) must
    // reproduce it -- the tier-A-vs-tier-B agreement check for the Burning Ship.
    let (w, h) = (96u32, 96u32);
    let scale = (3.5 / 1280.0) / 30.0; // ~30x on an off-axis hull boundary
    let view = ViewState::at(-0.765, -0.935, scale);
    let params = RenderParams {
        max_iter: 1500,
        formula: Formula::BurningShip,
        ..Default::default()
    };
    let pal = Palette::default_cyclic();
    let a = render_to_rgba_tier(w, h, &view, &params, &pal, Tier::Direct);
    let b = render_to_rgba_tier(w, h, &view, &params, &pal, Tier::Perturb);

    let is_black = |p: [u8; 4]| p[0] < 8 && p[1] < 8 && p[2] < 8;
    let (mut black, mut coloured) = (0usize, 0usize);
    for x in 0..w {
        for y in 0..h {
            if is_black(pixel(&a, w, x, y)) {
                black += 1;
            } else {
                coloured += 1;
            }
        }
    }
    assert!(
        black > 100 && coloured > 100,
        "burning-ship direct image lacks structure: black={black} coloured={coloured}"
    );

    let total = (w * h) as usize;
    let mut class_mismatch = 0usize;
    let mut sum_diff = 0u64;
    for i in 0..total {
        let pa = [a[i * 4], a[i * 4 + 1], a[i * 4 + 2], 255];
        let pb = [b[i * 4], b[i * 4 + 1], b[i * 4 + 2], 255];
        if is_black(pa) != is_black(pb) {
            class_mismatch += 1;
        }
        for k in 0..3 {
            sum_diff += (pa[k] as i32 - pb[k] as i32).unsigned_abs() as u64;
        }
    }
    let class_frac = class_mismatch as f64 / total as f64;
    let mean_diff = sum_diff as f64 / (total * 3) as f64;
    eprintln!("burning-ship moderate: black={black} coloured={coloured} class_frac={class_frac:.4} mean_diff={mean_diff:.2}");
    // Set membership is the correctness signal and agrees to ~99.99% -- the deep
    // oracle test confirms tier B is exact. The mean colour difference is looser
    // than the Mandelbrot case: the Burning Ship boundary is more chaotic (higher
    // Lyapunov), so the f32 tier-A orbit rounds the smooth escape count more
    // coarsely than the double-float tier B, shifting exterior colours. That is an
    // f32-reference limitation, not a tier-B error (tier B matches the BigFloat
    // oracle to worst 0.000 in burning_ship_perturbation_matches_hp_oracle_at_deep_zoom).
    assert!(
        class_frac < 0.02,
        "burning-ship interior/exterior disagrees on {:.1}% of pixels",
        class_frac * 100.0
    );
    assert!(
        mean_diff < 35.0,
        "burning-ship mean colour difference too large: {mean_diff:.2}"
    );
}

#[test]
fn abs_family_renders_structure() {
    // Every Tier-1 abs-fold formula must render a structured image (a real mix of
    // interior and exterior) end-to-end through render_to_rgba (tier selection ->
    // folded solve -> shade), not a uniform field or NaN garbage. Whole-set-ish
    // framings; each is a distinct fractal. (CPU-reference correctness for these
    // is guarded by reference::tests::abs_formulas_diverge_from_mandelbrot_orbit.)
    let (w, h) = (96u32, 96u32);
    let pal = Palette::default_cyclic();
    let cases = [
        (Formula::BurningShip, (-0.5f64, -0.5f64), 3.0f64),
        (Formula::Tricorn, (-0.25, 0.0), 3.5),
        (Formula::Celtic, (-0.6, 0.0), 3.2),
        (Formula::Buffalo, (-0.5, -0.4), 3.2),
        (Formula::Heart, (-0.3, 0.0), 3.2),
        (Formula::Perpendicular, (-0.5, 0.0), 3.2),
    ];
    for (f, (cx, cy), span) in cases {
        let view = ViewState::at(cx, cy, span / w as f64);
        let params = RenderParams {
            max_iter: 1000,
            formula: f,
            ..Default::default()
        };
        let buf = render_to_rgba(w, h, &view, &params, &pal);
        let is_black = |p: [u8; 4]| p[0] < 8 && p[1] < 8 && p[2] < 8;
        let (mut black, mut coloured) = (0usize, 0usize);
        for x in 0..w {
            for y in 0..h {
                if is_black(pixel(&buf, w, x, y)) {
                    black += 1;
                } else {
                    coloured += 1;
                }
            }
        }
        assert!(
            black > 100 && coloured > 100,
            "{f:?} image lacks structure: black={black} coloured={coloured}"
        );
    }
}

// ---------------------------------------------------------------------------
// Tier 3 rational maps (FORMULAS.md): Nova + Magnet, direct-tier root-convergence.
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn diag_nova_scan_for_false_black() {
    // DIAGNOSTIC (ignored by default): scan Nova centres at zoom 1e6 and report
    // centres where the GPU perturbation kernel calls a pixel non-converged
    // (black) while the oracle says it converges -> a perturbation glitch.
    let (w, h) = (48u32, 48u32);
    let scale = (3.5 / 1280.0) / 1.0e6;
    let params = RenderParams {
        max_iter: 800,
        formula: Formula::Nova,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;
    const MU_SENTINEL_MIN: f32 = 0.5e30;
    let _ = scale;
    let centers = [(-1.40f64, 0.0f64), (-0.85, 0.30), (0.30, 0.55), (-0.30, 0.62)];
    for &(cre, cim) in &centers {
        for &zl in &[6.0f64, 7.0, 8.0, 9.0] {
            let sc = (3.5 / 1280.0) / 10f64.powf(zl);
            let view = ViewState::at(cre, cim, sc);
            let gpu = render_mu_tier(w, h, &view, &params, Tier::Perturb);
            let (mut oc, mut fb, mut root_bad, mut sub_bad) = (0usize, 0usize, 0usize, 0usize);
            for py in (0..h).step_by(3) {
                for px in (0..w).step_by(3) {
                    let offx = px as f64 + 0.5 - 0.5 * w as f64;
                    let offy = py as f64 + 0.5 - 0.5 * h as f64;
                    let mut c = view.center.clone();
                    c.add_f64(offx * sc, -offy * sc);
                    let oracle = nova_mu_hp(&c, params.max_iter as usize, bailout2);
                    let mu = gpu[(py * w + px) as usize];
                    let gpu_black = mu >= MU_SENTINEL_MIN;
                    if let Some(o) = oracle {
                        oc += 1;
                        if gpu_black {
                            fb += 1;
                            continue;
                        }
                        if (mu.floor() as i64) != (o.floor() as i64) {
                            root_bad += 1;
                        }
                        let (sg, so) = (mu as f64 - mu.floor() as f64, o - o.floor());
                        let d = (sg - so).abs();
                        if d.min(1.0 - d) >= 0.1 {
                            sub_bad += 1;
                        }
                    }
                }
            }
            let pc = |x: usize| if oc > 0 { 100.0 * x as f64 / oc as f64 } else { 0.0 };
            eprintln!(
                "center=({cre:+.2},{cim:+.2}) zoom=1e{zl:.0}: oracle_conv={oc} false_black={:.1}% root_bad={:.1}% sub_bad={:.1}%",
                pc(fb), pc(root_bad), pc(sub_bad)
            );
        }
    }
}

#[test]
fn nova_direct_matches_hp_oracle() {
    // The f32 Nova kernel (root-basin convergence) must agree with the BigFloat
    // nova_mu_hp oracle over a whole-set grid: (1) classification (converged vs
    // interior/black), (2) which root basin (integer part of mu), and (3) the
    // smooth convergence sub-count (fractional part, compared wrap-tolerant since
    // it is a cyclic band). This validates the rational direct kernel end-to-end.
    let (w, h) = (64u32, 64u32);
    let scale = 2.6 / w as f64;
    let view = ViewState::at(0.0, 0.0, scale);
    let params = RenderParams {
        max_iter: 400,
        formula: Formula::Nova,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;
    let gpu = render_mu_tier(w, h, &view, &params, Tier::Direct);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 4u32;
    let (mut converged, mut root_ok, mut sub_close, mut class_ok, mut class_total) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = nova_mu_hp(&c, params.max_iter as usize, bailout2);
            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;
            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                converged += 1;
                if (mu.floor() as i64) == (o.floor() as i64) {
                    root_ok += 1;
                }
                let (sg, so) = (mu as f64 - mu.floor() as f64, o - o.floor());
                let d = (sg - so).abs();
                let d = d.min(1.0 - d); // cyclic band
                worst = worst.max(d);
                if d < 0.1 {
                    sub_close += 1;
                }
            }
        }
    }
    eprintln!(
        "nova oracle: class_ok={class_ok}/{class_total} converged={converged} root_ok={root_ok} sub_close={sub_close} worst_sub={worst:.4}"
    );
    assert!(
        converged > 40,
        "too few converged pixels to validate: {converged}"
    );
    assert!(
        class_ok * 20 >= class_total * 19,
        "nova classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        root_ok * 20 >= converged * 19,
        "nova root basin agrees on only {root_ok}/{converged}"
    );
    assert!(
        sub_close * 10 >= converged * 9,
        "only {sub_close}/{converged} nova sub-counts matched (worst {worst:.4})"
    );
}

#[test]
fn magnet_direct_matches_hp_oracle() {
    // The f32 Magnet kernel must agree with the BigFloat magnet_mu_hp oracle over
    // a grid: classification (stopped vs interior/black) and the smooth stopping
    // count where both stop. Metallic-bulb convergence + escape in one map.
    let (w, h) = (64u32, 64u32);
    let scale = 3.0 / w as f64;
    let view = ViewState::at(0.0, 0.0, scale);
    let params = RenderParams {
        max_iter: 400,
        formula: Formula::Magnet,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;
    let gpu = render_mu_tier(w, h, &view, &params, Tier::Direct);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 4u32;
    let (mut stopped, mut close, mut class_ok, mut class_total) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = magnet_mu_hp(&c, params.max_iter as usize, bailout2);
            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;
            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                stopped += 1;
                let diff = (mu as f64 - o).abs();
                worst = worst.max(diff);
                if diff < 2.0 {
                    close += 1;
                }
            }
        }
    }
    eprintln!(
        "magnet oracle: class_ok={class_ok}/{class_total} stopped={stopped} close={close} worst={worst:.3}"
    );
    assert!(
        stopped > 20,
        "too few stopping pixels to validate: {stopped}"
    );
    assert!(
        class_ok * 20 >= class_total * 19,
        "magnet classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= stopped * 9,
        "only {close}/{stopped} magnet counts matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn nova_perturbation_matches_hp_oracle_at_deep_zoom() {
    // Nova at ~1e6 zoom on the real-axis basin junction (the root-1 basin meets the
    // two complex-conjugate root basins), past the f32 tier-A wall. The convergence-
    // perturbation kernel (solve_perturb_nova: telescoped delta d' = (2/3)d + dc -
    // (1/3) d(2Z+d)/(Z^2 z^2), no rebasing, reference/delta step tracked apart) is
    // the only thing holding the three-basin structure. It must reproduce the
    // BigFloat nova_mu_hp oracle over a grid: (1) classification (converged vs
    // black), (2) root basin (integer part of mu), (3) the cyclic smooth sub-count
    // (fractional part). This is the headline deep-zoom validation for Nova.
    let (w, h) = (64u32, 64u32);
    let scale = (2.6 / 1280.0) / 1.0e6;
    let view = ViewState::at(-1.40, 0.0, scale);
    let params = RenderParams {
        max_iter: 800,
        formula: Formula::Nova,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;
    let gpu = render_mu_tier(w, h, &view, &params, Tier::Perturb);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 4u32;
    let (mut converged, mut root_ok, mut sub_close, mut class_ok, mut class_total) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut basins = std::collections::HashSet::new();
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = nova_mu_hp(&c, params.max_iter as usize, bailout2);
            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;
            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                converged += 1;
                basins.insert(o.floor() as i64);
                if (mu.floor() as i64) == (o.floor() as i64) {
                    root_ok += 1;
                }
                let (sg, so) = (mu as f64 - mu.floor() as f64, o - o.floor());
                let d = (sg - so).abs();
                let d = d.min(1.0 - d); // cyclic band
                worst = worst.max(d);
                if d < 0.1 {
                    sub_close += 1;
                }
            }
        }
    }
    eprintln!(
        "nova 1e6 oracle: class_ok={class_ok}/{class_total} converged={converged} root_ok={root_ok} sub_close={sub_close} basins={} worst_sub={worst:.4}",
        basins.len()
    );
    assert!(
        converged > 40,
        "too few converged pixels to validate: {converged}"
    );
    // Genuine multi-basin structure (not a degenerate single-basin window).
    assert!(
        basins.len() >= 2,
        "window lacks basin diversity: {}",
        basins.len()
    );
    assert!(
        class_ok * 20 >= class_total * 19,
        "nova deep classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        root_ok * 20 >= converged * 19,
        "nova deep root basin agrees on only {root_ok}/{converged}"
    );
    assert!(
        sub_close * 10 >= converged * 9,
        "only {sub_close}/{converged} nova deep sub-counts matched (worst {worst:.4})"
    );
}

#[test]
fn magnet_perturbation_matches_hp_oracle_at_deep_zoom() {
    // Magnet I at ~1e6 zoom on a pure-convergence window (c ~ (1.56, 1.32), a
    // metallic bulb interior with a smooth convergence-count gradient and no escape
    // pixels), past the f32 tier-A wall. The convergence-perturbation kernel
    // (solve_perturb_magnet: dN = 2Zd+d^2+dc, dD = 2d+dc, dR = (dN-R_Z dD)/(D_Z+dD),
    // d' = dR(2R_Z+dR); C rides in as the center_df uniform since it sits
    // nonlinearly in the map) must reproduce the BigFloat magnet_mu_hp oracle: both
    // classification and the smooth convergence count. A pure-convergence window is
    // chosen deliberately: escape counts near the converge/escape boundary are
    // chaotically sensitive to sub-pixel c (the same boundary-resolution limit the
    // Tricorn/Burning-Ship deep tests document, worst ~190), whereas the smooth
    // convergence gradient isolates the delta's accuracy. Escape classification is
    // exercised by magnet_direct_matches_hp_oracle.
    let (w, h) = (64u32, 64u32);
    let scale = (2.6 / 1280.0) / 1.0e6;
    let view = ViewState::at(1.56, 1.32, scale);
    let params = RenderParams {
        max_iter: 800,
        formula: Formula::Magnet,
        ..Default::default()
    };
    let bailout2 = (params.bailout * params.bailout) as f64;
    let gpu = render_mu_tier(w, h, &view, &params, Tier::Perturb);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 4u32;
    let (mut stopped, mut close, mut class_ok, mut class_total) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = magnet_mu_hp(&c, params.max_iter as usize, bailout2);
            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;
            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                stopped += 1;
                let diff = (mu as f64 - o).abs();
                worst = worst.max(diff);
                if diff < 2.0 {
                    close += 1;
                }
            }
        }
    }
    eprintln!(
        "magnet 1e6 oracle: class_ok={class_ok}/{class_total} stopped={stopped} close={close} worst={worst:.3}"
    );
    assert!(
        stopped > 40,
        "too few stopping pixels to validate: {stopped}"
    );
    assert!(
        class_ok * 10 >= class_total * 9,
        "magnet deep classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        close * 10 >= stopped * 9,
        "only {close}/{stopped} magnet deep counts matched the oracle (worst {worst:.3})"
    );
}

#[test]
fn rational_maps_render_structure() {
    // Nova and Magnet must render structured images end-to-end (tier selection ->
    // rational direct kernel -> shade), not a uniform field or NaN garbage. Nova
    // is coloured with density 1/3 so its three root bands tile the palette.
    let (w, h) = (96u32, 96u32);
    let pal = Palette::default_cyclic();
    let cases = [
        (Formula::Nova, 2.6f64, 1.0f32 / 3.0),
        (Formula::Magnet, 3.0, 0.05f32),
    ];
    for (f, span, density) in cases {
        let view = ViewState::at(0.0, 0.0, span / w as f64);
        let params = RenderParams {
            max_iter: 400,
            formula: f,
            color_density: density,
            ..Default::default()
        };
        let buf = render_to_rgba(w, h, &view, &params, &pal);
        // Rational root basins fill most of the plane (few black pixels, unlike
        // escape sets), so "structure" here means colour diversity, not black
        // count: collect coarse-quantized colours and require several distinct
        // regions (Nova's >=3 root petals; Magnet's bulbs + exterior).
        let mut colours = std::collections::HashSet::new();
        let mut coloured = 0usize;
        for x in 0..w {
            for y in 0..h {
                let p = pixel(&buf, w, x, y);
                if p[0] >= 8 || p[1] >= 8 || p[2] >= 8 {
                    coloured += 1;
                }
                colours.insert((p[0] / 32, p[1] / 32, p[2] / 32));
            }
        }
        assert!(
            coloured > 1000 && colours.len() >= 4,
            "{f:?} image lacks structure: coloured={coloured} distinct_colours={}",
            colours.len()
        );
    }
}

// ---------------------------------------------------------------------------
// Tier 4 transcendental maps (FORMULAS.md): SinZ + ExpZ, direct-tier gallery mode.
// Unbounded orbits, no |z|>R escape radius; no deep zoom (pinned to tier A).
// ---------------------------------------------------------------------------

#[test]
fn sinz_direct_matches_hp_oracle() {
    // The f32 sine kernel (z -> c*sin(z), escape on |Im z| > R) must agree with the
    // BigFloat sinz_mu_hp oracle over a grid: (1) escaped-vs-interior classification
    // and (2) the continuous count for EARLY escapers. Transcendental maps are
    // expanding, so f32 and f64 orbits diverge for pixels that take many iterations
    // to escape -- count agreement is only meaningful for low-count escapers; deep
    // pixels are validated by classification. Guards the sine direct kernel.
    let (w, h) = (48u32, 48u32);
    let scale = 8.0 / w as f64;
    let view = ViewState::at(0.0, 0.0, scale);
    let params = RenderParams {
        max_iter: 200,
        formula: Formula::SinZ,
        ..Default::default()
    };
    let gpu = render_mu_tier(w, h, &view, &params, Tier::Direct);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 3u32;
    let (mut class_ok, mut class_total, mut early, mut early_close, mut mutual) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut worst_early = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = sinz_mu_hp(&c, params.max_iter as usize);
            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;
            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                mutual += 1;
                if o < 8.0 {
                    early += 1;
                    let d = (mu as f64 - o).abs();
                    worst_early = worst_early.max(d);
                    if d < 1.0 {
                        early_close += 1;
                    }
                }
            }
        }
    }
    eprintln!(
        "sinz oracle: class_ok={class_ok}/{class_total} mutual={mutual} early={early} early_close={early_close} worst_early={worst_early:.4}"
    );
    assert!(early > 20, "too few early escapers to validate: {early}");
    assert!(
        class_ok * 10 >= class_total * 8,
        "sinz classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        early_close * 10 >= early * 9,
        "only {early_close}/{early} early sinz counts matched (worst {worst_early:.4})"
    );
}

#[test]
fn expz_direct_matches_hp_oracle() {
    // The f32 exponential kernel (z -> c*exp(z), escape on Re z > R) must agree with
    // the BigFloat expz_mu_hp oracle: escaped-vs-interior classification, plus count
    // agreement for early escapers (same chaotic-divergence caveat as SinZ).
    let (w, h) = (48u32, 48u32);
    let scale = 8.0 / w as f64;
    let view = ViewState::at(0.0, 0.0, scale);
    let params = RenderParams {
        max_iter: 200,
        formula: Formula::ExpZ,
        ..Default::default()
    };
    let gpu = render_mu_tier(w, h, &view, &params, Tier::Direct);
    const MU_SENTINEL_MIN: f32 = 0.5e30;

    let stride = 3u32;
    let (mut class_ok, mut class_total, mut early, mut early_close, mut mutual) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut worst_early = 0.0f64;
    for py in (0..h).step_by(stride as usize) {
        for px in (0..w).step_by(stride as usize) {
            let offx = px as f64 + 0.5 - 0.5 * w as f64;
            let offy = py as f64 + 0.5 - 0.5 * h as f64;
            let mut c = view.center.clone();
            c.add_f64(offx * scale, -offy * scale);
            let oracle = expz_mu_hp(&c, params.max_iter as usize);
            let mu = gpu[(py * w + px) as usize];
            let gpu_interior = mu >= MU_SENTINEL_MIN;
            class_total += 1;
            if gpu_interior == oracle.is_none() {
                class_ok += 1;
            }
            if let (false, Some(o)) = (gpu_interior, oracle) {
                mutual += 1;
                if o < 8.0 {
                    early += 1;
                    let d = (mu as f64 - o).abs();
                    worst_early = worst_early.max(d);
                    if d < 1.0 {
                        early_close += 1;
                    }
                }
            }
        }
    }
    eprintln!(
        "expz oracle: class_ok={class_ok}/{class_total} mutual={mutual} early={early} early_close={early_close} worst_early={worst_early:.4}"
    );
    assert!(early > 20, "too few early escapers to validate: {early}");
    assert!(
        class_ok * 10 >= class_total * 8,
        "expz classification agrees on only {class_ok}/{class_total}"
    );
    assert!(
        early_close * 10 >= early * 9,
        "only {early_close}/{early} early expz counts matched (worst {worst_early:.4})"
    );
}

#[test]
fn transcendental_maps_render_structure() {
    // SinZ and ExpZ must render structured images end-to-end (tier selection ->
    // transcendental direct kernel -> shade), not a uniform field or NaN garbage.
    // Escape sets, so "structure" is a healthy mix of black (interior) and coloured
    // (escaped) pixels plus colour diversity.
    let (w, h) = (96u32, 96u32);
    let pal = Palette::default_cyclic();
    for f in [Formula::SinZ, Formula::ExpZ] {
        let view = ViewState::at(0.0, 0.0, 8.0 / w as f64);
        let params = RenderParams {
            max_iter: 300,
            formula: f,
            ..Default::default()
        };
        let buf = render_to_rgba(w, h, &view, &params, &pal);
        let mut colours = std::collections::HashSet::new();
        let (mut black, mut coloured) = (0usize, 0usize);
        for x in 0..w {
            for y in 0..h {
                let p = pixel(&buf, w, x, y);
                if p[0] < 8 && p[1] < 8 && p[2] < 8 {
                    black += 1;
                } else {
                    coloured += 1;
                }
                colours.insert((p[0] / 32, p[1] / 32, p[2] / 32));
            }
        }
        assert!(
            black > 100 && coloured > 100 && colours.len() >= 4,
            "{f:?} image lacks structure: black={black} coloured={coloured} distinct_colours={}",
            colours.len()
        );
    }
}
