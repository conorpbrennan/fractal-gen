//! Render a fractal view to a 24-bit BMP (no image-crate dependency; Windows
//! opens BMP natively). Useful for eyeballing output from a headless session.
//!
//! Usage: cargo run --release --bin snapshot [out.bmp]
//! Pick the formula with the FORMULA env var (case-insensitive): mandelbrot
//! (default), burningship, tricorn, celtic, buffalo, heart, perpendicular,
//! phoenix, poly, nova, magnet. Each non-default formula gets a framing that
//! shows its signature structure.

use std::path::Path;

use fractal_gen::color::Palette;
use fractal_gen::export::write_bmp;
use fractal_gen::formula::Formula;
use fractal_gen::headless::render_to_rgba;
use fractal_gen::renderer::RenderParams;
use fractal_gen::view::ViewState;

/// Colour density for the default (Mandelbrot / escape) framings.
const DEFAULT_DENSITY: f32 = 0.05;

/// Map the FORMULA env var to a formula plus a framing (centre, scale-per-px at
/// 1280 wide), DE-shading toggle, and the Phoenix constant `p = (p_re, p_im)`
/// (reuses the power uniform; ignored by every non-Phoenix map). DE shading is
/// left on only for the holomorphic Mandelbrot (the other kernels write de = 0).
fn select() -> (Formula, ViewState, bool, (f32, f32)) {
    let name = std::env::var("FORMULA").unwrap_or_default().to_lowercase();
    let w = 1280.0;
    let no_p = (2.0f32, 0.0f32);
    match name.as_str() {
        "burningship" | "ship" => (
            // Whole ship, flipped so the hull sits upright (im axis increases up).
            Formula::BurningShip,
            ViewState::at(-0.5, -0.5, 3.0 / w),
            false,
            no_p,
        ),
        "tricorn" | "mandelbar" => (
            Formula::Tricorn,
            ViewState::at(-0.25, 0.0, 3.5 / w),
            false,
            no_p,
        ),
        "celtic" => (
            Formula::Celtic,
            ViewState::at(-0.6, 0.0, 3.2 / w),
            false,
            no_p,
        ),
        "buffalo" => (
            Formula::Buffalo,
            ViewState::at(-0.5, -0.4, 3.2 / w),
            false,
            no_p,
        ),
        "heart" => (
            Formula::Heart,
            ViewState::at(-0.3, 0.0, 3.2 / w),
            false,
            no_p,
        ),
        "perpendicular" | "perp" => (
            Formula::Perpendicular,
            ViewState::at(-0.5, 0.0, 3.2 / w),
            false,
            no_p,
        ),
        "phoenix" => (
            // Phoenix parameter plane at the classic p = -0.5; whole-set framing.
            Formula::Phoenix,
            ViewState::at(0.0, 0.0, 3.0 / w),
            false,
            (-0.5, 0.0),
        ),
        "polynomial" | "poly" | "cubic" => (
            Formula::Polynomial,
            ViewState::at(0.0, 0.0, 3.0 / w),
            false,
            no_p,
        ),
        // Tier 3 rational maps (FORMULAS.md): direct-tier root-convergence. Nova's
        // mu integer part is the root index, so density = 1/3 tiles the three root
        // petals across the palette (see main()); whole-set framing about origin.
        "nova" | "newton" => (Formula::Nova, ViewState::at(0.0, 0.0, 2.6 / w), false, no_p),
        "magnet" | "magnet1" => (
            Formula::Magnet,
            ViewState::at(0.0, 0.0, 3.0 / w),
            false,
            no_p,
        ),
        // Tier 4 transcendental maps (FORMULAS.md): direct-tier "gallery mode" only
        // (unbounded orbits, no |z|>R escape, no deep zoom). Whole-plane framing.
        "sinz" | "sine" => (Formula::SinZ, ViewState::at(0.0, 0.0, 8.0 / w), false, no_p),
        "expz" | "exp" => (Formula::ExpZ, ViewState::at(0.0, 0.0, 8.0 / w), false, no_p),
        _ => (
            // Default: the seahorse valley with DE shading (unchanged from before).
            Formula::PowerMandelbrot,
            ViewState::at(-0.745, 0.113, 0.055 / w),
            true,
            no_p,
        ),
    }
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "snapshot.bmp".into());
    let (w, h) = (1280u32, 960u32);

    let (formula, mut view, de_shading, (p_re, p_im)) = select();
    // Optional deep-zoom eyeball overrides (exercise the tier-B perturbation
    // kernels, which the whole-set framings never reach): ZOOM divides the
    // scale-per-pixel, CENTER_RE / CENTER_IM re-centre the view. Parsed here so a
    // headless session can point snapshot at an oracle-validated deep window.
    let env_f64 = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok());
    let zoom = env_f64("ZOOM").unwrap_or(1.0).max(1.0);
    if zoom > 1.0 || env_f64("CENTER_RE").is_some() || env_f64("CENTER_IM").is_some() {
        let (cre, cim) = view.center.to_f64_parts();
        let re = env_f64("CENTER_RE").unwrap_or(cre);
        let im = env_f64("CENTER_IM").unwrap_or(cim);
        view = ViewState::at(re, im, view.scale.to_f64() / zoom);
    }
    // Optional PALETTE env var: pick a builtin by name (case-insensitive) and
    // take its shipped density. Otherwise: Nova encodes the root index in mu's
    // integer part; density = 1/3 puts each of the three root basins in its own
    // third of the palette (distinct petals).
    let builtin = std::env::var("PALETTE").ok().and_then(|want| {
        Palette::builtins()
            .into_iter()
            .find(|(name, _, _)| name.eq_ignore_ascii_case(&want))
    });
    let (palette, color_density) = match builtin {
        Some((_, pal, density)) => (pal, density),
        None => (
            Palette::default_cyclic(),
            if formula == Formula::Nova {
                1.0 / 3.0
            } else {
                DEFAULT_DENSITY
            },
        ),
    };
    let params = RenderParams {
        max_iter: 1500,
        bailout: 256.0,
        color_offset: 0.0,
        color_density,
        formula,
        de_shading,
        p_re,
        p_im,
        ..Default::default()
    };

    let rgba = render_to_rgba(w, h, &view, &params, &palette);
    write_bmp(Path::new(&path), w, h, &rgba).expect("write bmp");
    println!("wrote {path} ({w}x{h}) formula={}", formula.label());
}
