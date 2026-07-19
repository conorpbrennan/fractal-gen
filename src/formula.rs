//! Fractal formula selection (FORMULAS.md Tier 1). The default is the power map
//! `z -> z^p + c` (Mandelbrot / multibrot); the other variants are the
//! quadratic-class abs-folds catalogued by Munafo (mrob.com Mu-Ency) and Karl
//! Runmo / "Claude" (Kalles Fraktaler): Burning Ship, Tricorn/Mandelbar, and the
//! Celtic / Buffalo / Heart / Perpendicular abs-family.
//!
//! This enum is the formula seam: it flows through `RenderParams` -> `Uniforms`
//! (`formula` discriminant) -> `SolveKey` (a change forces an orbit recompute +
//! re-solve) -> `ReferenceOrbit::compute` / the oracle -> a `select` in the WGSL
//! solve kernel, exactly mirroring the `p_re`/`p_im` power plumbing from M6a. To
//! add a formula: add a variant, its `id`, its abs-fold `flags`, and the matching
//! branch in `shaders/solve.wgsl` (the id/flag decode is duplicated there).
//!
//! ## The abs-family, defined
//!
//! Every non-power variant here is a one-line abs-fold of the quadratic. Writing
//! `z = x + iy`, the squared value is `z^2 = (x^2 - y^2) + i(2xy)`. Folding the
//! input with `abs` (`|x|`, `|y|`) never changes `x^2 - y^2` (a square is
//! sign-blind), so the **real** output is always `x^2 - y^2` -- optionally
//! wrapped in `abs` (`abs_re`) -- and the fold only reshapes the **imaginary**
//! cross term `2*u*v` where `u = |x|?`, `v = |y|?`, optionally negated (`neg_im`,
//! the conjugation that makes the Tricorn). Concretely (`(rx, ry)` is the output
//! before adding `c`):
//!
//! ```text
//! PowerMandelbrot  z -> z^p + c                    (holomorphic; not an abs-fold)
//! BurningShip      rx = x^2 - y^2,    ry =  2|x||y|
//! Tricorn          rx = x^2 - y^2,    ry = -2 x  y      (conj(z)^2)
//! Celtic           rx = |x^2 - y^2|,  ry =  2 x  y
//! Buffalo          rx = |x^2 - y^2|,  ry =  2|x||y|
//! Heart            rx = x^2 - y^2,    ry =  2|x| y
//! Perpendicular    rx = x^2 - y^2,    ry =  2 x |y|
//! ```

/// Which fractal map the solver iterates. Default [`Formula::PowerMandelbrot`]
/// is `z -> z^p + c` and is byte-for-byte the pre-Tier-1 behaviour.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Formula {
    /// `z -> z^p + c` (Mandelbrot / multibrot / complex power). The only
    /// holomorphic family, so the only one with the complex-power tier-B kernel
    /// and series approximation (SPEC 3.5); the abs-folds below are quadratic.
    #[default]
    PowerMandelbrot,
    /// `z -> (|Re z| + i|Im z|)^2 + c`.
    BurningShip,
    /// `z -> conj(z)^2 + c` (Mandelbar).
    Tricorn,
    /// `z -> (|x^2 - y^2| + i 2xy) + c`.
    Celtic,
    /// `z -> (|x^2 - y^2| + i 2|x||y|) + c`.
    Buffalo,
    /// `z -> (x^2 - y^2 + i 2|x|y) + c`.
    Heart,
    /// `z -> (x^2 - y^2 + i 2x|y|) + c`.
    Perpendicular,
    /// Phoenix (FORMULAS.md Tier 2): `z_{n+1} = z_n^2 + c + p*z_{n-1}`, the
    /// second-order recurrence of Ushiki. Holomorphic and degree 2, but it uses
    /// the *previous* iterate, so its reference orbit carries two terms and its
    /// perturbation delta is a coupled pair. The Phoenix complex constant `p`
    /// reuses the `p_re`/`p_im` uniform fields (which are otherwise the power of
    /// the `z^p` map -- unused here since Phoenix is fixed degree 2).
    Phoenix,
    /// Lacunary cubic (FORMULAS.md Tier 2): `z -> z^2 + k*z^3 + c` with the
    /// representative constant `k = POLY_K`. Holomorphic degree 3; the delta is a
    /// sum of binomials (the M6a integer-power binomial generalized to two terms).
    Polynomial,
    /// Nova / relaxed Newton (FORMULAS.md Tier 3): `z -> z - (z^3 - 1)/(3 z^2) + c`
    /// (p = 3, relaxation a = 1), started at `z_0 = 1`. A *rational* root-basin
    /// map: no escape radius -- the orbit converges to a `c`-shifted cube root of
    /// unity, and the pixel is coloured by which root plus a smooth convergence
    /// count (integer part = root, fractional part = squashed convergence, giving
    /// watercolour basins laced with fractal filaments). Direct tier only: it has
    /// no perturbation (tier-B) kernel, so [`Formula::has_deep_zoom`] is false.
    Nova,
    /// Magnet I (FORMULAS.md Tier 3): `z -> ((z^2 + c - 1)/(2 z + c - 2))^2`, from
    /// the Ising-model renormalization. Another *rational* convergence map (metallic
    /// organic bulbs): the orbit converges to a fixed point or escapes, coloured by
    /// the smooth count of whichever happens first. Direct tier only (no tier-B
    /// kernel), so [`Formula::has_deep_zoom`] is false.
    Magnet,
    /// Sine parameter plane (FORMULAS.md Tier 4): `z -> c*sin(z)`, started at the
    /// critical point `z_0 = pi/2` (where `sin'(z) = cos(z) = 0`). A *transcendental*
    /// map: the orbit is unbounded and there is no finite `|z| > R` escape radius --
    /// `sin` grows exponentially in the imaginary direction, so escape is detected on
    /// `|Im z| > R_im`. Direct tier ("gallery mode") only: no perturbation kernel and
    /// no deep-zoom claim (unbounded-orbit perturbation is out of scope), so
    /// [`Formula::has_deep_zoom`] is false.
    SinZ,
    /// Exponential map (FORMULAS.md Tier 4): `z -> c*exp(z)`, started at the
    /// asymptotic value `z_0 = 0`. *Transcendental*, like [`Formula::SinZ`]: the orbit
    /// is unbounded and escape is detected on `Re z > R_re` (`exp` blows up in the
    /// real direction). Direct tier ("gallery mode") only, so
    /// [`Formula::has_deep_zoom`] is false.
    ExpZ,
}

/// The fixed cubic coefficient of [`Formula::Polynomial`] (`z -> z^2 + k*z^3 + c`).
/// One representative value -- KISS, no general-polynomial DSL. Mirrored as a
/// literal in `shaders/solve.wgsl` (keep the two in sync).
pub const POLY_K: f64 = 1.0;

impl Formula {
    /// Stable discriminant uploaded to the GPU (`Uniforms.formula`). Must match
    /// the `u.formula` branch constants in `shaders/solve.wgsl`.
    pub fn id(self) -> u32 {
        match self {
            Formula::PowerMandelbrot => 0,
            Formula::BurningShip => 1,
            Formula::Tricorn => 2,
            Formula::Celtic => 3,
            Formula::Buffalo => 4,
            Formula::Heart => 5,
            Formula::Perpendicular => 6,
            Formula::Phoenix => 7,
            Formula::Polynomial => 8,
            Formula::Nova => 9,
            Formula::Magnet => 10,
            Formula::SinZ => 11,
            Formula::ExpZ => 12,
        }
    }

    /// Smooth-iteration-count base (the escape-map degree, SPEC 3.2). The power
    /// map colours with `Re(p)`; every other family is fixed degree: the abs-folds
    /// and Phoenix are degree 2, the lacunary cubic is degree 3 (its `z^3` term
    /// dominates past the bailout radius). The GPU kernels pass the same base to
    /// `smooth_mu`, so this keeps CPU oracle and GPU colouring consistent.
    pub fn smooth_base(self, p_re: f64) -> f64 {
        match self {
            Formula::PowerMandelbrot => p_re,
            Formula::Polynomial => 3.0,
            _ => 2.0,
        }
    }

    /// True for the power map `z -> z^p + c` (the only holomorphic family). The
    /// abs-folds gate off this: they keep `p = 2`, get no series approximation,
    /// and run the dedicated folded-quadratic kernels.
    pub fn is_power(self) -> bool {
        matches!(self, Formula::PowerMandelbrot)
    }

    /// Abs-fold flags `(fold_x, fold_y, abs_re, neg_im)` for the quadratic-class
    /// variants (unused for [`Formula::PowerMandelbrot`]). `fold_x`/`fold_y` apply
    /// `abs` to the real/imaginary input before squaring; `abs_re` wraps the real
    /// output in `abs`; `neg_im` negates the imaginary output (conjugation). The
    /// same decode is mirrored in `shaders/solve.wgsl`.
    pub fn flags(self) -> (bool, bool, bool, bool) {
        match self {
            Formula::PowerMandelbrot => (false, false, false, false),
            Formula::BurningShip => (true, true, false, false),
            Formula::Tricorn => (false, false, false, true),
            Formula::Celtic => (false, false, true, false),
            Formula::Buffalo => (true, true, true, false),
            Formula::Heart => (true, false, false, false),
            Formula::Perpendicular => (false, true, false, false),
            // Phoenix and the cubic are not abs-folds: they run dedicated kernels,
            // so their fold flags are all false (never read by the absquad kernel).
            Formula::Phoenix => (false, false, false, false),
            Formula::Polynomial => (false, false, false, false),
            // Tier 3 rational maps run dedicated direct kernels, not the abs fold.
            Formula::Nova => (false, false, false, false),
            Formula::Magnet => (false, false, false, false),
            // Tier 4 transcendental maps run dedicated direct kernels too.
            Formula::SinZ => (false, false, false, false),
            Formula::ExpZ => (false, false, false, false),
        }
    }

    /// True when the map has a deep-zoom (perturbation, tier B) GPU kernel. All
    /// Tier 1-3 maps do -- the Tier 3 rational maps (Nova, Magnet) gained
    /// oracle-validated convergence-perturbation kernels (solve_perturb_nova /
    /// solve_perturb_magnet). The Tier 4 transcendental maps (SinZ, ExpZ) remain
    /// direct-tier only -- they have no perturbation kernel, so callers must
    /// force them onto tier A at every zoom (rather than falling through to the
    /// abs-fold tier-B kernel, which would iterate the wrong map). See FORMULAS.md.
    pub fn has_deep_zoom(self) -> bool {
        !matches!(self, Formula::SinZ | Formula::ExpZ)
    }

    /// Display label for the UI / diagnostics.
    pub fn label(self) -> &'static str {
        match self {
            Formula::PowerMandelbrot => "Mandelbrot (z^p+c)",
            Formula::BurningShip => "Burning Ship",
            Formula::Tricorn => "Tricorn",
            Formula::Celtic => "Celtic",
            Formula::Buffalo => "Buffalo",
            Formula::Heart => "Heart",
            Formula::Perpendicular => "Perpendicular",
            Formula::Phoenix => "Phoenix",
            Formula::Polynomial => "Cubic (z^2+k z^3+c)",
            Formula::Nova => "Nova (Newton z^3)",
            Formula::Magnet => "Magnet I",
            Formula::SinZ => "Sine (c*sin z)",
            Formula::ExpZ => "Exponential (c*exp z)",
        }
    }

    /// All variants in id order, for UI enumeration.
    pub const ALL: [Formula; 13] = [
        Formula::PowerMandelbrot,
        Formula::BurningShip,
        Formula::Tricorn,
        Formula::Celtic,
        Formula::Buffalo,
        Formula::Heart,
        Formula::Perpendicular,
        Formula::Phoenix,
        Formula::Polynomial,
        Formula::Nova,
        Formula::Magnet,
        Formula::SinZ,
        Formula::ExpZ,
    ];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_power_mandelbrot() {
        // The default must stay the power map so existing views are unchanged.
        assert_eq!(Formula::default(), Formula::PowerMandelbrot);
        assert!(Formula::default().is_power());
        assert_eq!(Formula::default().id(), 0);
    }

    #[test]
    fn ids_are_unique_and_match_all_order() {
        // Ids must be the stable GPU discriminants and line up with ALL's order,
        // since the WGSL kernel branches on the numeric id.
        for (i, f) in Formula::ALL.iter().enumerate() {
            assert_eq!(f.id() as usize, i, "{f:?}");
        }
    }

    #[test]
    fn only_power_is_holomorphic() {
        // Exactly one variant is the holomorphic power map; the rest are abs-folds
        // that must decline series approximation and the complex-power kernel.
        let holo: Vec<_> = Formula::ALL.iter().filter(|f| f.is_power()).collect();
        assert_eq!(holo.len(), 1);
    }

    #[test]
    fn flags_match_named_abs_folds() {
        // Guards the fold decode the WGSL kernel duplicates: (fold_x,fold_y,abs_re,neg_im).
        assert_eq!(Formula::BurningShip.flags(), (true, true, false, false));
        assert_eq!(Formula::Tricorn.flags(), (false, false, false, true));
        assert_eq!(Formula::Celtic.flags(), (false, false, true, false));
        assert_eq!(Formula::Buffalo.flags(), (true, true, true, false));
        assert_eq!(Formula::Heart.flags(), (true, false, false, false));
        assert_eq!(Formula::Perpendicular.flags(), (false, true, false, false));
    }

    #[test]
    fn tier2_ids_and_bases() {
        // Tier 2 additions keep the id contract and pick the right colouring base:
        // Phoenix is degree 2, the lacunary cubic degree 3, and neither is the
        // holomorphic power map (so both decline SA / the complex-power kernel).
        assert_eq!(Formula::Phoenix.id(), 7);
        assert_eq!(Formula::Polynomial.id(), 8);
        assert!(!Formula::Phoenix.is_power());
        assert!(!Formula::Polynomial.is_power());
        assert_eq!(Formula::Phoenix.smooth_base(2.0), 2.0);
        assert_eq!(Formula::Polynomial.smooth_base(2.0), 3.0);
        // The power map still colours with Re(p).
        assert_eq!(Formula::PowerMandelbrot.smooth_base(3.0), 3.0);
    }

    #[test]
    fn tier3_rational_maps_are_deep_zoom_capable() {
        // Tier 3 keeps the id contract and now declares a deep-zoom kernel: the
        // rational maps gained oracle-validated convergence-perturbation paths
        // (solve_perturb_nova / solve_perturb_magnet), so callers deep-zoom them
        // like every Tier 1-2 map. Only the Tier 4 transcendental maps stay pinned.
        assert_eq!(Formula::Nova.id(), 9);
        assert_eq!(Formula::Magnet.id(), 10);
        assert!(!Formula::Nova.is_power());
        assert!(!Formula::Magnet.is_power());
        assert!(Formula::Nova.has_deep_zoom());
        assert!(Formula::Magnet.has_deep_zoom());
        for f in Formula::ALL {
            if !matches!(f, Formula::SinZ | Formula::ExpZ) {
                assert!(f.has_deep_zoom(), "{f:?} should keep its tier-B kernel");
            }
        }
    }

    #[test]
    fn tier4_transcendental_maps_are_direct_only() {
        // Tier 4 keeps the id contract and, like the Tier 3 rational maps, declares
        // NO deep-zoom kernel: transcendental orbits are unbounded with no |z|>R
        // escape radius, so callers pin them to tier A ("gallery mode"). They are
        // not the holomorphic power map and take dedicated direct kernels (no fold).
        assert_eq!(Formula::SinZ.id(), 11);
        assert_eq!(Formula::ExpZ.id(), 12);
        assert!(!Formula::SinZ.is_power());
        assert!(!Formula::ExpZ.is_power());
        assert!(!Formula::SinZ.has_deep_zoom());
        assert!(!Formula::ExpZ.has_deep_zoom());
        assert_eq!(Formula::SinZ.flags(), (false, false, false, false));
        assert_eq!(Formula::ExpZ.flags(), (false, false, false, false));
    }
}
