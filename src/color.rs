//! Palette model and LUT baking.
//!
//! Colours are interpolated in OKLab (perceptually uniform) rather than sRGB to
//! avoid muddy midtones (SPEC 6). Stops are authored in sRGB [0,1]; the baked
//! LUT is linear-RGB float, ready to sample in the colour pass. The surface is
//! sRGB, so the framebuffer performs the final encode.

/// A palette control point. `pos` in [0,1]; `srgb` components in [0,1].
#[derive(Clone, Copy, Debug)]
pub struct Stop {
    pub pos: f32,
    pub srgb: [f32; 3],
}

/// An ordered set of stops. `cyclic` wraps the last stop back to the first.
#[derive(Clone, Debug)]
pub struct Palette {
    pub stops: Vec<Stop>,
    pub cyclic: bool,
}

impl Palette {
    /// A default multi-hue cyclic palette (deep blue -> cyan -> amber -> white).
    pub fn default_cyclic() -> Self {
        Self {
            cyclic: true,
            stops: vec![
                Stop {
                    pos: 0.0,
                    srgb: [0.01, 0.03, 0.12],
                },
                Stop {
                    pos: 0.25,
                    srgb: [0.10, 0.40, 0.68],
                },
                Stop {
                    pos: 0.5,
                    srgb: [0.30, 0.80, 0.85],
                },
                Stop {
                    pos: 0.7,
                    srgb: [0.98, 0.75, 0.28],
                },
                Stop {
                    pos: 0.87,
                    srgb: [0.85, 0.25, 0.15],
                },
                Stop {
                    pos: 1.0,
                    srgb: [0.01, 0.03, 0.12],
                },
            ],
        }
    }

    /// A warm ember ramp (black -> deep red -> orange -> yellow -> white).
    /// Non-cyclic; reads as heat rising out of the interior.
    pub fn ember() -> Self {
        Self {
            cyclic: false,
            stops: vec![
                Stop {
                    pos: 0.0,
                    srgb: [0.02, 0.01, 0.02],
                },
                Stop {
                    pos: 0.35,
                    srgb: [0.55, 0.08, 0.05],
                },
                Stop {
                    pos: 0.65,
                    srgb: [0.95, 0.45, 0.10],
                },
                Stop {
                    pos: 0.85,
                    srgb: [0.99, 0.85, 0.35],
                },
                Stop {
                    pos: 1.0,
                    srgb: [1.0, 1.0, 0.96],
                },
            ],
        }
    }

    /// A cool ice ramp (near-black -> teal -> sky -> white). Non-cyclic.
    pub fn ice() -> Self {
        Self {
            cyclic: false,
            stops: vec![
                Stop {
                    pos: 0.0,
                    srgb: [0.01, 0.02, 0.05],
                },
                Stop {
                    pos: 0.4,
                    srgb: [0.06, 0.35, 0.45],
                },
                Stop {
                    pos: 0.72,
                    srgb: [0.35, 0.72, 0.88],
                },
                Stop {
                    pos: 1.0,
                    srgb: [0.95, 0.99, 1.0],
                },
            ],
        }
    }

    /// A cyclic twilight wheel (violet -> magenta -> cream -> teal -> violet),
    /// wrapping cleanly so colour cycling has no seam.
    pub fn twilight() -> Self {
        Self {
            cyclic: true,
            stops: vec![
                Stop {
                    pos: 0.0,
                    srgb: [0.18, 0.10, 0.32],
                },
                Stop {
                    pos: 0.25,
                    srgb: [0.62, 0.20, 0.55],
                },
                Stop {
                    pos: 0.5,
                    srgb: [0.98, 0.88, 0.72],
                },
                Stop {
                    pos: 0.75,
                    srgb: [0.20, 0.55, 0.60],
                },
                Stop {
                    pos: 1.0,
                    srgb: [0.18, 0.10, 0.32],
                },
            ],
        }
    }

    /// A perceptual full-hue-wheel cyclic map at near-constant lightness, in the
    /// spirit of Peter Kovesi's cyclic colormaps (CET-C) and Karpov's "perfect
    /// colormap" survey: the hue sweeps a full turn in OKLCh so iso-iteration
    /// bands read as evenly spaced colour, with no lightness gradient to bias the
    /// eye. Stops are generated in OKLCh and converted to gamut-clamped sRGB; the
    /// last stop repeats hue 0 so the wheel joins seamlessly.
    pub fn spectrum() -> Self {
        const N: usize = 12;
        let stops = (0..=N)
            .map(|i| {
                let t = i as f32 / N as f32;
                Stop {
                    pos: t,
                    srgb: oklch_srgb(0.70, 0.115, t * 360.0),
                }
            })
            .collect();
        Self {
            cyclic: true,
            stops,
        }
    }

    /// A cyclic warm ramp descended from the matplotlib magma/inferno lineage
    /// (Smith & van der Walt): near-black indigo climbs through purple, crimson,
    /// and orange to a bright amber peak, then falls back through crimson to the
    /// same near-black -- so it cycles like heat pulsing without a seam.
    pub fn inferno() -> Self {
        Self {
            cyclic: true,
            stops: vec![
                Stop {
                    pos: 0.0,
                    srgb: [0.02, 0.01, 0.05],
                },
                Stop {
                    pos: 0.18,
                    srgb: [0.28, 0.05, 0.32],
                },
                Stop {
                    pos: 0.38,
                    srgb: [0.68, 0.12, 0.28],
                },
                Stop {
                    pos: 0.55,
                    srgb: [0.94, 0.42, 0.13],
                },
                Stop {
                    pos: 0.72,
                    srgb: [0.99, 0.82, 0.36],
                },
                Stop {
                    pos: 0.87,
                    srgb: [0.55, 0.14, 0.26],
                },
                Stop {
                    pos: 1.0,
                    srgb: [0.02, 0.01, 0.05],
                },
            ],
        }
    }

    /// A cool aurora cyclic map: deep teal to green-cyan to bright aqua, arcing
    /// through orchid and deep violet back to teal. A cool teal<->magenta hue
    /// path (dataviz guidance: perceptual, no muddy midtones) that reads like a
    /// polar aurora and wraps cleanly for cycling.
    pub fn neon() -> Self {
        Self {
            cyclic: true,
            stops: vec![
                Stop {
                    pos: 0.0,
                    srgb: [0.03, 0.12, 0.15],
                },
                Stop {
                    pos: 0.2,
                    srgb: [0.05, 0.45, 0.45],
                },
                Stop {
                    pos: 0.4,
                    srgb: [0.16, 0.75, 0.55],
                },
                Stop {
                    pos: 0.55,
                    srgb: [0.55, 0.88, 0.82],
                },
                Stop {
                    pos: 0.72,
                    srgb: [0.78, 0.42, 0.82],
                },
                Stop {
                    pos: 0.88,
                    srgb: [0.34, 0.16, 0.44],
                },
                Stop {
                    pos: 1.0,
                    srgb: [0.03, 0.12, 0.15],
                },
            ],
        }
    }

    /// A cosmic gold-and-deep-blue cyclic map (a diverging pairing in the Moreland
    /// tradition, closed into a loop): deep navy rises through royal blue and
    /// periwinkle to pale gold and gold, then settles through deep amber back to
    /// navy. Complementary warm/cool anchors give strong band separation.
    pub fn cosmic() -> Self {
        Self {
            cyclic: true,
            stops: vec![
                Stop {
                    pos: 0.0,
                    srgb: [0.02, 0.03, 0.12],
                },
                Stop {
                    pos: 0.22,
                    srgb: [0.10, 0.20, 0.50],
                },
                Stop {
                    pos: 0.42,
                    srgb: [0.38, 0.48, 0.78],
                },
                Stop {
                    pos: 0.56,
                    srgb: [0.86, 0.78, 0.58],
                },
                Stop {
                    pos: 0.7,
                    srgb: [0.96, 0.70, 0.22],
                },
                Stop {
                    pos: 0.86,
                    srgb: [0.42, 0.18, 0.14],
                },
                Stop {
                    pos: 1.0,
                    srgb: [0.02, 0.03, 0.12],
                },
            ],
        }
    }

    /// A near-monochrome cyclic "contour" map: dark slate ramps up through greys
    /// to a narrow bright cyan-white band at the midpoint, then mirrors back down
    /// to dark slate. The symmetric bright spike marks iso-iteration contours
    /// crisply while the map cycles seamlessly.
    pub fn contour() -> Self {
        Self {
            cyclic: true,
            stops: vec![
                Stop {
                    pos: 0.0,
                    srgb: [0.04, 0.05, 0.08],
                },
                Stop {
                    pos: 0.3,
                    srgb: [0.20, 0.24, 0.30],
                },
                Stop {
                    pos: 0.46,
                    srgb: [0.55, 0.62, 0.70],
                },
                Stop {
                    pos: 0.5,
                    srgb: [0.93, 0.97, 1.0],
                },
                Stop {
                    pos: 0.54,
                    srgb: [0.55, 0.62, 0.70],
                },
                Stop {
                    pos: 0.7,
                    srgb: [0.20, 0.24, 0.30],
                },
                Stop {
                    pos: 1.0,
                    srgb: [0.04, 0.05, 0.08],
                },
            ],
        }
    }

    /// Sekino's ColorUp scheme (sekinoworld.com/fractal/coloring.htm):
    /// darkred -> amber with power easing, colour fraction t = s^q. Power 4
    /// per the site's Figure 8, which hugs C1 and sweeps late into C2.
    pub fn sekino_up() -> Self {
        Self {
            cyclic: false,
            stops: sekino_segment(SEKINO_DARKRED, SEKINO_AMBER, 4.0, 0.0, 1.0, true, 16),
        }
    }

    /// Sekino's ColorDn scheme: the mirrored ramp, t = (1-s)^q. Starts at
    /// amber and settles into darkred with the same late sweep reversed.
    pub fn sekino_dn() -> Self {
        Self {
            cyclic: false,
            stops: sekino_segment(SEKINO_AMBER, SEKINO_DARKRED, 4.0, 0.0, 1.0, false, 16),
        }
    }

    /// Sekino's ColorWave scheme: one triangular wave, ColorUp then ColorDn
    /// (darkred -> amber -> darkred), power 1.8 per the site's Figure 10.
    /// His `freq` parameter is the palette repeat count, which this renderer
    /// already expresses through `color_density`.
    pub fn sekino_wave() -> Self {
        let q = 1.8;
        let mut stops = sekino_segment(SEKINO_DARKRED, SEKINO_AMBER, q, 0.0, 0.5, true, 8);
        let down = sekino_segment(SEKINO_AMBER, SEKINO_DARKRED, q, 0.5, 1.0, false, 8);
        stops.extend(down.into_iter().skip(1));
        Self {
            cyclic: true,
            stops,
        }
    }

    /// Sekino's ColorWave6 scheme: a closed loop through six colours,
    /// alternating ColorUp and ColorDn easing per segment (his documented
    /// example: darkerred, altred, altpurple, sky, tea, amber with power 1).
    pub fn sekino_wave6() -> Self {
        let colors = [
            SEKINO_DARKERRED,
            SEKINO_ALTRED,
            SEKINO_ALTPURPLE,
            SEKINO_SKY,
            SEKINO_TEA,
            SEKINO_AMBER,
        ];
        let q = 1.0;
        let mut stops: Vec<Stop> = Vec::new();
        for k in 0..6 {
            let a = colors[k];
            let b = colors[(k + 1) % 6];
            let p0 = k as f32 / 6.0;
            let p1 = (k + 1) as f32 / 6.0;
            let seg = sekino_segment(a, b, q, p0, p1, k % 2 == 0, 8);
            stops.extend(seg.into_iter().skip(if k == 0 { 0 } else { 1 }));
        }
        Self {
            cyclic: true,
            stops,
        }
    }

    /// Sekino's black-white divergence scheme: even divergence index black,
    /// odd white. Two hard-edged bands; the fract() wrap in the shade pass
    /// supplies the white -> black jump, and shipping density 0.5 gives one
    /// palette period per two iterations, i.e. parity alternation.
    pub fn sekino_bw() -> Self {
        Self::hard_bands([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    }

    /// Sekino's red-blue convergence scheme: alternating red and blue bands,
    /// as used for interiors where the orbit converges. Same banding shape as
    /// [`Palette::sekino_bw`].
    pub fn sekino_rb() -> Self {
        Self::hard_bands([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    }

    /// Two equal bands of `a` then `b` with a near-instant transition at the
    /// midpoint (one LUT texel wide at the baked resolution).
    fn hard_bands(a: [f32; 3], b: [f32; 3]) -> Self {
        Self {
            cyclic: false,
            stops: vec![
                Stop { pos: 0.0, srgb: a },
                Stop {
                    pos: 0.4995,
                    srgb: a,
                },
                Stop {
                    pos: 0.5005,
                    srgb: b,
                },
                Stop { pos: 1.0, srgb: b },
            ],
        }
    }

    /// The shipped default palettes as `(name, palette, density)` tuples,
    /// offered in the editor's load dropdown. Colours are authored for OKLab
    /// interpolation (dataviz guidance, SPEC 6): even luminance progression,
    /// no muddy midtones.
    pub fn builtins() -> Vec<(&'static str, Palette, f32)> {
        vec![
            ("Aurora", Palette::default_cyclic(), 0.03),
            ("Ember", Palette::ember(), 0.03),
            ("Ice", Palette::ice(), 0.03),
            ("Twilight", Palette::twilight(), 0.03),
            ("Spectrum", Palette::spectrum(), 0.03),
            ("Inferno", Palette::inferno(), 0.03),
            ("Neon", Palette::neon(), 0.03),
            ("Cosmic", Palette::cosmic(), 0.03),
            ("Contour", Palette::contour(), 0.03),
            ("Sekino BW", Palette::sekino_bw(), 0.5),
            ("Sekino RB", Palette::sekino_rb(), 0.5),
            ("Sekino Up", Palette::sekino_up(), 0.03),
            ("Sekino Dn", Palette::sekino_dn(), 0.03),
            ("Sekino Wave", Palette::sekino_wave(), 0.03),
            ("Sekino Wave6", Palette::sekino_wave6(), 0.03),
        ]
    }

    /// Bake to `n` linear-RGBA entries by interpolating in OKLab.
    pub fn bake_lut(&self, n: usize) -> Vec<[f32; 4]> {
        assert!(n >= 2, "LUT needs at least 2 entries");
        assert!(self.stops.len() >= 2, "palette needs at least 2 stops");
        // Precompute OKLab for each stop.
        let lab: Vec<[f32; 3]> = self
            .stops
            .iter()
            .map(|s| linear_to_oklab(srgb_to_linear(s.srgb)))
            .collect();

        (0..n)
            .map(|i| {
                let t = i as f32 / (n - 1) as f32;
                let l = self.sample_oklab(t, &lab);
                let lin = oklab_to_linear(l);
                [lin[0], lin[1], lin[2], 1.0]
            })
            .collect()
    }

    /// Interpolate OKLab at position `t` in [0,1] between the bracketing stops.
    fn sample_oklab(&self, t: f32, lab: &[[f32; 3]]) -> [f32; 3] {
        let stops = &self.stops;
        if t <= stops[0].pos {
            return lab[0];
        }
        if t >= stops[stops.len() - 1].pos {
            return lab[lab.len() - 1];
        }
        // Find bracketing pair.
        let mut hi = 1;
        while hi < stops.len() && stops[hi].pos < t {
            hi += 1;
        }
        let lo = hi - 1;
        let span = (stops[hi].pos - stops[lo].pos).max(1e-6);
        let f = (t - stops[lo].pos) / span;
        lerp3(lab[lo], lab[hi], f)
    }
}

// Sekino's named colours (sekinoworld.com/fractal/coloring.htm), authored as
// 0-255 display RGB on the site. darkerred, sky, and tea appear in his
// ColorWave6 example without RGB definitions; these are conventional values
// chosen to match the names (darker-than-darkred, sky blue, tea green).
const SEKINO_DARKRED: [f32; 3] = [170.0 / 255.0, 0.0, 0.0];
const SEKINO_AMBER: [f32; 3] = [255.0 / 255.0, 225.0 / 255.0, 140.0 / 255.0];
const SEKINO_ALTRED: [f32; 3] = [255.0 / 255.0, 50.0 / 255.0, 50.0 / 255.0];
const SEKINO_ALTPURPLE: [f32; 3] = [200.0 / 255.0, 0.0, 220.0 / 255.0];
const SEKINO_DARKERRED: [f32; 3] = [110.0 / 255.0, 0.0, 0.0];
const SEKINO_SKY: [f32; 3] = [135.0 / 255.0, 206.0 / 255.0, 235.0 / 255.0];
const SEKINO_TEA: [f32; 3] = [208.0 / 255.0, 240.0 / 255.0, 192.0 / 255.0];

/// Sample one Sekino power-eased segment from colour `a` to `b` over palette
/// positions [p0, p1] as `n + 1` stops. `up` selects ColorUp easing (colour
/// fraction s^q) versus ColorDn (1 - (1-s)^q). Sekino interpolates in display
/// RGB, so stop colours are lerped in sRGB; the dense sampling keeps the
/// pipeline's OKLab stop-to-stop interpolation faithful to his curves.
fn sekino_segment(
    a: [f32; 3],
    b: [f32; 3],
    q: f32,
    p0: f32,
    p1: f32,
    up: bool,
    n: u32,
) -> Vec<Stop> {
    (0..=n)
        .map(|i| {
            let s = i as f32 / n as f32;
            let f = if up {
                s.powf(q)
            } else {
                1.0 - (1.0 - s).powf(q)
            };
            Stop {
                pos: p0 + (p1 - p0) * s,
                srgb: lerp3(a, b, f),
            }
        })
        .collect()
}

/// Author an sRGB stop from OKLCh (lightness, chroma, hue in degrees) by going
/// OKLab -> linear -> sRGB and clamping to the [0,1] gamut. Used to generate
/// perceptually-uniform cyclic hue wheels (Kovesi/Karpov) that would be tedious
/// and error-prone to hand-pick in sRGB.
fn oklch_srgb(l: f32, c: f32, hue_deg: f32) -> [f32; 3] {
    let h = hue_deg.to_radians();
    let lab = [l, c * h.cos(), c * h.sin()];
    let srgb = linear_to_srgb(oklab_to_linear(lab));
    [
        srgb[0].clamp(0.0, 1.0),
        srgb[1].clamp(0.0, 1.0),
        srgb[2].clamp(0.0, 1.0),
    ]
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// sRGB (gamma) -> linear RGB, per component.
pub fn srgb_to_linear(c: [f32; 3]) -> [f32; 3] {
    let f = |u: f32| {
        if u <= 0.04045 {
            u / 12.92
        } else {
            ((u + 0.055) / 1.055).powf(2.4)
        }
    };
    [f(c[0]), f(c[1]), f(c[2])]
}

/// Linear RGB -> sRGB (gamma), per component.
pub fn linear_to_srgb(c: [f32; 3]) -> [f32; 3] {
    let f = |u: f32| {
        if u <= 0.0031308 {
            12.92 * u
        } else {
            1.055 * u.powf(1.0 / 2.4) - 0.055
        }
    };
    [f(c[0]), f(c[1]), f(c[2])]
}

/// Linear RGB -> OKLab (Bjorn Ottosson's transform).
pub fn linear_to_oklab(c: [f32; 3]) -> [f32; 3] {
    let l = 0.4122214708 * c[0] + 0.5363325363 * c[1] + 0.0514459929 * c[2];
    let m = 0.2119034982 * c[0] + 0.6806995451 * c[1] + 0.1073969566 * c[2];
    let s = 0.0883024619 * c[0] + 0.2817188376 * c[1] + 0.6299787005 * c[2];
    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();
    [
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ]
}

/// OKLab -> linear RGB.
pub fn oklab_to_linear(lab: [f32; 3]) -> [f32; 3] {
    let l_ = lab[0] + 0.3963377774 * lab[1] + 0.2158037573 * lab[2];
    let m_ = lab[0] - 0.1055613458 * lab[1] - 0.0638541728 * lab[2];
    let s_ = lab[0] - 0.0894841775 * lab[1] - 1.2914855480 * lab[2];
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn srgb_linear_roundtrip() {
        for &u in &[0.0f32, 0.04, 0.2, 0.5, 0.8, 1.0] {
            let back = linear_to_srgb(srgb_to_linear([u, u, u]))[0];
            assert!(close(back, u, 1e-5), "{u} -> {back}");
        }
    }

    #[test]
    fn oklab_linear_roundtrip() {
        let samples = [
            [0.1, 0.2, 0.3],
            [0.8, 0.4, 0.05],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
        ];
        for c in samples {
            let back = oklab_to_linear(linear_to_oklab(c));
            for k in 0..3 {
                assert!(close(back[k], c[k], 1e-4), "{c:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn oklab_white_has_zero_chroma() {
        let lab = linear_to_oklab([1.0, 1.0, 1.0]);
        assert!(
            close(lab[1], 0.0, 1e-3) && close(lab[2], 0.0, 1e-3),
            "{lab:?}"
        );
    }

    #[test]
    fn bake_lut_endpoints_match_stops() {
        let pal = Palette {
            cyclic: false,
            stops: vec![
                Stop {
                    pos: 0.0,
                    srgb: [0.0, 0.0, 0.0],
                },
                Stop {
                    pos: 1.0,
                    srgb: [1.0, 1.0, 1.0],
                },
            ],
        };
        let lut = pal.bake_lut(256);
        assert_eq!(lut.len(), 256);
        // First entry ~ black, last ~ white (in linear space).
        assert!(close(lut[0][0], 0.0, 1e-3));
        assert!(close(lut[255][0], 1.0, 1e-3));
        // Monotonic increasing luminance for a black->white ramp.
        assert!(lut[128][0] > lut[10][0]);
    }

    #[test]
    fn bake_lut_is_smooth_no_nans() {
        let lut = Palette::default_cyclic().bake_lut(1024);
        for e in &lut {
            for k in 0..4 {
                assert!(e[k].is_finite(), "non-finite LUT entry {e:?}");
            }
        }
    }

    #[test]
    fn builtins_expose_new_cyclic_palettes() {
        let names: Vec<&str> = Palette::builtins().iter().map(|(n, _, _)| *n).collect();
        for expected in ["Spectrum", "Inferno", "Neon", "Cosmic", "Contour"] {
            assert!(
                names.contains(&expected),
                "builtins() must list {expected}; got {names:?}"
            );
        }
    }

    #[test]
    fn cyclic_builtins_join_seamlessly() {
        for (name, pal, _) in Palette::builtins() {
            if !pal.cyclic {
                continue;
            }
            let first = pal.stops.first().expect("stops");
            let last = pal.stops.last().expect("stops");
            let a = linear_to_oklab(srgb_to_linear(first.srgb));
            let b = linear_to_oklab(srgb_to_linear(last.srgb));
            for k in 0..3 {
                assert!(
                    close(a[k], b[k], 1e-3),
                    "{name}: cyclic seam, endpoint OKLab differs at {k}: {a:?} vs {b:?}"
                );
            }
        }
    }

    const DARKRED: [f32; 3] = [170.0 / 255.0, 0.0, 0.0];
    const AMBER: [f32; 3] = [1.0, 225.0 / 255.0, 140.0 / 255.0];

    fn close3(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
        (0..3).all(|k| close(a[k], b[k], eps))
    }

    #[test]
    fn builtins_expose_sekino_schemes() {
        let names: Vec<&str> = Palette::builtins().iter().map(|(n, _, _)| *n).collect();
        for expected in [
            "Sekino BW",
            "Sekino RB",
            "Sekino Up",
            "Sekino Dn",
            "Sekino Wave",
            "Sekino Wave6",
        ] {
            assert!(
                names.contains(&expected),
                "builtins() must list {expected}; got {names:?}"
            );
        }
    }

    #[test]
    fn sekino_up_follows_power_curve() {
        let pal = Palette::sekino_up();
        let first = pal.stops.first().unwrap();
        let last = pal.stops.last().unwrap();
        assert!(close3(first.srgb, DARKRED, 1e-4), "{:?}", first.srgb);
        assert!(close3(last.srgb, AMBER, 1e-4), "{:?}", last.srgb);
        // ColorUp with power q: colour fraction at s is s^q, so the midpoint
        // stop must sit at lerp(C1, C2, 0.5^4), not the halfway colour.
        let mid = pal
            .stops
            .iter()
            .find(|s| close(s.pos, 0.5, 1e-4))
            .expect("stop at pos 0.5");
        let want = lerp3(DARKRED, AMBER, 0.5f32.powf(4.0));
        assert!(close3(mid.srgb, want, 1e-4), "{:?} vs {want:?}", mid.srgb);
    }

    #[test]
    fn sekino_dn_reverses_ramp() {
        let pal = Palette::sekino_dn();
        let first = pal.stops.first().unwrap();
        let last = pal.stops.last().unwrap();
        assert!(close3(first.srgb, AMBER, 1e-4), "{:?}", first.srgb);
        assert!(close3(last.srgb, DARKRED, 1e-4), "{:?}", last.srgb);
    }

    #[test]
    fn sekino_wave_peaks_at_midpoint_and_is_symmetric() {
        let pal = Palette::sekino_wave();
        assert!(pal.cyclic);
        assert!(close3(pal.stops.first().unwrap().srgb, DARKRED, 1e-4));
        assert!(close3(pal.stops.last().unwrap().srgb, DARKRED, 1e-4));
        let peak = pal
            .stops
            .iter()
            .find(|s| close(s.pos, 0.5, 1e-4))
            .expect("stop at pos 0.5");
        assert!(close3(peak.srgb, AMBER, 1e-4), "{:?}", peak.srgb);
        // Triangular wave: the down half mirrors the up half.
        for s in &pal.stops {
            if s.pos > 0.5 + 1e-4 {
                break;
            }
            let mirror = pal
                .stops
                .iter()
                .find(|m| close(m.pos, 1.0 - s.pos, 1e-4))
                .expect("mirrored stop");
            assert!(
                close3(s.srgb, mirror.srgb, 1e-4),
                "pos {}: {:?} vs {:?}",
                s.pos,
                s.srgb,
                mirror.srgb
            );
        }
    }

    #[test]
    fn sekino_wave6_visits_six_colors_and_closes() {
        let pal = Palette::sekino_wave6();
        assert!(pal.cyclic);
        // The six anchor colours sit at pos k/6 and the loop closes on C1.
        let anchors: Vec<[f32; 3]> = (0..=6)
            .map(|k| {
                pal.stops
                    .iter()
                    .find(|s| close(s.pos, k as f32 / 6.0, 1e-4))
                    .unwrap_or_else(|| panic!("stop at pos {k}/6"))
                    .srgb
            })
            .collect();
        assert!(close3(anchors[0], anchors[6], 1e-4), "loop must close");
        // All six anchors are distinct colours.
        for a in 0..6 {
            for b in (a + 1)..6 {
                assert!(
                    !close3(anchors[a], anchors[b], 1e-3),
                    "anchors {a} and {b} coincide: {:?}",
                    anchors[a]
                );
            }
        }
    }

    #[test]
    fn sekino_bw_alternates_black_white() {
        let (pal, density) = (Palette::sekino_bw(), 0.5);
        let lut = pal.bake_lut(1024);
        // Band centres: first half black, second half white (linear RGB).
        assert!(close3(
            [lut[256][0], lut[256][1], lut[256][2]],
            [0.0; 3],
            1e-3
        ));
        assert!(close3(
            [lut[768][0], lut[768][1], lut[768][2]],
            [1.0; 3],
            1e-3
        ));
        // Parity alternation needs one palette period per 2 iterations.
        assert!(close(density, 0.5, 1e-6));
    }

    #[test]
    fn sekino_rb_alternates_red_blue() {
        let lut = Palette::sekino_rb().bake_lut(1024);
        let red = srgb_to_linear([1.0, 0.0, 0.0]);
        let blue = srgb_to_linear([0.0, 0.0, 1.0]);
        assert!(close3([lut[256][0], lut[256][1], lut[256][2]], red, 1e-3));
        assert!(close3([lut[768][0], lut[768][1], lut[768][2]], blue, 1e-3));
    }

    #[test]
    fn sekino_parity_builtins_ship_density_half() {
        for (name, _, density) in Palette::builtins() {
            if name == "Sekino BW" || name == "Sekino RB" {
                assert!(close(density, 0.5, 1e-6), "{name}: density {density}");
            }
        }
    }

    #[test]
    fn all_builtins_bake_without_nan() {
        for (name, pal, density) in Palette::builtins() {
            assert!(pal.stops.len() >= 2, "{name} has < 2 stops");
            assert!(density > 0.0, "{name} has non-positive density");
            let lut = pal.bake_lut(512);
            for e in &lut {
                for k in 0..4 {
                    assert!(e[k].is_finite(), "{name}: non-finite LUT entry {e:?}");
                }
            }
        }
    }
}
