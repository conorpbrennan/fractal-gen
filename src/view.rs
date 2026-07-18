//! View state: the mapping between screen pixels and the complex plane.
//!
//! The view centre is held in **high precision** (`HpComplex`, SPEC 3.3): past
//! ~1e13 an `f64` centre can no longer even name the coordinate. Its working
//! precision **tracks the zoom depth** (M4): a 1e300 view needs ~1000 bits to
//! name its centre, while a shallow view needs only the guard band. `scale` is
//! held as [`FloatExp`] (SPEC 3.6): an `f64` scale underflows to zero past
//! ~1e300 zoom, killing every pixel's `dc`; the floatexp exponent keeps it alive
//! to any depth. Every centre mutation is a floatexp-scaled offset added to the
//! HP centre, so the centre only accumulates - no high-precision multiply.
//!
//! Tier A downcasts the centre to `f32` for the shader. Deep tiers keep the HP
//! centre for the reference orbit and pass per-pixel `dc` relative to it.

use crate::reference::{prec_bits, FloatExp, HpComplex};

/// Scale (plane units per pixel) of the default framing; the zoom reference.
const DEFAULT_SCALE: f64 = 3.5 / 1280.0;

/// Minimum working precision (bits) for the view centre. Precision otherwise
/// tracks zoom depth via [`prec_bits`] (M4); this floor keeps a comfortable
/// ~38-digit margin at shallow zoom, where `prec_bits` would drop to its
/// 64-bit guard band.
pub const CENTER_PREC_MIN: usize = 128;

/// Zoom depth (`log10`) for a floatexp `scale`, finite at any depth (a plain
/// `f64` ratio would be `inf`/`NaN` once `scale` underflows to zero).
fn zoom_for_scale(scale: &FloatExp) -> f64 {
    DEFAULT_SCALE.log10() - scale.log10()
}

/// Working precision (bits) for a centre viewed at the given `scale`: enough to
/// name a coordinate at that zoom depth, floored at [`CENTER_PREC_MIN`].
fn prec_for_scale(scale: &FloatExp) -> usize {
    (prec_bits(zoom_for_scale(scale)) as usize).max(CENTER_PREC_MIN)
}

/// A point in the complex plane (plain `f64`; used for pixel-map results).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
}

/// Screen size in physical pixels.
#[derive(Clone, Copy, Debug)]
pub struct Resolution {
    pub w: f32,
    pub h: f32,
}

/// The current view into the plane.
#[derive(Clone, Debug)]
pub struct ViewState {
    /// Complex coordinate at the exact center of the viewport (high precision).
    pub center: HpComplex,
    /// Complex-plane units per pixel (isotropic; same for x and y). Held as
    /// [`FloatExp`] so it does not underflow to zero past ~1e300 zoom (SPEC 3.6),
    /// where a plain `f64` scale would collapse and kill every pixel's `dc`.
    pub scale: FloatExp,
}

impl Default for ViewState {
    fn default() -> Self {
        // Frame the classic Mandelbrot set: re in ~[-2.5, 1.0].
        Self::at(-0.5, 0.0, DEFAULT_SCALE)
    }
}

impl ViewState {
    /// Construct from `f64` centre parts and an `f64` scale. The centre's working
    /// precision is chosen from the zoom depth (see [`prec_for_scale`]).
    pub fn at(center_re: f64, center_im: f64, scale: f64) -> Self {
        Self::at_scale(center_re, center_im, FloatExp::from_f64(scale))
    }

    /// Construct with a floatexp scale (for framing views past the `f64` scale
    /// underflow, ~1e300 zoom, where [`ViewState::at`]'s `f64` scale is zero).
    pub fn at_scale(center_re: f64, center_im: f64, scale: FloatExp) -> Self {
        Self {
            center: HpComplex::from_f64_parts(center_re, center_im, prec_for_scale(&scale)),
            scale,
        }
    }

    /// Construct framed at `zoom_log10` decades past the default view. Frames
    /// deep views (including past ~1e300) that an `f64` scale cannot represent.
    pub fn at_zoom(center_re: f64, center_im: f64, zoom_log10: f64) -> Self {
        Self::at_scale(
            center_re,
            center_im,
            FloatExp::from_default_zoom(DEFAULT_SCALE, zoom_log10),
        )
    }

    /// Multiply the scale by `factor` (>1 zooms out, <1 zooms in) about the
    /// screen centre, then re-derive precision. Used for keyboard/centered zoom.
    pub fn zoom_scale(&mut self, factor: f64) {
        self.scale = self.scale.mul_f64(factor);
        self.update_prec();
    }

    /// Re-derive the centre's working precision from the current zoom. Called
    /// after any scale change so a deepening view gains the digits it needs.
    fn update_prec(&mut self) {
        self.center.set_prec(prec_for_scale(&self.scale));
    }

    /// The centre downcast to `f64` (shallow display / tier-A upload).
    pub fn center_f64(&self) -> Complex {
        let (re, im) = self.center.to_f64_parts();
        Complex::new(re, im)
    }

    /// Complex coordinate under the given pixel. Pixel origin is top-left;
    /// screen-y increases downward, imaginary axis increases upward (flip).
    /// Uses the `f64` centre downcast, so it is only exact at shallow zoom; deep
    /// tiers work in `dc` relative to the centre instead.
    pub fn complex_at(&self, px: f64, py: f64, res: Resolution) -> Complex {
        let c = self.center_f64();
        let ox = px - 0.5 * res.w as f64;
        let oy = py - 0.5 * res.h as f64;
        let scale = self.scale.to_f64();
        Complex::new(c.re + ox * scale, c.im - oy * scale)
    }

    /// Zoom by `factor` (<1 zooms in, >1 zooms out) while keeping the complex
    /// point currently under the cursor fixed on screen. The centre moves by
    /// `off * (scale_old - scale_new)`, a small `f64` delta added at full
    /// precision so deep digits survive.
    pub fn zoom_at(&mut self, cursor_px: f64, cursor_py: f64, res: Resolution, factor: f64) {
        let ox = cursor_px - 0.5 * res.w as f64;
        let oy = cursor_py - 0.5 * res.h as f64;
        // The centre moves by off * (scale_old - scale_new) = off * scale_old *
        // (1 - factor). Applied as a floatexp-scaled offset so it survives past
        // the f64 scale underflow (deep zoom keeps the cursor point fixed).
        let delta = self.scale.mul_f64(1.0 - factor);
        self.center.add_scaled(ox, -oy, &delta);
        self.scale = self.scale.mul_f64(factor);
        self.update_prec();
    }

    /// Pan by a pixel delta (mouse drag), keeping the grabbed point under the
    /// cursor. `dpx`/`dpy` are the cursor's pixel movement.
    pub fn pan_pixels(&mut self, dpx: f64, dpy: f64) {
        self.center.add_scaled(-dpx, dpy, &self.scale);
    }

    /// Approximate zoom depth relative to the default framing, as a power of 10.
    pub fn zoom_log10(&self) -> f64 {
        zoom_for_scale(&self.scale)
    }

    /// Zoom so the aspect-locked rectangle spanned by a drag from `anchor` to
    /// `cursor` (screen pixels) fills the viewport. Returns `false` (no change)
    /// for a degenerate drag. The rectangle is first constrained to the screen
    /// aspect ratio (see [`aspect_locked_rect`]) so the zoom stays isotropic.
    pub fn zoom_to_screen_rect(
        &mut self,
        anchor: (f64, f64),
        cursor: (f64, f64),
        res: Resolution,
    ) -> bool {
        let Some((min, max)) = aspect_locked_rect(anchor, cursor, res) else {
            return false;
        };
        let center_px = (0.5 * (min.0 + max.0), 0.5 * (min.1 + max.1));
        let box_w = max.0 - min.0;
        // Recenter (using the current scale), then rescale to the box.
        let cox = center_px.0 - 0.5 * res.w as f64;
        let coy = center_px.1 - 0.5 * res.h as f64;
        self.center.add_scaled(cox, -coy, &self.scale);
        self.scale = self.scale.mul_f64(box_w / res.w as f64);
        self.update_prec();
        true
    }
}

/// Constrain the drag rectangle from `anchor` to `cursor` (screen pixels) to
/// the screen's aspect ratio `res.w/res.h`, enlarging the shorter axis so the
/// box encloses the cursor. Returns the `(min, max)` corners, or `None` when
/// the drag has zero extent on either axis.
pub fn aspect_locked_rect(
    anchor: (f64, f64),
    cursor: (f64, f64),
    res: Resolution,
) -> Option<((f64, f64), (f64, f64))> {
    let dx = cursor.0 - anchor.0;
    let dy = cursor.1 - anchor.1;
    let (mut w, mut h) = (dx.abs(), dy.abs());
    if w == 0.0 || h == 0.0 {
        return None;
    }
    let aspect = res.w as f64 / res.h as f64;
    if w / h > aspect {
        h = w / aspect;
    } else {
        w = h * aspect;
    }
    let far = (anchor.0 + dx.signum() * w, anchor.1 + dy.signum() * h);
    let min = (anchor.0.min(far.0), anchor.1.min(far.1));
    let max = (anchor.0.max(far.0), anchor.1.max(far.1));
    Some((min, max))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RES: Resolution = Resolution { w: 800.0, h: 600.0 };

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn complex_at_center_pixel_returns_center() {
        let v = ViewState::at(-0.5, 0.25, 0.01);
        let c = v.complex_at(400.0, 300.0, RES);
        assert!(approx(c.re, -0.5) && approx(c.im, 0.25));
    }

    #[test]
    fn complex_at_flips_y_axis() {
        let v = ViewState::at(0.0, 0.0, 1.0);
        // One pixel below center -> imaginary axis goes negative.
        let below = v.complex_at(400.0, 301.0, RES);
        assert!(approx(below.im, -1.0));
        let above = v.complex_at(400.0, 299.0, RES);
        assert!(approx(above.im, 1.0));
    }

    #[test]
    fn zoom_keeps_cursor_point_fixed() {
        let mut v = ViewState::at(-0.5, 0.0, 0.01);
        let (cx, cy) = (123.0, 456.0);
        let before = v.complex_at(cx, cy, RES);
        v.zoom_at(cx, cy, RES, 0.5);
        let after = v.complex_at(cx, cy, RES);
        assert!(
            approx(before.re, after.re),
            "re {} vs {}",
            before.re,
            after.re
        );
        assert!(
            approx(before.im, after.im),
            "im {} vs {}",
            before.im,
            after.im
        );
        assert!(approx(v.scale.to_f64(), 0.005));
    }

    #[test]
    fn pan_moves_grabbed_point_with_cursor() {
        let mut v = ViewState::at(0.0, 0.0, 0.01);
        let grabbed = v.complex_at(400.0, 300.0, RES);
        // Cursor drags 10px right, 5px down; the grabbed point should now sit
        // under the new cursor location.
        v.pan_pixels(10.0, 5.0);
        let now = v.complex_at(410.0, 305.0, RES);
        assert!(
            approx(grabbed.re, now.re),
            "re {} vs {}",
            grabbed.re,
            now.re
        );
        assert!(
            approx(grabbed.im, now.im),
            "im {} vs {}",
            grabbed.im,
            now.im
        );
    }

    #[test]
    fn zoom_log10_increases_when_zooming_in() {
        let mut v = ViewState::default();
        assert!(v.zoom_log10().abs() < 1e-9);
        v.scale = v.scale.mul_f64(1.0 / 100.0);
        assert!(approx(v.zoom_log10(), 2.0));
    }

    #[test]
    fn deep_zoom_center_retains_subpixel_precision() {
        // Zoom far past the f64 centre limit and confirm the HP centre still
        // tracks a subpixel pan that an f64 centre would round away.
        let mut v = ViewState::at(-0.75, 0.1, 3.5 / 1280.0);
        for _ in 0..300 {
            v.zoom_at(700.0, 300.0, RES, 0.5); // zoom in ~2^300
        }
        assert!(v.zoom_log10() > 80.0, "zoom {}", v.zoom_log10());
        // A one-pixel pan at this scale is ~1e-90; adding then undoing it must
        // return exactly, which is only possible with a high-precision centre.
        let before = v.center.to_f64_parts();
        v.pan_pixels(1.0, 0.0);
        v.pan_pixels(-1.0, 0.0);
        let after = v.center.to_f64_parts();
        assert_eq!(before, after);
    }

    #[test]
    fn aspect_locked_rect_passes_through_matching_aspect() {
        // 400x300 drag already matches 800/600.
        let r = aspect_locked_rect((200.0, 150.0), (600.0, 450.0), RES).unwrap();
        assert_eq!(r, ((200.0, 150.0), (600.0, 450.0)));
    }

    #[test]
    fn aspect_locked_rect_grows_height_when_too_wide() {
        // 400 wide, 150 tall -> height stretched to 400/aspect = 300.
        let r = aspect_locked_rect((0.0, 0.0), (400.0, 150.0), RES).unwrap();
        assert_eq!(r, ((0.0, 0.0), (400.0, 300.0)));
    }

    #[test]
    fn aspect_locked_rect_grows_width_when_too_tall() {
        // 150 wide, 400 tall -> width stretched to 400*aspect = 533.33...
        let (min, max) = aspect_locked_rect((0.0, 0.0), (150.0, 400.0), RES).unwrap();
        assert_eq!(min, (0.0, 0.0));
        assert!(approx(max.0, 400.0 * 800.0 / 600.0));
        assert!(approx(max.1, 400.0));
    }

    #[test]
    fn aspect_locked_rect_normalizes_negative_drag() {
        // Dragging up-left yields the same box as down-right.
        let r = aspect_locked_rect((600.0, 450.0), (200.0, 150.0), RES).unwrap();
        assert_eq!(r, ((200.0, 150.0), (600.0, 450.0)));
    }

    #[test]
    fn aspect_locked_rect_none_for_degenerate_drag() {
        assert!(aspect_locked_rect((10.0, 10.0), (10.0, 400.0), RES).is_none());
        assert!(aspect_locked_rect((10.0, 10.0), (400.0, 10.0), RES).is_none());
    }

    #[test]
    fn zoom_to_rect_centered_box_keeps_center_and_halves_scale() {
        let mut v = ViewState::at(-0.5, 0.0, 0.01);
        // Box centered on screen, half the screen width -> scale *= 0.5.
        let changed = v.zoom_to_screen_rect((200.0, 150.0), (600.0, 450.0), RES);
        assert!(changed);
        let c = v.center_f64();
        assert!(approx(c.re, -0.5) && approx(c.im, 0.0));
        assert!(approx(v.scale.to_f64(), 0.005));
    }

    #[test]
    fn zoom_to_rect_full_screen_is_noop_scale() {
        let mut v = ViewState::at(0.1, -0.2, 0.02);
        v.zoom_to_screen_rect((0.0, 0.0), (800.0, 600.0), RES);
        let c = v.center_f64();
        assert!(approx(c.re, 0.1) && approx(c.im, -0.2));
        assert!(approx(v.scale.to_f64(), 0.02));
    }

    #[test]
    fn zoom_to_rect_maps_box_corner_to_screen_corner() {
        // The complex point at a box corner before zoom should land at the
        // corresponding screen corner after zoom.
        let mut v = ViewState::at(-0.5, 0.0, 0.01);
        let (anchor, cursor) = ((200.0, 150.0), (600.0, 450.0));
        let corner_before = v.complex_at(anchor.0, anchor.1, RES);
        v.zoom_to_screen_rect(anchor, cursor, RES);
        let corner_after = v.complex_at(0.0, 0.0, RES);
        assert!(approx(corner_before.re, corner_after.re));
        assert!(approx(corner_before.im, corner_after.im));
    }
}
