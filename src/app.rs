//! winit application shell: window/event loop, input handling, egui control
//! panel, and colour cycling. Lives in the library (not the bin) so both the
//! native entry (`run`) and the browser entry (`start`) drive the same app.
//!
//! Platform splits are minimal and localized: the monotonic clock
//! (`std::time::Instant` native / `web_time::Instant` web), renderer creation
//! (blocking on native, `spawn_local` + a shared slot on web, since the browser
//! has no blocking executor), and window attributes (a fixed OS window vs a
//! canvas appended to the page).

use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::audio::{SynthParams, ViewAudioState};
use crate::audio_engine::AudioEngine;
use crate::color::{Palette, Stop};
use crate::formula::Formula;
use crate::palette_io::PaletteDoc;
use crate::persist;
use crate::reference::{adaptive_max_iter, prec_bits, select_tier, Tier};
use crate::renderer::{RenderParams, Renderer};
use crate::view::{self, ViewState};

/// Scale multiplier for one keyboard zoom step (>1 zooms out).
const ZOOM_KEY_FACTOR: f64 = 1.5;

/// What the load dropdown picked this frame, applied after the UI closure so we
/// don't borrow `self` immutably (list) and mutably (palette) at once.
enum Pick {
    Builtin(usize),
    Saved(String),
}

struct App {
    gpu: Option<Renderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,

    view: ViewState,
    params: RenderParams,
    /// Set on any pan/zoom so the renderer re-solves; the `f32` centre alone
    /// can't signal motion at deep zoom.
    geom_dirty: bool,
    cursor: (f64, f64),
    dragging: bool,
    /// Anchor pixel of an in-progress right-drag zoom rectangle, if any.
    zoom_drag: Option<(f64, f64)>,
    /// Latest keyboard modifier state (Ctrl for keyboard zoom).
    modifiers: ModifiersState,

    cycle_speed: f32,
    cycle_dir: f32,
    cycling: bool,
    last_frame: Instant,
    frame_dt: f32,

    palette: Palette,
    palette_name: String,
    dirty: bool,
    saved_list: Vec<String>,
    status: String,
    /// Pauldelbrot glitch count from the last solve (SPEC 3.4), debug overlay.
    glitch_count: u32,

    /// Optional generative-audio pad. `None` if no output device was available;
    /// audio is never required. Default OFF (silent) until toggled on.
    audio: Option<AudioEngine>,
    audio_on: bool,

    /// Web only: the renderer is created asynchronously (no blocking on the
    /// browser main thread); the spawned future drops it here and the event
    /// loop installs it into `gpu` once ready.
    #[cfg(target_arch = "wasm32")]
    pending_gpu: std::rc::Rc<std::cell::RefCell<Option<Renderer>>>,
}

impl Default for App {
    fn default() -> Self {
        Self {
            gpu: None,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            view: ViewState::default(),
            params: RenderParams {
                de_shading: true,
                // Populate the mu target's glitch channel so the debug overlay
                // can read a per-solve glitch count (SPEC 3.4). Shade ignores it,
                // so the displayed image is unchanged.
                glitch_report: true,
                ..RenderParams::default()
            },
            geom_dirty: true,
            cursor: (0.0, 0.0),
            dragging: false,
            zoom_drag: None,
            modifiers: ModifiersState::empty(),
            cycle_speed: 0.15,
            cycle_dir: 1.0,
            cycling: true,
            last_frame: Instant::now(),
            frame_dt: 0.0,
            palette: Palette::default_cyclic(),
            palette_name: "Aurora".to_string(),
            dirty: false,
            saved_list: Vec::new(),
            status: String::new(),
            glitch_count: 0,
            audio: None,
            audio_on: false,
            #[cfg(target_arch = "wasm32")]
            pending_gpu: std::rc::Rc::new(std::cell::RefCell::new(None)),
        }
    }
}

impl App {
    fn refresh_palette_list(&mut self) {
        self.saved_list = persist::list();
    }

    /// Render the current view offscreen and export it to a timestamped BMP
    /// (M8 screenshot). Uses the headless render path so the file matches the
    /// on-screen fractal (without the egui overlay).
    #[cfg(not(target_arch = "wasm32"))]
    fn save_screenshot(&mut self) {
        let Some(res) = self.gpu.as_ref().map(|g| g.resolution()) else {
            return;
        };
        let (w, h) = (res.w as u32, res.h as u32);
        let rgba = crate::headless::render_to_rgba(w, h, &self.view, &self.params, &self.palette);
        let millis = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let name = format!("screenshot-{millis}.bmp");
        self.status = match crate::export::write_bmp(std::path::Path::new(&name), w, h, &rgba) {
            Ok(()) => format!("saved {name} ({w}x{h})"),
            Err(e) => format!("screenshot failed: {e}"),
        };
    }

    /// Snapshot the view state that drives the generative pad (SPEC-free): zoom
    /// depth -> pitch, palette cycling offset -> filter, orbit length -> detune.
    fn view_audio_state(&self) -> ViewAudioState {
        ViewAudioState {
            zoom_log10: self.view.zoom_log10(),
            palette_phase: self.params.color_offset,
            reference_len: self.gpu.as_ref().map(|g| g.reference_len()).unwrap_or(0),
            max_iter: self.params.max_iter,
        }
    }

    /// Toggle the audio pad on/off (checkbox + key share this).
    fn set_audio(&mut self, on: bool) {
        self.audio_on = on;
        if let Some(a) = self.audio.as_mut() {
            a.set_enabled(on);
        }
    }

    /// Build the control panel. Mutates editor state; sets `dirty` when the
    /// palette changes so the LUT is re-baked before the next render.
    fn ui(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("controls")
            .default_width(300.0)
            .show(ctx, |ui| {
                ui.heading("fractal-gen");

                ui.collapsing("Debug", |ui| {
                    let zoom = self.view.zoom_log10();
                    let tier = match select_tier(
                        self.params.formula,
                        zoom,
                        f64::from(self.params.p_re),
                        f64::from(self.params.p_im),
                    ) {
                        Tier::Direct => "A (direct f32)",
                        Tier::Perturb => "B (perturbation)",
                    };
                    ui.label(format!("tier: {tier}"));
                    ui.label(format!("zoom: 10^{zoom:.2}"));
                    let (cre, cim) = self.view.center.to_f64_parts();
                    ui.label(format!("center: {cre:.15}, {cim:.15}"));
                    ui.label(format!("precision: {} bits", prec_bits(zoom)));
                    ui.label(format!("max_iter: {}", self.params.max_iter));
                    ui.label(format!("formula: {}", self.params.formula.label()));
                    ui.label(format!("power: {}+{}i", self.params.p_re, self.params.p_im));
                    if let Some(g) = self.gpu.as_ref() {
                        if g.reference_len() > 0 {
                            ui.label(format!("ref orbit: {} iters", g.reference_len()));
                            ui.label(format!("glitches: {}", self.glitch_count));
                        }
                    }
                    let fps = if self.frame_dt > 0.0 {
                        1.0 / self.frame_dt
                    } else {
                        0.0
                    };
                    ui.label(format!(
                        "frame: {:.1} ms ({fps:.0} fps)",
                        self.frame_dt * 1000.0
                    ));
                    if let Some(g) = self.gpu.as_ref() {
                        ui.label(format!("adapter: {}", g.caps.adapter_name));
                        ui.label(format!(
                            "backend: {:?} ({:?})",
                            g.caps.backend, g.caps.device_type
                        ));
                        ui.label(format!("shader_f64: {}", g.caps.shader_f64));
                        ui.label(format!("profile: {}", g.profile.label()));
                    }
                    let sp = SynthParams::from_view(&self.view_audio_state());
                    let a = if self.audio.is_none() {
                        "unavailable".to_string()
                    } else if self.audio_on {
                        format!("on ({:.0} Hz)", sp.base_freq)
                    } else {
                        "off".to_string()
                    };
                    ui.label(format!("audio: {a}"));
                });

                ui.separator();
                ui.label("Fractal");
                // Formula selection (FORMULAS.md Tier 1). A change is picked up by
                // the renderer's SolveKey, which recomputes the reference orbit and
                // re-solves. The abs-fold variants ignore the power p below.
                egui::ComboBox::from_label("formula")
                    .selected_text(self.params.formula.label())
                    .show_ui(ui, |ui| {
                        for f in Formula::ALL {
                            if ui
                                .selectable_label(self.params.formula == f, f.label())
                                .clicked()
                            {
                                self.params.formula = f;
                                self.geom_dirty = true;
                            }
                        }
                    });
                // Power p = Re + Im*i for z -> z^p + c. A change is picked up by the
                // renderer's SolveKey, which forces an orbit recompute + re-solve.
                // Integer real p (Im = 0) gets the deep-zoom perturbation tier;
                // fractional/complex p renders on the direct tier (moderate zoom).
                ui.horizontal(|ui| {
                    ui.label("power p:");
                    ui.add(
                        egui::DragValue::new(&mut self.params.p_re)
                            .speed(0.02)
                            .range(1.1..=8.0)
                            .prefix("Re "),
                    );
                    ui.add(
                        egui::DragValue::new(&mut self.params.p_im)
                            .speed(0.02)
                            .range(-4.0..=4.0)
                            .prefix("Im "),
                    );
                });
                ui.horizontal(|ui| {
                    for k in [2.0f32, 3.0, 4.0, 5.0] {
                        if ui.button(format!("{k:.0}")).clicked() {
                            self.params.p_re = k;
                            self.params.p_im = 0.0;
                        }
                    }
                });

                ui.separator();
                ui.label("Colour");
                ui.add(
                    egui::Slider::new(&mut self.params.color_density, 0.001..=0.5)
                        .logarithmic(true)
                        .text("density"),
                );
                ui.add(egui::Slider::new(&mut self.cycle_speed, 0.0..=1.0).text("cycle speed"));
                ui.checkbox(&mut self.params.de_shading, "distance-estimate shading");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.cycling, "cycle");
                    let dir = if self.cycle_dir > 0.0 {
                        "forward"
                    } else {
                        "reverse"
                    };
                    if ui.button(format!("dir: {dir}")).clicked() {
                        self.cycle_dir = -self.cycle_dir;
                    }
                });

                ui.separator();
                ui.label("Audio");
                // Generative pad driven by view state (zoom -> pitch, palette
                // phase -> filter, orbit length -> detune). Default OFF; toggle
                // here or with the `a` key. Disabled if no output device exists.
                ui.add_enabled_ui(self.audio.is_some(), |ui| {
                    let mut on = self.audio_on;
                    if ui.checkbox(&mut on, "generative pad (key: a)").changed() {
                        self.set_audio(on);
                    }
                });
                if self.audio.is_none() {
                    ui.label("(no audio device)");
                }

                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Palette stops");
                    if ui.checkbox(&mut self.palette.cyclic, "cyclic").changed() {
                        self.dirty = true;
                    }
                });

                let mut changed = false;
                let mut remove: Option<usize> = None;
                let n = self.palette.stops.len();
                for i in 0..n {
                    ui.horizontal(|ui| {
                        let s = &mut self.palette.stops[i];
                        if ui
                            .add(egui::Slider::new(&mut s.pos, 0.0..=1.0).fixed_decimals(3))
                            .changed()
                        {
                            changed = true;
                        }
                        let mut bytes = [
                            (s.srgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (s.srgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (s.srgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        ];
                        if ui.color_edit_button_srgb(&mut bytes).changed() {
                            s.srgb = [
                                bytes[0] as f32 / 255.0,
                                bytes[1] as f32 / 255.0,
                                bytes[2] as f32 / 255.0,
                            ];
                            changed = true;
                        }
                        if n > 2 && ui.button("x").clicked() {
                            remove = Some(i);
                        }
                    });
                }
                if let Some(i) = remove {
                    self.palette.stops.remove(i);
                    changed = true;
                }
                if ui.button("+ add stop").clicked() {
                    self.palette.stops.push(Stop {
                        pos: 0.5,
                        srgb: [0.5, 0.5, 0.5],
                    });
                    changed = true;
                }
                if changed {
                    self.palette.stops.sort_by(|a, b| {
                        a.pos
                            .partial_cmp(&b.pos)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    self.dirty = true;
                }

                ui.separator();
                ui.label("Save / Load");
                ui.horizontal(|ui| {
                    ui.label("name:");
                    ui.text_edit_singleline(&mut self.palette_name);
                });
                ui.horizontal(|ui| {
                    if ui.button("Save").clicked() {
                        let doc = PaletteDoc::from_parts(
                            &self.palette_name,
                            &self.palette,
                            self.params.color_density,
                        );
                        self.status = match persist::save(&doc) {
                            Ok(msg) => msg,
                            Err(e) => e,
                        };
                        self.refresh_palette_list();
                    }
                    if ui.button("Refresh").clicked() {
                        self.refresh_palette_list();
                    }
                });

                let mut pick: Option<Pick> = None;
                egui::ComboBox::from_label("load")
                    .selected_text("choose...")
                    .show_ui(ui, |ui| {
                        for (idx, (name, _, _)) in Palette::builtins().iter().enumerate() {
                            if ui
                                .selectable_label(false, format!("[builtin] {name}"))
                                .clicked()
                            {
                                pick = Some(Pick::Builtin(idx));
                            }
                        }
                        for name in &self.saved_list {
                            if ui.selectable_label(false, name).clicked() {
                                pick = Some(Pick::Saved(name.clone()));
                            }
                        }
                    });
                match pick {
                    Some(Pick::Builtin(i)) => {
                        if let Some((name, pal, density)) = Palette::builtins().into_iter().nth(i) {
                            self.palette = pal;
                            self.params.color_density = density;
                            self.palette_name = name.to_string();
                            self.dirty = true;
                        }
                    }
                    Some(Pick::Saved(name)) => match persist::load(&name) {
                        Ok(doc) => {
                            self.palette = doc.to_palette();
                            self.params.color_density = doc.density;
                            self.palette_name = doc.name;
                            self.dirty = true;
                        }
                        Err(e) => self.status = e,
                    },
                    None => {}
                }

                if !self.status.is_empty() {
                    ui.separator();
                    ui.label(&self.status);
                }
            });

        // Draw the in-progress zoom rectangle (aspect-locked to the screen) on
        // a foreground layer over the fractal.
        if let Some(anchor) = self.zoom_drag {
            if let Some(res) = self.gpu.as_ref().map(|g| g.resolution()) {
                if let Some((min, max)) = view::aspect_locked_rect(anchor, self.cursor, res) {
                    let ppp = ctx.pixels_per_point() as f64;
                    let rect = egui::Rect::from_min_max(
                        egui::pos2((min.0 / ppp) as f32, (min.1 / ppp) as f32),
                        egui::pos2((max.0 / ppp) as f32, (max.1 / ppp) as f32),
                    );
                    let painter = ctx.layer_painter(egui::LayerId::new(
                        egui::Order::Foreground,
                        egui::Id::new("zoom-rect"),
                    ));
                    painter.rect_filled(rect, 0.0, egui::Color32::from_white_alpha(24));
                    painter.rect_stroke(rect, 0.0, egui::Stroke::new(1.5, egui::Color32::WHITE));
                }
            }
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        // Open the (optional) audio device once; stays silent until toggled on.
        if self.audio.is_none() {
            self.audio = AudioEngine::new();
        }
        #[allow(unused_mut)]
        let mut attrs = Window::default_attributes()
            .with_title("fractal-gen")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 800.0));
        // On web, append the winit canvas to the document body.
        #[cfg(target_arch = "wasm32")]
        {
            use winit::platform::web::WindowAttributesExtWebSys;
            attrs = attrs.with_append(true);
        }
        let window = Arc::new(event_loop.create_window(attrs).expect("window"));
        let ppp = window.scale_factor() as f32;
        self.egui_state = Some(egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(ppp),
            None,
            None,
        ));

        // Native: block on init. Web: kick off async init; `about_to_wait`
        // installs the renderer once the future completes.
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.gpu = Some(Renderer::new(window));
            self.refresh_palette_list();
            self.dirty = true;
        }
        #[cfg(target_arch = "wasm32")]
        {
            let slot = self.pending_gpu.clone();
            wasm_bindgen_futures::spawn_local(async move {
                let renderer = Renderer::new_async(window).await;
                *slot.borrow_mut() = Some(renderer);
            });
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // Web: adopt the renderer as soon as its async init finishes.
        #[cfg(target_arch = "wasm32")]
        if self.gpu.is_none() {
            let ready = self.pending_gpu.borrow_mut().take();
            if let Some(renderer) = ready {
                let window = renderer.window.clone();
                self.gpu = Some(renderer);
                self.refresh_palette_list();
                self.dirty = true;
                window.request_redraw();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(window) = self.gpu.as_ref().map(|g| g.window.clone()) else {
            return;
        };

        let consumed = self
            .egui_state
            .as_mut()
            .map(|s| s.on_window_event(&window, &event).consumed)
            .unwrap_or(false);

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                self.frame_dt = now.duration_since(self.last_frame).as_secs_f32();
                self.last_frame = now;
                if self.cycling {
                    let step = self.cycle_dir * self.cycle_speed * self.frame_dt;
                    self.params.color_offset = (self.params.color_offset + step).rem_euclid(1.0);
                }

                let raw_input = self
                    .egui_state
                    .as_mut()
                    .expect("egui state")
                    .take_egui_input(&window);
                let ctx = self.egui_ctx.clone();
                let mut full_output = ctx.run(raw_input, |ctx| self.ui(ctx));
                let platform = std::mem::take(&mut full_output.platform_output);
                self.egui_state
                    .as_mut()
                    .expect("egui state")
                    .handle_platform_output(&window, platform);

                // Adaptive max_iter (M8, SPEC 9.9): floor the budget by the zoom
                // depth so deeper views automatically gain the iterations they
                // need. Applied as a floor, so the `+` key can still raise it and
                // the budget never shrinks mid-descent.
                if self.geom_dirty {
                    self.params.max_iter = self
                        .params
                        .max_iter
                        .max(adaptive_max_iter(self.view.zoom_log10()));
                }

                if self.dirty {
                    if let Some(gpu) = self.gpu.as_ref() {
                        gpu.set_palette(&self.palette);
                    }
                    self.dirty = false;
                }
                // Drive the generative pad from the current view every frame, so
                // it evolves smoothly as the user zooms/pans and the palette
                // cycles (the synth smooths internally to avoid zipper noise).
                if self.audio.is_some() {
                    let vas = self.view_audio_state();
                    if let Some(a) = self.audio.as_mut() {
                        a.update(vas);
                    }
                }

                let did_solve = self.geom_dirty;
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.render(
                        &self.view,
                        &self.params,
                        self.geom_dirty,
                        &self.egui_ctx,
                        full_output,
                    );
                    // Per-solve Pauldelbrot glitch count for the debug overlay
                    // (native only; reads the solved mu target's glitch channel).
                    #[cfg(not(target_arch = "wasm32"))]
                    if did_solve {
                        self.glitch_count = gpu.read_glitch_count();
                    }
                    gpu.window.request_redraw();
                }
                let _ = did_solve;
                self.geom_dirty = false;
            }
            // Modifier state must track globally, regardless of egui focus.
            WindowEvent::ModifiersChanged(m) => self.modifiers = m.state(),
            // Cursor tracking always runs (so the zoom rectangle follows the
            // pointer even over the panel); panning is gated on `!consumed`.
            WindowEvent::CursorMoved { position, .. } => {
                let new = (position.x, position.y);
                if self.dragging && !consumed {
                    let (dx, dy) = (new.0 - self.cursor.0, new.1 - self.cursor.1);
                    self.view.pan_pixels(dx, dy);
                    self.geom_dirty = true;
                }
                self.cursor = new;
            }
            // Button state is handled here (not behind the consumed guard) so a
            // release always finalizes an in-progress drag, even over the panel.
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    // Left: pan. Only start when the pointer is not over the UI.
                    MouseButton::Left => self.dragging = pressed && !consumed,
                    // Right: aspect-locked zoom rectangle.
                    MouseButton::Right => {
                        if pressed {
                            if !consumed {
                                self.zoom_drag = Some(self.cursor);
                            }
                        } else if let Some(anchor) = self.zoom_drag.take() {
                            if let Some(gpu) = self.gpu.as_ref() {
                                let (dx, dy) = (self.cursor.0 - anchor.0, self.cursor.1 - anchor.1);
                                // Ignore accidental clicks / tiny drags.
                                if dx.abs() > 6.0 && dy.abs() > 6.0 {
                                    let res = gpu.resolution();
                                    self.view.zoom_to_screen_rect(anchor, self.cursor, res);
                                    self.geom_dirty = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            // From here on, only fractal navigation; skip if egui ate the event.
            _ if consumed => {}
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(p) => p.y / 50.0,
                };
                let factor = 0.85f64.powf(steps);
                if let Some(gpu) = self.gpu.as_ref() {
                    let res = gpu.resolution();
                    self.view.zoom_at(self.cursor.0, self.cursor.1, res, factor);
                    self.geom_dirty = true;
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed {
                    match event.physical_key {
                        PhysicalKey::Code(KeyCode::KeyR) => {
                            self.view = ViewState::default();
                            self.geom_dirty = true;
                        }
                        PhysicalKey::Code(KeyCode::Space) => self.cycling = !self.cycling,
                        // Toggle the generative audio pad (default OFF).
                        PhysicalKey::Code(KeyCode::KeyA) => {
                            let on = !self.audio_on;
                            self.set_audio(on);
                        }
                        // Screenshot/export (M8): render the current view offscreen
                        // and write a BMP. Native only (no filesystem on the web).
                        #[cfg(not(target_arch = "wasm32"))]
                        PhysicalKey::Code(KeyCode::KeyS) => self.save_screenshot(),
                        PhysicalKey::Code(KeyCode::BracketRight) => self.cycle_speed *= 1.5,
                        PhysicalKey::Code(KeyCode::BracketLeft) => self.cycle_speed /= 1.5,
                        PhysicalKey::Code(KeyCode::Equal) => {
                            self.params.max_iter = (self.params.max_iter * 2).min(1 << 20);
                        }
                        // Ctrl+- zooms out about the screen center; plain - halves max_iter.
                        PhysicalKey::Code(KeyCode::Minus) if self.modifiers.control_key() => {
                            self.view.zoom_scale(ZOOM_KEY_FACTOR);
                            self.geom_dirty = true;
                        }
                        PhysicalKey::Code(KeyCode::Minus) => {
                            self.params.max_iter = (self.params.max_iter / 2).max(32);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
}

/// Native entry point: initialise logging and run the winit event loop to
/// completion (blocking).
#[cfg(not(target_arch = "wasm32"))]
pub fn run() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("run app");
}

/// Browser entry point: runs automatically when the wasm module loads. Sets up
/// panic/log forwarding to the console and hands the app to winit, which drives
/// it via `requestAnimationFrame` (non-blocking).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
    let _ = console_log::init_with_level(log::Level::Info);
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let app = App::default();
    use winit::platform::web::EventLoopExtWebSys;
    event_loop.spawn_app(app);
}
