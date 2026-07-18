//! Pure generative-audio synthesis for the fractal explorer (optional pad).
//!
//! This module is deliberately free of any audio-device or platform dependency:
//! it maps the current view state to a small set of synth parameters and, given
//! those parameters plus its own persistent oscillator/filter state, generates
//! deterministic mono sample buffers. That makes both the mapping and the sample
//! generation fully unit-testable in a headless session (no sound is produced).
//!
//! The device I/O -- a cpal output stream on native, a Web Audio node graph in
//! the browser -- lives in `audio_engine.rs`; it pulls from (native) or is
//! driven by (web) this module. That layer touches real hardware and cannot be
//! verified headlessly.

use std::f32::consts::TAU;

/// Base fundamental (Hz) at the default framing (zoom 0). A2.
const BASE_HZ: f32 = 110.0;
/// Zoom decades that drop the fundamental by one octave. Larger = gentler.
const DECADES_PER_OCTAVE: f32 = 3.0;
/// Fundamental clamp so extreme zoom never leaves the audible band.
const MIN_FREQ: f32 = 27.5;
const MAX_FREQ: f32 = 880.0;
/// Low-pass cutoff sweep endpoints (Hz) across one palette-phase turn.
const CUTOFF_MIN: f32 = 220.0;
const CUTOFF_MAX: f32 = 5000.0;
/// Maximum detune (fractional, e.g. 0.03 = 3%) at a fully busy reference orbit.
const DETUNE_MAX: f32 = 0.03;
/// Steady master gain of the pad when enabled (headroom below full scale).
/// Public so the Web Audio backend can apply the same level to its gain node.
pub const PAD_GAIN: f32 = 0.5;
/// Parameter-smoothing corner frequency (Hz); low = slow, click-free glide.
const SMOOTH_HZ: f32 = 8.0;

/// The subset of view state that drives the pad. Pure inputs; no GPU handles.
#[derive(Clone, Copy, Debug)]
pub struct ViewAudioState {
    /// Zoom depth in decades past the default framing (`ViewState::zoom_log10`).
    pub zoom_log10: f64,
    /// Palette cycling offset in turns (`RenderParams::color_offset`, wraps 0..1).
    pub palette_phase: f32,
    /// Reference-orbit length from the last solve (0 in tier A).
    pub reference_len: u32,
    /// Current iteration budget.
    pub max_iter: u32,
}

/// Target synth parameters. The [`Synth`] smooths toward these per sample; the
/// Web Audio backend feeds them to node `AudioParam`s. All fields are audio-rate
/// safe (finite, positive frequencies).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SynthParams {
    /// Fundamental oscillator frequency (Hz).
    pub base_freq: f32,
    /// Detune ratio for the second oscillator (>= 1.0).
    pub detune: f32,
    /// Low-pass filter cutoff (Hz).
    pub cutoff: f32,
    /// Master gain (0..1).
    pub gain: f32,
}

impl SynthParams {
    /// Map the view state to target synth parameters (SPEC-free, deterministic):
    /// zoom depth -> fundamental (deeper = lower), palette phase -> filter cutoff
    /// (advancing the cycle opens the filter), reference-orbit busyness -> detune.
    pub fn from_view(v: &ViewAudioState) -> Self {
        // Zoom depth -> fundamental: drop one octave every DECADES_PER_OCTAVE
        // decades, clamped to the audible band. Deeper zoom = lower pitch.
        let z = v.zoom_log10 as f32;
        let base_freq = (BASE_HZ * 2.0f32.powf(-z / DECADES_PER_OCTAVE)).clamp(MIN_FREQ, MAX_FREQ);

        // Palette phase -> filter cutoff: exponential sweep across one turn, so
        // advancing the colour cycle continuously opens/closes the low-pass.
        let phase = v.palette_phase.rem_euclid(1.0);
        let cutoff = CUTOFF_MIN * (CUTOFF_MAX / CUTOFF_MIN).powf(phase);

        // Orbit busyness (reference length vs iteration budget) -> detune width.
        let busy = if v.max_iter > 0 {
            (v.reference_len as f32 / v.max_iter as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let detune = 1.0 + DETUNE_MAX * busy;

        Self {
            base_freq,
            detune,
            cutoff,
            gain: PAD_GAIN,
        }
    }
}

/// One-pole low-pass smoothing coefficient in `[0, 1]` for a corner at
/// `cutoff_hz`, given the sample rate. Also used per-sample for the filter.
fn one_pole_alpha(cutoff_hz: f32, sample_rate: f32) -> f32 {
    let c = cutoff_hz.max(1.0);
    let x = TAU * c / sample_rate.max(1.0);
    (x / (x + 1.0)).clamp(0.0, 1.0)
}

/// A tiny additive+subtractive pad: three sine oscillators (root, detuned root,
/// sub-octave) mixed, then a one-pole low-pass, then master gain. Parameters are
/// smoothed per sample to avoid zipper noise, and oscillator/filter state
/// persists across [`Synth::render`] calls so buffers join seamlessly.
pub struct Synth {
    sample_rate: f32,
    enabled: bool,
    target: SynthParams,
    cur: SynthParams,
    /// Phase (turns, 0..1) of each of the three oscillators.
    phase: [f32; 3],
    /// Low-pass filter state.
    lp: f32,
    /// Per-sample parameter-smoothing coefficient.
    smooth: f32,
}

impl Synth {
    pub fn new(sample_rate: f32) -> Self {
        let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            44_100.0
        };
        let init = SynthParams {
            base_freq: BASE_HZ,
            detune: 1.0,
            cutoff: 1000.0,
            gain: 0.0,
        };
        Self {
            sample_rate: sr,
            enabled: false,
            target: init,
            cur: init,
            phase: [0.0; 3],
            lp: 0.0,
            smooth: one_pole_alpha(SMOOTH_HZ, sr),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }

    /// Set the target parameters from the current view.
    pub fn set_view(&mut self, v: &ViewAudioState) {
        self.target = SynthParams::from_view(v);
    }

    /// Set the target parameters directly (used by tests and the Web backend).
    pub fn set_target(&mut self, p: SynthParams) {
        self.target = p;
    }

    /// Current (smoothed) parameters, for diagnostics/overlay.
    pub fn current(&self) -> SynthParams {
        self.cur
    }

    /// Fill `out` with mono samples in `[-1, 1]`. Disabled -> exact silence.
    pub fn render(&mut self, out: &mut [f32]) {
        if !self.enabled {
            out.fill(0.0);
            // Relax gain to zero while off so re-enabling ramps up from silence.
            self.cur.gain = 0.0;
            return;
        }
        let sr = self.sample_rate;
        let sm = self.smooth;
        for s in out.iter_mut() {
            // One-pole smoothing of every parameter kills zipper noise; because
            // the state persists across calls, buffers join without a seam click.
            self.cur.base_freq += sm * (self.target.base_freq - self.cur.base_freq);
            self.cur.detune += sm * (self.target.detune - self.cur.detune);
            self.cur.cutoff += sm * (self.target.cutoff - self.cur.cutoff);
            self.cur.gain += sm * (self.target.gain - self.cur.gain);

            // Three sines: root, detuned root, sub-octave. Mixing by /3 keeps the
            // pre-filter signal within [-1, 1].
            let freqs = [
                self.cur.base_freq,
                self.cur.base_freq * self.cur.detune,
                self.cur.base_freq * 0.5,
            ];
            let mut raw = 0.0f32;
            for (i, &f) in freqs.iter().enumerate() {
                self.phase[i] = (self.phase[i] + f / sr).rem_euclid(1.0);
                raw += (TAU * self.phase[i]).sin();
            }
            raw /= freqs.len() as f32;

            // One-pole low-pass (convex blend -> stays in range), then gain.
            let alpha = one_pole_alpha(self.cur.cutoff, sr);
            self.lp += alpha * (raw - self.lp);

            *s = (self.lp * self.cur.gain).clamp(-1.0, 1.0);
        }
    }
}

/// Encode mono `f32` samples in `[-1, 1]` as a 16-bit PCM WAV byte stream with a
/// hand-written 44-byte header (no crate, like the BMP writer in `export.rs`).
/// Native only -- a sanity artifact for the generated waveform.
#[cfg(not(target_arch = "wasm32"))]
pub fn encode_wav_mono(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let bits: u16 = 16;
    let block_align: u16 = bits / 8; // mono
    let byte_rate: u32 = sample_rate * block_align as u32;
    let data_size: u32 = samples.len() as u32 * block_align as u32;

    let mut out = Vec::with_capacity(44 + data_size as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_size).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // audio format = PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // channels = mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(zoom: f64, phase: f32, ref_len: u32, max_iter: u32) -> ViewAudioState {
        ViewAudioState {
            zoom_log10: zoom,
            palette_phase: phase,
            reference_len: ref_len,
            max_iter,
        }
    }

    // Guards the zoom-depth -> base-pitch mapping: zooming deeper must lower the
    // fundamental (a fixed pitch would make the pad ignore navigation depth).
    #[test]
    fn test_from_view_deeper_zoom_lowers_base_pitch() {
        let shallow = SynthParams::from_view(&state(0.0, 0.0, 0, 512));
        let deep = SynthParams::from_view(&state(3.0, 0.0, 0, 512));
        assert!(
            deep.base_freq < shallow.base_freq,
            "deep {} should be below shallow {}",
            deep.base_freq,
            shallow.base_freq
        );
    }

    // Guards the palette-phase -> filter-cutoff mapping: advancing the colour
    // cycle must open the low-pass (timbre tracks the palette, not stays flat).
    #[test]
    fn test_from_view_palette_phase_raises_cutoff() {
        let low = SynthParams::from_view(&state(0.0, 0.1, 0, 512));
        let high = SynthParams::from_view(&state(0.0, 0.9, 0, 512));
        assert!(
            high.cutoff > low.cutoff,
            "phase 0.9 cutoff {} should exceed phase 0.1 cutoff {}",
            high.cutoff,
            low.cutoff
        );
    }

    // Guards the orbit-stats -> detune mapping: a busier reference orbit (more
    // iterations relative to the budget) must widen the detune/harmonic spread.
    #[test]
    fn test_from_view_busier_orbit_increases_detune() {
        let calm = SynthParams::from_view(&state(0.0, 0.0, 10, 1000));
        let busy = SynthParams::from_view(&state(0.0, 0.0, 900, 1000));
        assert!(
            busy.detune > calm.detune,
            "busy detune {} should exceed calm detune {}",
            busy.detune,
            calm.detune
        );
    }

    // Guards against NaN/clipping: for extreme params every generated sample must
    // be finite and within [-1, 1] (no speaker-damaging out-of-range output).
    #[test]
    fn test_render_samples_finite_and_in_range() {
        let mut synth = Synth::new(44_100.0);
        synth.set_enabled(true);
        synth.set_target(SynthParams {
            base_freq: 8000.0,
            detune: 1.5,
            cutoff: 20_000.0,
            gain: 1.0,
        });
        let mut buf = [0.0f32; 1024];
        for _ in 0..8 {
            synth.render(&mut buf);
            for (i, &s) in buf.iter().enumerate() {
                assert!(s.is_finite(), "sample {i} not finite: {s}");
                assert!((-1.0..=1.0).contains(&s), "sample {i} out of range: {s}");
            }
        }
    }

    // Guards against zipper noise/clicks: with a large target change between two
    // consecutive buffers the seam sample must not jump more than an ordinary
    // per-sample step (persistent phase + per-sample smoothing keep it continuous).
    #[test]
    fn test_render_continuous_across_buffer_boundary() {
        let mut synth = Synth::new(44_100.0);
        synth.set_enabled(true);
        synth.set_target(SynthParams {
            base_freq: 110.0,
            detune: 1.0,
            cutoff: 2000.0,
            gain: 0.5,
        });
        let mut a = [0.0f32; 512];
        let mut b = [0.0f32; 512];
        synth.render(&mut a);
        // Large parameter jump; smoothing must absorb it -- no click at the seam.
        synth.set_target(SynthParams {
            base_freq: 660.0,
            detune: 1.03,
            cutoff: 200.0,
            gain: 0.5,
        });
        synth.render(&mut b);
        let seam = (b[0] - a[a.len() - 1]).abs();
        // Well below the ~0.9 jump a phase-resetting or per-buffer-gain impl shows.
        assert!(seam < 0.05, "seam discontinuity {seam} too large (click)");
    }

    // Guards the OFF default/mute contract: a disabled synth must emit exact
    // digital silence (all zeros), so the feature is truly silent until enabled.
    #[test]
    fn test_render_disabled_is_exact_silence() {
        let mut synth = Synth::new(44_100.0);
        synth.set_target(SynthParams {
            base_freq: 440.0,
            detune: 1.01,
            cutoff: 3000.0,
            gain: 0.8,
        });
        let mut buf = [0.1f32; 256];
        synth.render(&mut buf);
        assert!(
            buf.iter().all(|&s| s == 0.0),
            "disabled synth must be silent"
        );
    }

    // Sanity artifact: render a few seconds of the pad sweeping through view
    // states (zoom + palette phase evolving) and dump it to tmp/ as a WAV, so the
    // generated waveform can be eyeballed headlessly. Also exercises the full
    // sample path under continuously changing targets (all samples stay valid).
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn writes_wav_preview_sweep() {
        let sr = 44_100.0f32;
        let mut synth = Synth::new(sr);
        synth.set_enabled(true);
        let total = (sr * 3.0) as usize; // 3 seconds
        let mut samples = Vec::with_capacity(total);
        let mut buf = [0.0f32; 512];
        let mut n = 0usize;
        while n < total {
            // Evolve the view: zoom deepening, palette cycling, orbit growing.
            let t = n as f32 / total as f32;
            synth.set_view(&ViewAudioState {
                zoom_log10: (t * 9.0) as f64,
                palette_phase: (t * 3.0).rem_euclid(1.0),
                reference_len: (t * 800.0) as u32,
                max_iter: 1000,
            });
            synth.render(&mut buf);
            for &s in &buf {
                assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
            }
            samples.extend_from_slice(&buf);
            n += buf.len();
        }
        let wav = encode_wav_mono(&samples, sr as u32);
        let dir = std::path::Path::new("tmp");
        let _ = std::fs::create_dir_all(dir);
        let path = dir.join("audio_preview.wav");
        std::fs::write(&path, &wav).expect("write preview wav");
        assert!(path.exists());
        assert_eq!(wav.len(), 44 + samples.len() * 2);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_encode_wav_mono_has_valid_header() {
        let samples = [0.0f32, 0.5, -0.5, 1.0];
        let wav = encode_wav_mono(&samples, 44_100);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        // 44-byte header + 2 bytes per 16-bit sample.
        assert_eq!(wav.len(), 44 + samples.len() * 2);
    }
}
