//! Platform audio I/O for the optional generative pad. This is the thin layer
//! between the pure synth/mapping (`audio.rs`) and real audio hardware:
//!
//! - **Native**: a cpal output stream whose callback pulls samples from a shared
//!   [`crate::audio::Synth`] (behind a mutex). The synth does all the DSP.
//! - **Web**: a Web Audio node graph (oscillators -> low-pass -> gain ->
//!   destination) whose `AudioParam`s are driven by the same
//!   [`crate::audio::SynthParams`] mapping. The browser generates the samples.
//!
//! Both expose the same small API to `app.rs`:
//! [`AudioEngine::new`] (fallible; audio is optional and must never crash the
//! app), [`AudioEngine::set_enabled`], and [`AudioEngine::update`].
//!
//! This layer cannot be verified headlessly -- it needs a real output device
//! (which would make sound) or a browser Web Audio context. It is exercised only
//! by compile checks (`cargo build` native + `cargo build --lib --target
//! wasm32`). The DSP it drives IS unit-tested in `audio.rs`.

use crate::audio::ViewAudioState;

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::ViewAudioState;
    use crate::audio::Synth;
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use std::sync::{Arc, Mutex};

    /// Owns the cpal output stream and the shared synth it pulls from. Dropping
    /// this stops the stream.
    pub struct AudioEngine {
        synth: Arc<Mutex<Synth>>,
        _stream: cpal::Stream,
    }

    impl AudioEngine {
        /// Open the default output device and start a paused (silent) stream.
        /// Returns `None` if no device/format is available -- audio is optional.
        pub fn new() -> Option<Self> {
            let host = cpal::default_host();
            let device = host.default_output_device()?;
            let supported = device.default_output_config().ok()?;
            let sample_rate = supported.sample_rate() as f32;
            let channels = supported.channels() as usize;
            let format = supported.sample_format();
            let config = supported.config();
            let synth = Arc::new(Mutex::new(Synth::new(sample_rate)));

            let err_fn = |e| log::error!("audio stream error: {e}");
            let stream = match format {
                cpal::SampleFormat::F32 => {
                    Self::build::<f32>(&device, config, channels, synth.clone(), err_fn)
                }
                cpal::SampleFormat::I16 => {
                    Self::build::<i16>(&device, config, channels, synth.clone(), err_fn)
                }
                cpal::SampleFormat::U16 => {
                    Self::build::<u16>(&device, config, channels, synth.clone(), err_fn)
                }
                other => {
                    log::warn!("unsupported audio sample format: {other:?}");
                    return None;
                }
            }?;
            stream.play().ok()?;
            Some(Self {
                synth,
                _stream: stream,
            })
        }

        fn build<T>(
            device: &cpal::Device,
            config: cpal::StreamConfig,
            channels: usize,
            synth: Arc<Mutex<Synth>>,
            err_fn: impl FnMut(cpal::Error) + Send + 'static,
        ) -> Option<cpal::Stream>
        where
            T: cpal::SizedSample + cpal::FromSample<f32>,
        {
            // Scratch buffer for one mono block, reused across callbacks.
            let mut mono: Vec<f32> = Vec::new();
            let data_fn = move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                let frames = data.len() / channels.max(1);
                mono.resize(frames, 0.0);
                if let Ok(mut s) = synth.lock() {
                    s.render(&mut mono);
                } else {
                    mono.iter_mut().for_each(|m| *m = 0.0);
                }
                for (frame, m) in data.chunks_mut(channels.max(1)).zip(mono.iter()) {
                    let v = T::from_sample(*m);
                    for out in frame.iter_mut() {
                        *out = v;
                    }
                }
            };
            device
                .build_output_stream(config, data_fn, err_fn, None)
                .ok()
        }

        pub fn set_enabled(&mut self, on: bool) {
            if let Ok(mut s) = self.synth.lock() {
                s.set_enabled(on);
            }
        }

        pub fn update(&mut self, view: ViewAudioState) {
            if let Ok(mut s) = self.synth.lock() {
                s.set_view(&view);
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::ViewAudioState;
    use crate::audio::SynthParams;
    use web_sys::{AudioContext, BiquadFilterType, GainNode, OscillatorNode, OscillatorType};

    /// Owns a Web Audio graph: three oscillators -> low-pass -> gain ->
    /// destination. View state is mapped to node `AudioParam`s (the browser
    /// synthesises the samples), so no per-sample DSP runs in wasm.
    pub struct AudioEngine {
        ctx: AudioContext,
        osc: [OscillatorNode; 3],
        filter: web_sys::BiquadFilterNode,
        gain: GainNode,
        enabled: bool,
    }

    impl AudioEngine {
        pub fn new() -> Option<Self> {
            let ctx = AudioContext::new().ok()?;
            let filter = ctx.create_biquad_filter().ok()?;
            filter.set_type(BiquadFilterType::Lowpass);
            let gain = ctx.create_gain().ok()?;
            gain.gain().set_value(0.0); // start silent (default OFF)

            let make = |t: OscillatorType| -> Option<OscillatorNode> {
                let o = ctx.create_oscillator().ok()?;
                o.set_type(t);
                o.connect_with_audio_node(&filter).ok()?;
                o.start().ok()?;
                Some(o)
            };
            let osc = [
                make(OscillatorType::Sine)?,
                make(OscillatorType::Sine)?,
                make(OscillatorType::Sine)?,
            ];
            filter.connect_with_audio_node(&gain).ok()?;
            gain.connect_with_audio_node(&ctx.destination()).ok()?;

            Some(Self {
                ctx,
                osc,
                filter,
                gain,
                enabled: false,
            })
        }

        pub fn set_enabled(&mut self, on: bool) {
            self.enabled = on;
            // A user gesture is required before audio can start; resume() here is
            // safe because the toggle is driven by a click/keypress.
            if on {
                let _ = self.ctx.resume();
            }
            self.gain
                .gain()
                .set_value(if on { crate::audio::PAD_GAIN } else { 0.0 });
        }

        pub fn update(&mut self, view: ViewAudioState) {
            let p = SynthParams::from_view(&view);
            // Smooth toward the new targets to avoid zipper noise (Web Audio does
            // the ramp on the audio thread).
            let now = self.ctx.current_time();
            let freqs = [p.base_freq, p.base_freq * p.detune, p.base_freq * 0.5];
            for (o, f) in self.osc.iter().zip(freqs) {
                let _ = o.frequency().set_target_at_time(f, now, 0.05);
            }
            let _ = self
                .filter
                .frequency()
                .set_target_at_time(p.cutoff, now, 0.05);
            if self.enabled {
                let _ = self.gain.gain().set_target_at_time(p.gain, now, 0.05);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::AudioEngine;
#[cfg(target_arch = "wasm32")]
pub use web::AudioEngine;
