//! Offscreen render path: runs the exact same two-pass pipeline as the windowed
//! renderer (solve -> mu texture, shade -> colour) but into a texture we can
//! read back. Used to verify the GPU pipeline end-to-end without a display
//! (SPEC 14, golden-image tests).

use crate::color::Palette;
use crate::reference::{select_tier, ReferenceOrbit, Tier};
use crate::renderer::{
    build_shade_pipeline, build_solve_pipeline, create_lut, create_mu_texture, create_ref_buffer,
    lut_sampler, shade_bind_group, shade_bind_group_layout, solve_bind_group,
    solve_bind_group_layout, RenderParams, Uniforms, MU_FORMAT,
};
use crate::series::SeriesApprox;
use crate::view::ViewState;

/// Default number of solve bands for the headless RGBA path (M8 TDR chunking).
/// Bounds per-submit GPU cost; bit-identical to a single dispatch.
const SOLVE_BANDS: u32 = 4;

/// Dispatch the solve pass as `bands` horizontal strips, each in its own command
/// buffer + submit with a `device.poll` between (M8 TDR iteration chunking,
/// SPEC 7.5). Bands write disjoint pixels via the scissor rect, so the first
/// band clears the whole target and the rest load it; every pixel is computed
/// exactly once by the same shader, so the output is bit-identical to a single
/// full-screen dispatch. Bounding per-submit work keeps the Windows GPU watchdog
/// from resetting the device on deep/high-iteration frames.
fn run_banded_solve(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mu_view: &wgpu::TextureView,
    solve_pipeline: &wgpu::RenderPipeline,
    solve_bg: &wgpu::BindGroup,
    width: u32,
    height: u32,
    bands: u32,
) {
    let bands = bands.clamp(1, height.max(1));
    for band in 0..bands {
        let y0 = band * height / bands;
        let y1 = (band + 1) * height / bands;
        if y1 <= y0 {
            continue;
        }
        let load = if band == 0 {
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
        } else {
            wgpu::LoadOp::Load
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("solve-band-enc"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("solve-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: mu_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(solve_pipeline);
            pass.set_bind_group(0, solve_bg, &[]);
            pass.set_scissor_rect(0, y0, width, y1 - y0);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
        // Let the GPU drain between chunks so the OS watchdog sees it yield.
        device.poll(wgpu::Maintain::Wait);
    }
}

/// Render one frame to an RGBA8 (sRGB-encoded) buffer, tightly packed
/// (`width * height * 4` bytes, row-major, top-left origin). The solver tier is
/// chosen from the view's zoom depth (all powers have a tier-B kernel).
pub fn render_to_rgba(
    width: u32,
    height: u32,
    view: &ViewState,
    params: &RenderParams,
    palette: &Palette,
) -> Vec<u8> {
    // Formula/power-aware tier pick: maps without a tier-B kernel stay on tier A,
    // non-integer powers switch to tier B early (f32 direct is fuzzy for them),
    // everything else follows zoom depth. See reference::select_tier.
    let tier = select_tier(
        params.formula,
        view.zoom_log10(),
        f64::from(params.p_re),
        f64::from(params.p_im),
    );
    render_to_rgba_tier(width, height, view, params, palette, tier)
}

/// As [`render_to_rgba`], but with an explicit solver tier. Used by tests that
/// compare tier B (perturbation) against tier A (direct) at the same view.
pub fn render_to_rgba_tier(
    width: u32,
    height: u32,
    view: &ViewState,
    params: &RenderParams,
    palette: &Palette,
    tier: Tier,
) -> Vec<u8> {
    assert!(width > 0 && height > 0);

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("no suitable GPU adapter (headless)");
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("headless-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("device");

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("headless-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let mu_texture = create_mu_texture(&device, width, height);
    let mu_view = mu_texture.create_view(&wgpu::TextureViewDescriptor::default());

    let lut = create_lut(&device, &queue, palette);
    let lut_view = lut.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = lut_sampler(&device);

    // Tier B: compute the high-precision reference orbit at the view centre and
    // upload it (Z_n and Z_n^p) as double-float quads; tier A uses dummy
    // 1-element buffers (bound but unread).
    // Tier C: compute series-approximation coefficients (integer p) so the GPU
    // can skip the near-uniform early iterations. None for shallow zoom or
    // fractional/complex p (plain tier B runs).
    let ref_choice = crate::reference::select_reference(
        &view.center,
        view.scale.to_f64(),
        width,
        height,
        params.max_iter as usize,
        (params.bailout * params.bailout) as f64,
        params.p_re as f64,
        params.p_im as f64,
        params.formula,
    );
    let (ref_quads, pow_quads, sa) = match tier {
        Tier::Perturb => {
            let orbit = ReferenceOrbit::compute(
                &ref_choice.point,
                params.max_iter as usize,
                params.p_re as f64,
                params.p_im as f64,
                params.formula,
            );
            let sa = SeriesApprox::for_view(
                &orbit,
                params.p_re as f64,
                params.p_im as f64,
                view.scale.to_f64(),
                width,
                height,
                params.formula,
                ref_choice.center_off_re,
                ref_choice.center_off_im,
            );
            (
                orbit.as_df_quads(),
                orbit.second_buffer_quads(params.formula),
                sa,
            )
        }
        Tier::Direct => (vec![[0.0f32; 4]], vec![[0.0f32; 4]], None),
    };
    let ref_len = match tier {
        Tier::Perturb => ref_quads.len() as u32,
        Tier::Direct => 0,
    };
    let ref_buffer = create_ref_buffer(&device, ref_quads.len());
    queue.write_buffer(&ref_buffer, 0, bytemuck::cast_slice(&ref_quads));
    let ref_pow_buffer = create_ref_buffer(&device, pow_quads.len());
    queue.write_buffer(&ref_pow_buffer, 0, bytemuck::cast_slice(&pow_quads));

    let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("uniforms"),
        size: std::mem::size_of::<Uniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &uniform_buffer,
        0,
        bytemuck::bytes_of(&Uniforms::build(
            view,
            params,
            width,
            height,
            tier,
            ref_len,
            sa.as_ref(),
            [ref_choice.center_off_re, ref_choice.center_off_im],
        )),
    );

    // --- solve pass: uniforms + reference -> mu texture ---
    let solve_bgl = solve_bind_group_layout(&device);
    let solve_bg = solve_bind_group(
        &device,
        &solve_bgl,
        &uniform_buffer,
        &ref_buffer,
        &ref_pow_buffer,
    );
    let solve_pipeline = build_solve_pipeline(&device, &solve_bgl);

    // --- shade pass: uniforms + mu + lut -> colour ---
    let shade_bgl = shade_bind_group_layout(&device);
    let shade_bg = shade_bind_group(
        &device,
        &shade_bgl,
        &uniform_buffer,
        &mu_view,
        &lut_view,
        &sampler,
    );
    let shade_pipeline = build_shade_pipeline(&device, &shade_bgl, format);

    // Readback buffer with 256-byte row alignment.
    let bpp = 4u32;
    let unpadded_bpr = width * bpp;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded_bpr * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    // Solve pass, chunked across bands (M8 TDR mitigation); bit-identical to a
    // single dispatch. Runs in its own submits before the shade pass.
    run_banded_solve(
        &device,
        &queue,
        &mu_view,
        &solve_pipeline,
        &solve_bg,
        width,
        height,
        SOLVE_BANDS,
    );

    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("enc") });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shade-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&shade_pipeline);
        pass.set_bind_group(0, &shade_bg, &[]);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        wgpu::ImageCopyTexture {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::ImageCopyBuffer {
            buffer: &readback,
            layout: wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().expect("map channel").expect("map failed");

    let mapped = slice.get_mapped_range();
    let mut out = Vec::with_capacity((width * height * bpp) as usize);
    for row in 0..height {
        let start = (row * padded_bpr) as usize;
        out.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
    }
    drop(mapped);
    readback.unmap();
    out
}

/// Run only the solve pass at an explicit tier and read back the raw `mu`
/// texture as `width * height` `f32` values (row-major, top-left origin). Used
/// by numerics tests to compare the GPU perturbation solver's smooth iteration
/// count against a high-precision CPU oracle (SPEC 14). Interior pixels carry
/// the `MU_INTERIOR` sentinel (~1e30). Series approximation is **off** (plain
/// tier B); use [`render_mu_tier_sa`] for the tier-C (SA-seeded) path.
pub fn render_mu_tier(
    width: u32,
    height: u32,
    view: &ViewState,
    params: &RenderParams,
    tier: Tier,
) -> Vec<f32> {
    render_rg_tier_opt(width, height, view, params, tier, false, 1)
        .into_iter()
        .map(|p| p[0])
        .collect()
}

/// Run the solve pass and read back both channels of the `mu` target as
/// `width * height` `[mu, de_px]` pairs (row-major, top-left origin). Used by the
/// M8 distance-estimation test to validate the DE channel against a CPU oracle.
/// The caller must set `params.de_shading` to populate the DE channel.
pub fn render_rg_tier(
    width: u32,
    height: u32,
    view: &ViewState,
    params: &RenderParams,
    tier: Tier,
) -> Vec<[f32; 2]> {
    render_rg_tier_opt(width, height, view, params, tier, false, 1)
        .into_iter()
        .map(|p| [p[0], p[1]])
        .collect()
}

/// Run the solve pass with the Pauldelbrot glitch flag reported (mu target `.z`,
/// SPEC 3.4) and count the glitched pixels. Rebasing normally keeps this ~0 on a
/// well-referenced deep view; set `params.no_rebase` to provoke glitches and
/// confirm the counter rises. Series approximation is off (plain tier B).
pub fn render_glitch_count_tier(
    width: u32,
    height: u32,
    view: &ViewState,
    params: &RenderParams,
    tier: Tier,
) -> usize {
    let p = RenderParams {
        glitch_report: true,
        // DE shares no channel with the glitch flag (.z), but keep the run clean.
        de_shading: false,
        ..*params
    };
    render_rg_tier_opt(width, height, view, &p, tier, false, 1)
        .into_iter()
        .filter(|px| px[2] > 0.5)
        .count()
}

/// As [`render_mu_tier`], but the solve pass is split into `bands` horizontal
/// bands, each dispatched and submitted separately (M8 TDR iteration chunking,
/// SPEC 7.5). Bounds the per-submit GPU cost so the Windows watchdog does not
/// reset the device on deep/high-iter frames; the per-pixel math is unchanged,
/// so the result is bit-identical to the single-dispatch [`render_mu_tier`].
pub fn render_mu_tier_chunked(
    width: u32,
    height: u32,
    view: &ViewState,
    params: &RenderParams,
    tier: Tier,
    bands: u32,
) -> Vec<f32> {
    render_rg_tier_opt(width, height, view, params, tier, false, bands.max(1))
        .into_iter()
        .map(|p| p[0])
        .collect()
}

/// As [`render_mu_tier`], but with series approximation **on** (tier C, integer
/// p, SPEC 3.5): the GPU seeds each pixel's delta from the truncated series at
/// `n_skip` and iterates from there. Used to validate that the SA-seeded result
/// matches both the plain tier-B result and the high-precision oracle.
pub fn render_mu_tier_sa(
    width: u32,
    height: u32,
    view: &ViewState,
    params: &RenderParams,
    tier: Tier,
) -> Vec<f32> {
    render_rg_tier_opt(width, height, view, params, tier, true, 1)
        .into_iter()
        .map(|p| p[0])
        .collect()
}

fn render_rg_tier_opt(
    width: u32,
    height: u32,
    view: &ViewState,
    params: &RenderParams,
    tier: Tier,
    use_sa: bool,
    bands: u32,
) -> Vec<[f32; 4]> {
    assert!(width > 0 && height > 0);

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("no suitable GPU adapter (headless)");
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("headless-mu-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("device");

    // mu render target (r32float), readable back to the host.
    let mu_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("headless-mu"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: MU_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let mu_view = mu_texture.create_view(&wgpu::TextureViewDescriptor::default());

    let ref_choice = crate::reference::select_reference(
        &view.center,
        view.scale.to_f64(),
        width,
        height,
        params.max_iter as usize,
        (params.bailout * params.bailout) as f64,
        params.p_re as f64,
        params.p_im as f64,
        params.formula,
    );
    let (ref_quads, pow_quads, sa) = match tier {
        Tier::Perturb => {
            let orbit = ReferenceOrbit::compute(
                &ref_choice.point,
                params.max_iter as usize,
                params.p_re as f64,
                params.p_im as f64,
                params.formula,
            );
            let sa = if use_sa {
                SeriesApprox::for_view(
                    &orbit,
                    params.p_re as f64,
                    params.p_im as f64,
                    view.scale.to_f64(),
                    width,
                    height,
                    params.formula,
                    ref_choice.center_off_re,
                    ref_choice.center_off_im,
                )
            } else {
                None
            };
            (
                orbit.as_df_quads(),
                orbit.second_buffer_quads(params.formula),
                sa,
            )
        }
        Tier::Direct => (vec![[0.0f32; 4]], vec![[0.0f32; 4]], None),
    };
    let ref_len = match tier {
        Tier::Perturb => ref_quads.len() as u32,
        Tier::Direct => 0,
    };
    let ref_buffer = create_ref_buffer(&device, ref_quads.len());
    queue.write_buffer(&ref_buffer, 0, bytemuck::cast_slice(&ref_quads));
    let ref_pow_buffer = create_ref_buffer(&device, pow_quads.len());
    queue.write_buffer(&ref_pow_buffer, 0, bytemuck::cast_slice(&pow_quads));

    let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("uniforms"),
        size: std::mem::size_of::<Uniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &uniform_buffer,
        0,
        bytemuck::bytes_of(&Uniforms::build(
            view,
            params,
            width,
            height,
            tier,
            ref_len,
            sa.as_ref(),
            [ref_choice.center_off_re, ref_choice.center_off_im],
        )),
    );

    let solve_bgl = solve_bind_group_layout(&device);
    let solve_bg = solve_bind_group(
        &device,
        &solve_bgl,
        &uniform_buffer,
        &ref_buffer,
        &ref_pow_buffer,
    );
    let solve_pipeline = build_solve_pipeline(&device, &solve_bgl);

    // Readback buffer with 256-byte row alignment (mu target is rgba32, 16 bytes:
    // mu, de, glitch, unused).
    let bpp = std::mem::size_of::<[f32; 4]>() as u32;
    let unpadded_bpr = width * bpp;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mu-readback"),
        size: (padded_bpr * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    // TDR iteration chunking (M8, SPEC 7.5): dispatch the solve as `bands`
    // horizontal strips, each in its own command buffer + submit, so no single
    // GPU operation runs long enough to trip the Windows watchdog. Bands write
    // disjoint pixels (scissor), so only the first clears the target and the
    // rest load; the per-pixel math is unchanged (bit-identical to one band).
    run_banded_solve(
        &device,
        &queue,
        &mu_view,
        &solve_pipeline,
        &solve_bg,
        width,
        height,
        bands,
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mu-copy-enc"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::ImageCopyTexture {
            texture: &mu_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::ImageCopyBuffer {
            buffer: &readback,
            layout: wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().expect("map channel").expect("map failed");

    let mapped = slice.get_mapped_range();
    let mut out = Vec::with_capacity((width * height) as usize);
    for row in 0..height {
        let start = (row * padded_bpr) as usize;
        let row_bytes = &mapped[start..start + unpadded_bpr as usize];
        out.extend_from_slice(bytemuck::cast_slice::<u8, [f32; 4]>(row_bytes));
    }
    drop(mapped);
    readback.unmap();
    out
}
