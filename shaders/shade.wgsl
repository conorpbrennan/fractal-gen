// Shade pass: map the mu texture (written by solve.wgsl) to colour via the 1D
// palette LUT. Runs every frame so palette cycling (color_offset) and palette
// edits are free -- they never trigger a re-solve of the fractal (SPEC 6).

struct Uniforms {
    center: vec2<f32>,
    resolution: vec2<f32>,
    scale: f32,
    scale_lo: f32,
    max_iter: f32,
    bailout2: f32,
    color_offset: f32,      // palette cycling offset
    color_density: f32,     // palette repeats per iteration unit
    tier: f32,
    ref_len: f32,
    scale_exp: i32,
    p_re: f32,
    p_im: f32,
    de_shading: f32,        // 0 = off; !=0 applies distance-estimate boundary shading
};

@group(0) @binding(0) var<uniform> u: Uniforms;
// mu target is Rgba32Float: .x = smooth iteration count, .y = exterior distance
// estimate in pixels (M8), .z = Pauldelbrot glitch flag (debug, ignored here).
@group(0) @binding(1) var mu_tex: texture_2d<f32>;
@group(0) @binding(2) var lut: texture_1d<f32>;
@group(0) @binding(3) var lut_smp: sampler;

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

// Any mu at or above this is a sentinel (interior, or a glitch flag in M3.4),
// never a real smooth iteration count. Rendered as interior colour.
const MU_SENTINEL_MIN: f32 = 0.5e30;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // 1:1 pixel read of the mu target (nearest; rg32float is unfilterable).
    let coord = vec2<i32>(i32(in.pos.x), i32(in.pos.y));
    let texel = textureLoad(mu_tex, coord, 0);
    let mu = texel.x;
    let de_px = texel.y;

    if (mu >= MU_SENTINEL_MIN) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let uacc = fract(mu * u.color_density + u.color_offset);
    var col = textureSampleLevel(lut, lut_smp, uacc, 0.0);
    // Distance-estimate boundary shading (M8): darken pixels within ~1px of the
    // set boundary for anti-aliased, filament-enhanced edges. de_px == 0 (DE off
    // or the complex kernel) leaves the pixel unchanged.
    if (u.de_shading != 0.0 && de_px > 0.0) {
        let f = clamp(de_px, 0.0, 1.0);
        col = vec4<f32>(col.rgb * f, col.a);
    }
    return col;
}
