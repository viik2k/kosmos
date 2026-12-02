#import bevy_pbr::mesh_view_bindings::view

struct SkyUniform {
    focus: vec4<f32>,
    cam: vec4<f32>,
    limits: vec4<f32>,
    fades: vec4<f32>,
};
@group(2) @binding(0) var<uniform> u: SkyUniform;

struct VIn {
    @location(0) center: vec3<f32>,
    @location(1) corner: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) params: vec4<f32>, // kind, absmag, diameter (ly), min camera distance (ly)
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) info: vec4<f32>, // kind, brightness (log10 over limit), radius px
};

const LY_PER_PC: f32 = 3.2615638;

@vertex
fn vertex(v: VIn) -> VOut {
    var o: VOut;
    o.uv = v.corner;
    let kind = v.params.x;
    let rel = v.center - u.focus.xyz;
    let d = max(length(rel - u.cam.xyz), 1e-7);
    var clip = view.clip_from_world * vec4<f32>(rel * u.cam.w, 1.0);

    // Apparent magnitude as seen from the camera's actual position.
    let m = v.params.y + 5.0 * log2(d / LY_PER_PC) * 0.30103 - 5.0;
    let lim = select(u.limits.y, u.limits.x, kind < 0.5);
    let b = 0.4 * (lim - m);
    let focal = view.clip_from_view[1][1] * view.viewport.w * 0.5; // px per radian
    let ang = 0.5 * v.params.z / d * focal;                         // angular radius, px
    let vw = view.viewport.w;

    var size = 0.0;
    var alpha = 0.0;
    var inten = 1.0;
    var fade = 1.0;
    if kind < 0.5 {
        alpha = smoothstep(0.0, 0.5, b);
        size = min(1.4 + 2.4 * max(b, 0.0), 26.0);
        inten = 0.55 + 0.75 * clamp(b, 0.0, 5.0);
        fade = u.fades.x;
        if u.limits.w > 0.0 {
            fade *= 1.0 - smoothstep(u.limits.w, 4.0 * u.limits.w, length(rel));
        }
    } else if kind < 2.5 {
        alpha = smoothstep(0.0, 0.7, b);
        // fades.y < 1 at survey scales: tens of thousands of galaxies become fine points so the cosmic web reads.
        let bb = max(b, 0.0) * u.fades.y;
        let pt = min(1.2 + 1.3 * bb, 9.0);
        size = max(pt, ang * 1.15);
        // Spread the light over the disc, and fade out once we're inside it.
        inten = (0.32 + 0.08 * u.fades.y + 0.3 * min(bb, 4.0)) * clamp(4.0 * pt * pt / (size * size), 0.12, 1.0);
        alpha *= 1.0 - smoothstep(0.3, 0.9, ang / vw);
        if v.params.w > 0.0 {
            alpha *= smoothstep(v.params.w * 0.6, v.params.w * 1.4, d);
        }
    } else if kind < 3.5 {
        alpha = smoothstep(0.0, 0.7, b);
        // Shrink the rings at survey scales so they mark black holes without hiding the galaxies.
        size = clamp(6.0 + 2.2 * b, 6.0, 20.0) * (0.45 + 0.55 * u.fades.y);
        inten = 1.6 * (0.5 + 0.5 * u.fades.y);
        fade = u.fades.z;
    } else {
        // Star-cloud particle: constant surface brightness, flux-conserving below 1 px.
        size = ang;
        alpha = clamp(size * size, 0.0, 1.0) * (1.0 - smoothstep(70.0, 320.0, size));
        size = clamp(size, 1.0, 320.0);
        fade = u.fades.w;
    }
    alpha *= fade;
    if alpha < 0.002 || d < 1e-5 {
        o.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0); // outside the clip volume → dropped
        return o;
    }
    clip = vec4<f32>(clip.xy + v.corner * size * 2.0 / view.viewport.zw * clip.w, clip.zw);
    o.clip = clip;
    o.color = vec4<f32>(v.color.rgb * inten * u.limits.z, alpha * v.color.a);
    o.info = vec4<f32>(kind, b, size, 0.0);
    return o;
}

@fragment
fn fragment(i: VOut) -> @location(0) vec4<f32> {
    let r = length(i.uv);
    if r > 1.0 { discard; }
    let kind = i.info.x;
    let b = i.info.y;
    let px = i.info.z;
    var f = 0.0;
    if kind < 0.5 {
        let core = exp(-r * r * 16.0);
        let halo = exp(-r * 5.0) * 0.22;
        let ax = abs(i.uv.x);
        let ay = abs(i.uv.y);
        let spike = (exp(-ay * px * 0.9) * (1.0 - ax) + exp(-ax * px * 0.9) * (1.0 - ay)) * 0.45;
        f = core + halo + spike * smoothstep(2.2, 4.0, b);
    } else if kind < 1.5 {
        f = exp(-r * r * 6.0) * 0.8 + exp(-r * r * 60.0) * 0.7;
    } else if kind < 2.5 {
        f = exp(-r * r * 4.5) * (1.0 - r) * 1.1;
    } else if kind < 3.5 {
        // Photon ring + lensed glow around a dark shadow.
        let ring = exp(-pow((r - 0.48) / 0.07, 2.0));
        let glow = exp(-pow((r - 0.5) / 0.28, 2.0)) * 0.3;
        f = ring + glow;
    } else {
        f = exp(-r * r * 4.0) * (1.0 - r);
    }
    let a = f * i.color.a;
    // Alpha 0 with premultiplied blending = purely additive light.
    return vec4<f32>(i.color.rgb * a, 0.0);
}
