//! GPU sprites: every object is a camera-facing quad whose size and brightness
//! are computed in the vertex shader from its absolute magnitude and its
//! distance to the camera, so one mesh serves every zoom level.

use crate::data::{galactocentric, Kind, Obj, LY_PER_PC};
use bevy::math::DVec3;
use bevy::pbr::{MaterialPipeline, MaterialPipelineKey};
use bevy::prelude::*;
use bevy::render::mesh::{Indices, MeshVertexAttribute, MeshVertexBufferLayoutRef, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::render_resource::{
    AsBindGroup, RenderPipelineDescriptor, ShaderRef, ShaderType, SpecializedMeshPipelineError, VertexFormat,
};

/// x = kind, y = absolute magnitude, z = physical diameter (ly), w = only show beyond this camera distance (ly).
pub const ATTR_PARAMS: MeshVertexAttribute = MeshVertexAttribute::new("SkyParams", 0x5EA5_0001, VertexFormat::Float32x4);

pub const K_STAR: f32 = 0.0;
pub const K_GALAXY: f32 = 1.0;
pub const K_NEBULA: f32 = 2.0;
pub const K_HOLE: f32 = 3.0;
pub const K_CLOUD: f32 = 4.0;

#[derive(ShaderType, Clone, Copy, Default, Debug)]
pub struct SkyUniform {
    /// xyz: focus point (ly).
    pub focus: Vec4,
    /// xyz: camera relative to focus (ly); w: render units per ly.
    pub cam: Vec4,
    /// x: star magnitude limit, y: deep-sky limit, z: brightness, w: star locality radius (ly, 0 = off).
    pub limits: Vec4,
    /// x: star opacity, y: deep-sky brightness scale (1 near, → small at survey scales), z: black holes, w: Milky Way.
    pub fades: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct SkyMaterial {
    #[uniform(0)]
    pub u: SkyUniform,
}

/// Shader is compiled into the binary (see `main`), so no assets folder is needed at runtime.
pub const SHADER: Handle<Shader> = bevy::asset::weak_handle!("6b1f3a52-9d7e-4c1a-8f2b-5e0d7c3a9b41");

impl Material for SkyMaterial {
    fn vertex_shader() -> ShaderRef {
        SHADER.into()
    }
    fn fragment_shader() -> ShaderRef {
        SHADER.into()
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Add
    }
    fn specialize(
        _: &MaterialPipeline<Self>,
        desc: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        desc.vertex.buffers = vec![layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(1),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(2),
            ATTR_PARAMS.at_shader_location(3),
        ])?];
        desc.primitive.cull_mode = None;
        Ok(())
    }
}

/// One sprite: centre (ly), linear colour × base intensity, kind, absmag, diameter, min camera distance.
pub struct Sprite {
    pub pos: Vec3,
    pub color: [f32; 4],
    pub kind: f32,
    pub absmag: f32,
    pub size: f32,
    pub min_cam: f32,
}

pub fn sprite_for(o: &Obj) -> Option<Sprite> {
    let kind = match o.kind {
        Kind::Star => K_STAR,
        Kind::Galaxy => K_GALAXY,
        Kind::Nebula | Kind::Cluster => K_NEBULA,
        Kind::BlackHole => K_HOLE,
        Kind::Structure => return None,
    };
    let [r, g, b] = o.color;
    let mw = o.name == "Milky Way";
    Some(Sprite {
        pos: o.pos.as_vec3(),
        color: [r, g, b, 1.0],
        kind,
        absmag: o.absmag,
        size: o.size,
        // The Milky Way proxy only appears once its particle model is sub-pixel.
        min_cam: if mw { 6.0e5 } else { 0.0 },
    })
}

pub fn build_mesh(sprites: &[Sprite]) -> Mesh {
    let n = sprites.len();
    let (mut pos, mut uv, mut col, mut par) =
        (Vec::with_capacity(n * 4), Vec::with_capacity(n * 4), Vec::with_capacity(n * 4), Vec::with_capacity(n * 4));
    let mut idx = Vec::with_capacity(n * 6);
    for (i, s) in sprites.iter().enumerate() {
        for c in [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]] {
            pos.push(s.pos.to_array());
            uv.push(c);
            col.push(s.color);
            par.push([s.kind, s.absmag, s.size, s.min_cam]);
        }
        let b = (i * 4) as u32;
        idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
        .with_inserted_attribute(ATTR_PARAMS, par)
        .with_inserted_indices(Indices::U32(idx))
}

// ------------------------------------------------------------ Milky Way ---

/// xorshift64* — deterministic, so the galaxy looks the same every launch.
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        (-2.0 * self.f().max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * self.f()).cos()
    }
}

const KPC: f64 = 1000.0 * LY_PER_PC;

/// Spiral arm: Reid et al. 2019 (ApJ 885, 131) Table 2 —
/// β-range (deg), β_kink (deg), R_kink (kpc), pitch below/above kink (deg), width (kpc).
const ARMS: [(&str, f64, f64, f64, f64, f64, f64, f64); 5] = [
    ("Scutum–Centaurus", 0.0, 104.0, 23.0, 4.91, 14.1, 12.1, 0.23),
    ("Sagittarius–Carina", 2.0, 97.0, 24.0, 6.04, 17.1, 1.0, 0.27),
    ("Local (Orion Spur)", -8.0, 34.0, 9.0, 8.26, 11.4, 11.4, 0.31),
    ("Perseus", -23.0, 115.0, 40.0, 8.87, 10.3, 8.7, 0.35),
    ("Norma–Outer", -6.0, 56.0, 18.0, 12.24, -1.0, 19.5, 0.65),
];

fn arm_radius(beta: f64, arm: &(&str, f64, f64, f64, f64, f64, f64, f64)) -> f64 {
    let (_, lo, hi, bk, rk, p_lo, p_hi, _) = *arm;
    // Inside the measured range use Reid's two-pitch fit; beyond it, continue
    // with a generic 12.5° pitch (unmeasured far side of the Galaxy).
    let pitch_at = |b: f64| if b < bk { p_lo } else { p_hi };
    let clamp_b = beta.clamp(lo, hi);
    let mut ln_r = (rk).ln() - (clamp_b - bk).to_radians() * pitch_at(clamp_b).to_radians().tan();
    if beta != clamp_b {
        ln_r -= (beta - clamp_b).to_radians() * 12.5f64.to_radians().tan();
    }
    ln_r.exp()
}

/// Procedural Milky Way: bar/bulge, exponential disc and the five arms above.
/// Each particle stands for a cloud of stars a few hundred ly across.
pub fn milky_way(n: usize) -> Vec<Sprite> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    let bar_angle = 27f64.to_radians(); // near end toward positive longitude
    let sun = DVec3::ZERO;
    let push = |out: &mut Vec<Sprite>, p: DVec3, c: [f32; 3], a: f32, size: f64, keep: f64| {
        // Thin the model out (softly) where the real catalogue stars are.
        let t = ((p.distance(sun) - 400.0) / 2600.0).clamp(0.0, 1.0);
        if keep < t * t * (3.0 - 2.0 * t) {
            out.push(Sprite { pos: p.as_vec3(), color: [c[0], c[1], c[2], a], kind: K_CLOUD, absmag: 0.0, size: size as f32, min_cam: 0.0 });
        }
    };
    let n_bulge = n * 18 / 100;
    let n_disc = n * 30 / 100;
    for _ in 0..n_bulge {
        let (a, b, c) = (rng.gauss() * 1.7 * KPC, rng.gauss() * 0.65 * KPC, rng.gauss() * 0.45 * KPC);
        // Bar frame → galactocentric (x toward Sun, y toward rotation).
        let gx = a * bar_angle.cos() - b * bar_angle.sin();
        let gy = a * bar_angle.sin() + b * bar_angle.cos();
        let p = DVec3::new(crate::data::R0_LY - gx, c - 68.0, -gy);
        let w = rng.f() as f32;
        push(&mut out, p, [1.0, 0.78 + 0.1 * w, 0.52 + 0.1 * w], 0.05, (0.35 + 0.4 * rng.f()) * KPC, rng.f());
    }
    for _ in 0..n_disc {
        let r = -2.6 * KPC * (rng.f().max(1e-9) * rng.f().max(1e-9)).ln();
        if r > 17.0 * KPC {
            continue;
        }
        let beta = rng.f() * std::f64::consts::TAU;
        let h = rng.gauss() * 0.3 * KPC - 68.0;
        let warm = (1.0 - r / (12.0 * KPC)).clamp(0.0, 1.0) as f32;
        push(&mut out, galactocentric(r, beta, h), [0.95, 0.85 + 0.05 * warm, 0.72 + 0.1 * (1.0 - warm)], 0.022, (0.3 + 0.3 * rng.f()) * KPC, rng.f());
    }
    let n_arm = n.saturating_sub(n_bulge + n_disc);
    let weights = [1.0, 0.7, 0.35, 1.0, 0.75];
    let wsum: f64 = weights.iter().sum();
    for i in 0..n_arm {
        let mut pick = rng.f() * wsum;
        let k = weights.iter().position(|w| { pick -= w; pick < 0.0 }).unwrap_or(0);
        let arm = &ARMS[k];
        // Extend measured segments around the Galaxy (Local arm is a short spur).
        let (lo, hi) = if k == 2 { (arm.1 - 25.0, arm.2 + 20.0) } else { (arm.1 - 140.0, arm.2 + 170.0) };
        let beta = lo + (hi - lo) * rng.f();
        let r = arm_radius(beta, arm) * KPC;
        if !(2.6 * KPC..18.0 * KPC).contains(&r) {
            continue;
        }
        let width = arm.7 * KPC * 1.6;
        let r = r + rng.gauss() * width;
        let b = beta.to_radians() + rng.gauss() * width / r * 0.5;
        let h = rng.gauss() * 0.12 * KPC - 68.0;
        let p = galactocentric(r, b, h);
        if i % 11 == 0 {
            // H II regions: compact pink knots where stars are forming.
            push(&mut out, p, [1.0, 0.38, 0.55], 0.10, (0.06 + 0.1 * rng.f()) * KPC, rng.f());
        } else {
            let t = rng.f() as f32;
            push(&mut out, p, [0.62 + 0.25 * t, 0.74 + 0.15 * t, 1.0], 0.04, (0.15 + 0.25 * rng.f()) * KPC, rng.f());
        }
    }
    out
}
