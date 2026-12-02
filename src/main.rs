//! Kosmos — an interactive 3D atlas of the observable universe.

mod data;
mod sky;

use bevy::core_pipeline::{bloom::Bloom, tonemapping::Tonemapping};
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollUnit};
use bevy::math::DVec3;
use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};
use bevy::render::view::NoFrustumCulling;
use bevy::window::PrimaryWindow;
use bevy_egui::{egui, EguiContexts, EguiPlugin};
use data::{Catalog, Kind, Obj, LY_PER_PC, R0_LY};
use egui::{Align2, Color32, FontId, RichText, Stroke};
use sky::{SkyMaterial, SkyUniform};
use std::f32::consts::{FRAC_PI_2, PI};

/// Camera always sits this many render units from the focus; the world is
/// rescaled instead, so every zoom level keeps full float precision.
const ORBIT: f32 = 10.0;
const SKY_DIST: f64 = 1e-7;
const MIN_DIST: f64 = 0.02;
const MAX_DIST: f64 = 2.5e11;

fn main() {
    let cli = Cli::parse();
    let data_dir = std::env::current_dir().unwrap_or_default().join("data");
    let t0 = std::time::Instant::now();
    let cat = data::load(&data_dir).unwrap_or_else(|e| {
        eprintln!("Could not load catalogs: {e}\nRun ./fetch_data.sh first.");
        std::process::exit(1);
    });
    let count = |k: Kind| cat.objs.iter().filter(|o| o.kind == k).count();
    println!(
        "Loaded {} stars, {} galaxies, {} nebulae, {} clusters, {} black holes, {} structures, {} constellations in {:.2?}",
        count(Kind::Star), count(Kind::Galaxy), count(Kind::Nebula), count(Kind::Cluster),
        count(Kind::BlackHole), count(Kind::Structure), cat.constellations.len(), t0.elapsed()
    );

    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Kosmos — Atlas of the Universe".into(),
                resolution: (1600.0_f32, 960.0_f32).into(),
                ..default()
            }),
            ..default()
        }))
        .add_plugins(EguiPlugin { enable_multipass_for_primary_context: false })
        .add_plugins(MaterialPlugin::<SkyMaterial>::default())
        .insert_resource(ClearColor(Color::BLACK))
        .insert_resource(Index::new(&cat))
        .insert_resource(Cat(cat))
        .insert_resource(Nav::preset(1))
        .insert_resource(UiState::default())
        .insert_resource(cli)
        .add_systems(Startup, setup)
        .add_systems(Update, (ui, controls, animate, apply_view, gizmos, cli_driver).chain());
    bevy::asset::load_internal_asset!(app, sky::SHADER, "../assets/sky.wgsl", Shader::from_wgsl);
    app.run();
}

// ------------------------------------------------------------- resources ---

#[derive(Resource)]
struct Cat(Catalog);

/// Precomputed lookups over the catalogue.
#[derive(Resource)]
struct Index {
    labels: Vec<usize>,
    milky_way: usize,
    sun: usize,
}

impl Index {
    fn new(c: &Catalog) -> Self {
        let find = |n: &str| c.objs.iter().position(|o| o.name == n).unwrap_or(0);
        Self {
            labels: (0..c.objs.len()).filter(|&i| c.objs[i].named).collect(),
            milky_way: find("Milky Way"),
            sun: find("Sun"),
        }
    }
}

#[derive(Resource, Clone)]
struct Nav {
    focus: DVec3,
    dist: f64,
    yaw: f32,
    pitch: f32,
    fov: f32,
    sky: bool,
    fly: Option<Fly>,
    orbit_drift: bool,
}

#[derive(Clone)]
struct Fly {
    from: Box<Nav>,
    to: Box<Nav>,
    t: f32,
    dur: f32,
    bump: f64,
}

struct Preset {
    name: &'static str,
    hint: &'static str,
    focus: DVec3,
    dist: f64,
    yaw: f32,
    pitch: f32,
    sky: bool,
}

const PRESETS: [Preset; 7] = [
    Preset { name: "Night sky from Earth", hint: "constellations as we see them", focus: DVec3::ZERO, dist: SKY_DIST, yaw: 2.6, pitch: 0.25, sky: true },
    Preset { name: "Nearest stars", hint: "within 20 ly", focus: DVec3::ZERO, dist: 28.0, yaw: 0.8, pitch: 0.45, sky: false },
    Preset { name: "Stellar neighbourhood", hint: "1,000 ly", focus: DVec3::ZERO, dist: 1_400.0, yaw: 0.8, pitch: 0.5, sky: false },
    Preset { name: "The Milky Way", hint: "100,000 ly", focus: DVec3::new(R0_LY, 0.0, 0.0), dist: 1.25e5, yaw: 2.9, pitch: 0.95, sky: false },
    Preset { name: "Local Group", hint: "10 million ly", focus: DVec3::new(-3.0e5, -2.0e5, -6.0e5), dist: 7.0e6, yaw: 1.2, pitch: 0.35, sky: false },
    Preset { name: "Laniakea & neighbours", hint: "500 million ly", focus: DVec3::ZERO, dist: 6.0e8, yaw: 0.6, pitch: 0.3, sky: false },
    Preset { name: "Observable universe", hint: "93 billion ly", focus: DVec3::ZERO, dist: 1.4e11, yaw: 0.6, pitch: 0.3, sky: false },
];

impl Nav {
    fn preset(i: usize) -> Self {
        let p = &PRESETS[i];
        Nav { focus: p.focus, dist: p.dist, yaw: p.yaw, pitch: p.pitch, fov: if p.sky { 75f32 } else { 55.0 }.to_radians(), sky: p.sky, fly: None, orbit_drift: false }
    }
    /// Unit vector from the focus toward the camera (render axes).
    fn dir(&self) -> Vec3 {
        Vec3::new(self.pitch.cos() * self.yaw.cos(), self.pitch.sin(), self.pitch.cos() * self.yaw.sin())
    }
    fn scale(&self) -> f64 {
        ORBIT as f64 / self.dist
    }
    /// Camera position relative to the focus, ly.
    fn cam_rel(&self) -> DVec3 {
        self.dir().as_dvec3() * self.dist
    }
    fn cam_ly(&self) -> DVec3 {
        self.focus + self.cam_rel()
    }
    fn transform(&self) -> Transform {
        Transform::from_translation(self.dir() * ORBIT).looking_at(Vec3::ZERO, Vec3::Y)
    }
    fn limits(&self, exposure: f32) -> (f32, f32) {
        let d = self.dist.max(1.0) as f32;
        // ponytail: deep-sky limit stops growing past ~1 Gly so the local NGC volume does not pile up into one white blob.
        // Stars: deeper as you pull back to ~30 ly, then auto-exposure for the crowded field (only giants stand out).
        let star = 7.0 + exposure + 3.5 * d.min(30.0).log10() - 1.2 * (d / 30.0).max(1.0).log10();
        (star, 8.5 + exposure + 5.0 * (d / 3e5).clamp(1.0, 3e3).log10())
    }
    fn star_fade(&self) -> f32 {
        1.0 - smooth(3e4, 1.2e5, self.dist)
    }
    /// Constellation figures only make sense from Earth; elsewhere only the selected one is drawn.
    fn lines_fade(&self) -> f32 {
        if self.sky { 1.0 } else { 0.0 }
    }
    /// Outside sky mode, stars fade beyond a few viewing distances from the focus so a
    /// zoomed-in map shows the neighbourhood, not the whole catalogue behind it (0 = off).
    fn local_radius(&self) -> f32 {
        if self.sky { 0.0 } else { (self.dist * 3.0) as f32 }
    }
    /// Start an animated flight to `to`, arcing out in scale when the hop is long.
    fn fly_to(&mut self, mut to: Nav) {
        to.fly = None;
        to.orbit_drift = self.orbit_drift;
        let hop = (to.focus - self.focus).length().max(1e-9);
        let bump = (hop * 0.9).ln() - self.dist.max(to.dist).ln();
        let span = (to.dist.ln() - self.dist.ln()).abs() + 2.0 * bump.max(0.0);
        let mut from = self.clone();
        from.fly = None;
        // Shortest way round in yaw.
        let dy = (to.yaw - from.yaw + PI).rem_euclid(2.0 * PI) - PI;
        to.yaw = from.yaw + dy;
        self.fly = Some(Fly { from: Box::new(from), to: Box::new(to), t: 0.0, dur: (1.4 + 0.09 * span as f32).clamp(1.4, 5.5), bump: bump.max(0.0) });
    }
}

/// Edge of the observable universe (CMB last-scattering surface) as seen from the camera:
/// silhouette circle centre, radius and the "up" direction on screen. None when inside it.
fn cmb_silhouette(nav: &Nav) -> Option<(DVec3, f64, DVec3)> {
    let r = data::OBSERVABLE_LY;
    let cam = nav.cam_ly();
    let d = cam.length();
    if nav.sky || d < r * 1.05 {
        return None;
    }
    let n = cam / d;
    let up = (DVec3::Y - n * n.y).normalize();
    Some((n * (r * r / d), r * (1.0 - r * r / (d * d)).sqrt(), up))
}

fn smooth(a: f64, b: f64, x: f64) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    (t * t * (3.0 - 2.0 * t)) as f32
}

#[derive(Default, PartialEq, Clone, Copy)]
enum Hit {
    #[default]
    None,
    Obj(usize),
    Con(usize),
}

#[derive(Resource)]
struct UiState {
    search: String,
    results: Vec<Hit>,
    selected: Hit,
    exposure: f32,
    show: [bool; 8],
    drag: Option<(Vec2, bool)>,
    last_click: f64,
    styled: bool,
}

const L_STARS: usize = 0;
const L_DEEP: usize = 1;
const L_HOLES: usize = 2;
const L_MW: usize = 3;
const L_LINES: usize = 4;
const L_LABELS: usize = 5;
const L_GRID: usize = 6;
const L_STRUCT: usize = 7;
const LAYER_NAMES: [&str; 8] = ["Stars", "Galaxies, nebulae & clusters", "Black holes", "Milky Way model", "Constellation figures", "Labels", "Distance rings", "Superclusters & voids"];

impl Default for UiState {
    fn default() -> Self {
        Self { search: String::new(), results: vec![], selected: Hit::None, exposure: 0.0, show: [true; 8], drag: None, last_click: -1.0, styled: false }
    }
}

#[derive(Resource)]
struct SkyMat(Handle<SkyMaterial>);

#[derive(Component)]
struct Layer(usize);

/// Command line: `--preset N`, `--goto NAME`, `--shot FILE.png` (capture and exit).
#[derive(Resource, Default)]
struct Cli {
    preset: Option<usize>,
    goto: Option<String>,
    shot: Option<String>,
    frame: u32,
}

impl Cli {
    fn parse() -> Self {
        let a: Vec<String> = std::env::args().collect();
        let val = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
        Cli { preset: val("--preset").and_then(|v| v.parse().ok()), goto: val("--goto"), shot: val("--shot"), frame: 0 }
    }
}

// ----------------------------------------------------------------- setup ---

fn setup(mut commands: Commands, cat: Res<Cat>, mut meshes: ResMut<Assets<Mesh>>, mut mats: ResMut<Assets<SkyMaterial>>) {
    let mat = mats.add(SkyMaterial { u: SkyUniform::default() });
    let mut layers: [Vec<sky::Sprite>; 4] = Default::default();
    for o in &cat.0.objs {
        if let Some(s) = sky::sprite_for(o) {
            let l = match o.kind {
                Kind::Star => L_STARS,
                Kind::BlackHole => L_HOLES,
                _ => L_DEEP,
            };
            layers[l].push(s);
        }
    }
    layers[L_MW] = sky::milky_way(240_000);
    for (i, sprites) in layers.iter().enumerate() {
        commands.spawn((Mesh3d(meshes.add(sky::build_mesh(sprites))), MeshMaterial3d(mat.clone()), Transform::IDENTITY, NoFrustumCulling, Layer(i)));
    }
    commands.insert_resource(SkyMat(mat));
    commands.spawn((
        Camera3d::default(),
        Camera { hdr: true, ..default() },
        Tonemapping::TonyMcMapface,
        Bloom { intensity: 0.24, low_frequency_boost: 0.6, ..Bloom::NATURAL },
        Projection::from(PerspectiveProjection { fov: 55f32.to_radians(), near: 0.005, ..default() }),
        Transform::default(),
    ));
}

// -------------------------------------------------------------- per frame ---

/// Same maths as the vertex shader, for labels and picking.
struct Viewer {
    vp: Mat4,
    size: Vec2,
    focal: f32,
    nav: Nav,
    lim: (f32, f32),
}

impl Viewer {
    fn new(nav: &Nav, size: Vec2, exposure: f32) -> Self {
        let proj = Mat4::perspective_infinite_reverse_rh(nav.fov, size.x / size.y.max(1.0), 0.005);
        let vp = proj * nav.transform().compute_matrix().inverse();
        Viewer { vp, size, focal: size.y * 0.5 / (nav.fov * 0.5).tan(), nav: nav.clone(), lim: nav.limits(exposure) }
    }
    fn project(&self, p: DVec3) -> Option<Vec2> {
        let w = ((p - self.nav.focus) * self.nav.scale()).as_vec3();
        let c = self.vp * w.extend(1.0);
        if c.w <= 0.0 {
            return None;
        }
        let n = c.truncate().truncate() / c.w;
        (n.x.abs() < 1.1 && n.y.abs() < 1.1).then(|| Vec2::new((n.x + 1.0) * 0.5 * self.size.x, (1.0 - n.y) * 0.5 * self.size.y))
    }
    fn cam_dist(&self, p: DVec3) -> f64 {
        (p - self.nav.cam_ly()).length().max(1e-7)
    }
    /// log10 brightness above the magnitude limit (≤ 0 → invisible) and radius in px.
    fn appearance(&self, o: &Obj, idx: &Index, i: usize) -> (f32, f32) {
        let d = self.cam_dist(o.pos);
        let m = o.absmag + 5.0 * (d / LY_PER_PC).log10() as f32 - 5.0;
        let lim = if o.kind == Kind::Star { self.lim.0 } else { self.lim.1 };
        let mut b = 0.4 * (lim - m);
        let ang = 0.5 * o.size / d as f32 * self.focal;
        if o.kind == Kind::Star {
            b *= self.nav.star_fade();
            let r = self.nav.local_radius();
            if r > 0.0 {
                b *= 1.0 - smooth(r as f64, 4.0 * r as f64, (o.pos - self.nav.focus).length());
            }
        }
        if i == idx.milky_way && d < 6e5 {
            b = -1.0;
        }
        if matches!(o.kind, Kind::Galaxy | Kind::Nebula | Kind::Cluster) && ang > 0.6 * self.size.x {
            b = -1.0;
        }
        (b, (1.5 + 2.2 * b.max(0.0)).max(ang))
    }
}

fn controls(
    mut nav: ResMut<Nav>,
    mut ui: ResMut<UiState>,
    mut contexts: EguiContexts,
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    window: Query<&Window, With<PrimaryWindow>>,
    time: Res<Time>,
    cat: Res<Cat>,
    idx: Res<Index>,
    mut commands: Commands,
) {
    let ctx = contexts.ctx_mut();
    let over_ui = ctx.is_pointer_over_area() || ctx.wants_pointer_input();
    let typing = ctx.wants_keyboard_input();
    let Ok(win) = window.single() else { return };
    let cursor = win.cursor_position();

    if buttons.just_pressed(MouseButton::Left) && !over_ui {
        ui.drag = cursor.map(|c| (c, false));
    }
    if buttons.pressed(MouseButton::Left) {
        if let Some((start, moved)) = ui.drag.as_mut() {
            if let Some(c) = cursor {
                *moved |= c.distance(*start) > 4.0;
            }
            if *moved && nav.fly.is_none() {
                let k = if nav.sky { -0.0045 * nav.fov / 1.2 } else { 0.005 };
                nav.yaw += motion.delta.x * k;
                nav.pitch = (nav.pitch + motion.delta.y * k).clamp(-FRAC_PI_2 + 0.01, FRAC_PI_2 - 0.01);
            }
        }
    }
    if buttons.just_released(MouseButton::Left) {
        if let (Some((_, false)), Some(c)) = (ui.drag.take(), cursor) {
            let v = Viewer::new(&nav, Vec2::new(win.width(), win.height()), ui.exposure);
            let hit = pick(&cat.0, &idx, &v, c, &ui.show);
            let now = time.elapsed_secs_f64();
            if hit != Hit::None && hit == ui.selected && now - ui.last_click < 0.4 {
                go_to(&mut nav, &cat.0, hit, false);
            }
            ui.last_click = now;
            ui.selected = hit;
        }
        ui.drag = None;
    }

    if !over_ui && scroll.delta.y != 0.0 {
        let y = match scroll.unit {
            MouseScrollUnit::Line => scroll.delta.y,
            MouseScrollUnit::Pixel => scroll.delta.y / 40.0,
        };
        if nav.sky {
            nav.fov = (nav.fov * (-0.1 * y).exp()).clamp(4f32.to_radians(), 110f32.to_radians());
        } else if nav.fly.is_none() {
            nav.dist = (nav.dist * (-0.14 * y as f64).exp()).clamp(MIN_DIST, MAX_DIST);
        }
    }

    if !typing {
        if keys.just_pressed(KeyCode::Escape) {
            ui.selected = Hit::None;
        }
        if keys.just_pressed(KeyCode::KeyF) && ui.selected != Hit::None {
            go_to(&mut nav, &cat.0, ui.selected, false);
        }
        if keys.just_pressed(KeyCode::KeyE) {
            let sel = ui.selected;
            go_to(&mut nav, &cat.0, sel, true);
        }
        for (i, k) in [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3, KeyCode::Digit4, KeyCode::Digit5, KeyCode::Digit6, KeyCode::Digit7].iter().enumerate() {
            if keys.just_pressed(*k) {
                nav.fly_to(Nav::preset(i));
            }
        }
    }
    if keys.just_pressed(KeyCode::F12) {
        let _ = std::fs::create_dir_all("screenshots");
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(format!("screenshots/kosmos-{stamp}.png")));
    }
    if nav.orbit_drift && ui.drag.is_none() {
        nav.yaw += 0.025 * time.delta_secs();
    }
}

/// Fly to an object (or, with `from_earth`, turn Earth's sky toward it).
fn go_to(nav: &mut Nav, cat: &Catalog, hit: Hit, from_earth: bool) {
    let (target, dist) = match hit {
        Hit::None => return,
        Hit::Con(c) => (cat.constellations[c].center, f64::NAN),
        Hit::Obj(i) => {
            let o = &cat.objs[i];
            let d = match o.kind {
                Kind::Star => 30.0,
                Kind::Galaxy => (o.size as f64 * 2.2).max(2.5e4),
                Kind::Nebula | Kind::Cluster => (o.size as f64 * 5.0).max(80.0),
                Kind::BlackHole if o.sub.starts_with("Super") => 1.5e5,
                Kind::BlackHole => 250.0,
                Kind::Structure => o.size as f64 * 2.0,
            };
            (o.pos, d)
        }
    };
    if from_earth || dist.is_nan() {
        // Stand on the Sun and look toward the target.
        let look = -target.normalize_or_zero().as_vec3();
        let mut to = Nav::preset(0);
        to.yaw = look.z.atan2(look.x);
        to.pitch = look.y.clamp(-0.99, 0.99).asin();
        to.fov = nav.fov.max(40f32.to_radians()).min(75f32.to_radians());
        nav.fly_to(to);
    } else {
        let mut to = nav.clone();
        to.focus = target;
        to.dist = dist;
        to.sky = false;
        to.fov = 55f32.to_radians();
        if nav.sky {
            to.pitch = 0.35;
        }
        nav.fly_to(to);
    }
}

fn pick(cat: &Catalog, idx: &Index, v: &Viewer, at: Vec2, show: &[bool; 8]) -> Hit {
    let mut best = (Hit::None, f32::MAX);
    for (i, o) in cat.objs.iter().enumerate() {
        let layer_on = match o.kind {
            Kind::Star => show[L_STARS],
            Kind::BlackHole => show[L_HOLES],
            Kind::Structure => show[L_STRUCT],
            _ => show[L_DEEP],
        };
        if !layer_on {
            continue;
        }
        let Some(p) = v.project(o.pos) else { continue };
        let (b, r) = if o.kind == Kind::Structure { (1.0, structure_radius(v, o).unwrap_or(0.0)) } else { v.appearance(o, idx, i) };
        if b <= 0.05 {
            continue;
        }
        let dpx = p.distance(at);
        let reach = if o.kind == Kind::Structure { 14.0 } else { r.clamp(7.0, 60.0) };
        // Prefer bright things when several sprites overlap the cursor.
        let score = dpx - b * 1.5 - if o.named { 3.0 } else { 0.0 };
        if dpx < reach && score < best.1 {
            best = (Hit::Obj(i), score);
        }
    }
    if best.0 == Hit::None && show[L_LINES] && v.nav.lines_fade() > 0.1 {
        for (c, con) in cat.constellations.iter().enumerate() {
            if v.project(con.center).is_some_and(|p| p.distance(at) < 40.0) {
                return Hit::Con(c);
            }
        }
    }
    best.0
}

fn structure_radius(v: &Viewer, o: &Obj) -> Option<f32> {
    let d = v.cam_dist(o.pos);
    let r = o.size as f64 / 2.0;
    (d > r * 1.05).then(|| ((r / d).asin() as f32) * v.focal)
}

fn animate(mut nav: ResMut<Nav>, time: Res<Time>) {
    let Some(mut f) = nav.fly.take() else { return };
    f.t = (f.t + time.delta_secs() / f.dur).min(1.0);
    let e = { let t = f.t as f64; t * t * (3.0 - 2.0 * t) };
    let (a, b) = (&f.from, &f.to);
    let mut n = (**b).clone();
    n.focus = a.focus.lerp(b.focus, e);
    n.dist = (a.dist.ln() + (b.dist.ln() - a.dist.ln()) * e + f.bump * (std::f64::consts::PI * e).sin()).exp();
    let ef = e as f32;
    n.yaw = a.yaw + (b.yaw - a.yaw) * ef;
    n.pitch = a.pitch + (b.pitch - a.pitch) * ef;
    n.fov = a.fov + (b.fov - a.fov) * ef;
    // Leave sky mode as soon as we move; enter it only on arrival.
    n.sky = if f.t >= 1.0 { b.sky } else { a.sky && b.sky };
    n.orbit_drift = nav.orbit_drift;
    let done = f.t >= 1.0;
    *nav = n;
    if !done {
        nav.fly = Some(f);
    }
}

fn apply_view(
    nav: Res<Nav>,
    ui: Res<UiState>,
    handle: Res<SkyMat>,
    mut mats: ResMut<Assets<SkyMaterial>>,
    mut cam: Query<(&mut Transform, &mut Projection), With<Camera3d>>,
    mut layers: Query<(&Layer, &mut Visibility)>,
) {
    if let Ok((mut t, mut p)) = cam.single_mut() {
        *t = nav.transform();
        if let Projection::Perspective(pp) = p.as_mut() {
            pp.fov = nav.fov;
        }
    }
    let (ls, ld) = nav.limits(ui.exposure);
    if let Some(m) = mats.get_mut(&handle.0) {
        m.u = SkyUniform {
            focus: nav.focus.as_vec3().extend(0.0),
            cam: nav.cam_rel().as_vec3().extend(nav.scale() as f32),
            limits: Vec4::new(ls, ld, 1.0, nav.local_radius()),
            fades: Vec4::new(nav.star_fade(), 1.0 - 0.88 * smooth(1e7, 4e8, nav.dist), 1.0, 0.18 + 0.82 * smooth(3e3, 3e4, nav.cam_ly().length())),
        };
    }
    for (l, mut v) in &mut layers {
        *v = if ui.show[l.0] { Visibility::Visible } else { Visibility::Hidden };
    }
}

fn gizmos(mut g: Gizmos, nav: Res<Nav>, ui: Res<UiState>, cat: Res<Cat>) {
    let s = nav.scale();
    let w = |p: DVec3| ((p - nav.focus) * s).as_vec3();
    let fade = nav.lines_fade();
    if ui.show[L_LINES] {
        for (ci, c) in cat.0.constellations.iter().enumerate() {
            let hi = ui.selected == Hit::Con(ci);
            if !hi && fade < 0.01 {
                continue;
            }
            let col = if hi { LinearRgba::new(0.5, 0.85, 1.6, 0.9) } else { LinearRgba::new(0.22, 0.42, 0.85, 0.42 * fade) };
            for &(a, b) in &c.segs {
                let (pa, pb) = (cat.0.objs[a].pos, cat.0.objs[b].pos);
                if nav.sky {
                    // From Earth, draw on a celestial sphere so lines never cross the camera.
                    g.line(pa.normalize().as_vec3() * 1e3, pb.normalize().as_vec3() * 1e3, col);
                } else {
                    g.line(w(pa), w(pb), col);
                }
            }
        }
    }
    if ui.show[L_GRID] && !nav.sky {
        let k = nav.dist.log10().floor();
        for (j, r) in [10f64.powf(k), 10f64.powf(k + 1.0)].into_iter().filter(|r| *r < data::OBSERVABLE_LY).enumerate() {
            let a = if j == 0 { 0.32 } else { 0.18 };
            g.circle(Isometry3d::new(w(nav.focus), Quat::from_rotation_x(FRAC_PI_2)), (r * s) as f32, LinearRgba::new(0.3, 0.55, 0.9, a)).resolution(160);
        }
    }
    if let Some((c, r, _)) = cmb_silhouette(&nav) {
        let rot = Quat::from_rotation_arc(Vec3::Z, nav.dir());
        g.circle(Isometry3d::new(w(c), rot), (r * s) as f32, LinearRgba::new(1.4, 0.55, 0.3, 0.55)).resolution(256);
    }
    if let Hit::Obj(i) = ui.selected {
        if cat.0.objs[i].kind == Kind::Structure && !nav.sky {
            let o = &cat.0.objs[i];
            g.sphere(Isometry3d::from_translation(w(o.pos)), (o.size as f64 / 2.0 * s) as f32, LinearRgba::new(0.7, 0.5, 1.4, 0.5)).resolution(64);
        }
    }
}

// --------------------------------------------------------------------- UI ---

const ACCENT: Color32 = Color32::from_rgb(142, 197, 255);
const DIM: Color32 = Color32::from_rgb(140, 152, 175);

fn kind_color(k: Kind) -> Color32 {
    match k {
        Kind::Star => Color32::from_rgb(225, 230, 240),
        Kind::Galaxy => Color32::from_rgb(160, 195, 255),
        Kind::Nebula => Color32::from_rgb(255, 150, 185),
        Kind::Cluster => Color32::from_rgb(190, 215, 255),
        Kind::BlackHole => Color32::from_rgb(255, 170, 90),
        Kind::Structure => Color32::from_rgb(200, 160, 255),
    }
}

fn style(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    for (name, path, primary) in [
        ("noto", "/usr/share/fonts/google-noto/NotoSans-Regular.ttf", true),
        ("dejavu", "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf", false),
        ("segoe", "C:\\Windows\\Fonts\\segoeui.ttf", true),
        ("segoesym", "C:\\Windows\\Fonts\\seguisym.ttf", false),
    ] {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(name.into(), egui::FontData::from_owned(bytes).into());
            let fam = fonts.families.entry(egui::FontFamily::Proportional).or_default();
            if primary { fam.insert(0, name.into()) } else { fam.push(name.into()) }
        }
    }
    ctx.set_fonts(fonts);
    let mut v = egui::Visuals::dark();
    v.panel_fill = Color32::from_rgba_unmultiplied(8, 11, 20, 200);
    v.window_fill = Color32::from_rgba_unmultiplied(8, 11, 20, 225);
    v.extreme_bg_color = Color32::from_rgba_unmultiplied(20, 26, 42, 230);
    v.widgets.inactive.weak_bg_fill = Color32::from_rgba_unmultiplied(30, 38, 60, 200);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgba_unmultiplied(45, 60, 95, 220);
    v.selection.bg_fill = Color32::from_rgb(40, 80, 140);
    v.hyperlink_color = ACCENT;
    ctx.set_visuals(v);
    ctx.style_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 6.0);
        s.text_styles.insert(egui::TextStyle::Body, FontId::proportional(14.0));
        s.text_styles.insert(egui::TextStyle::Button, FontId::proportional(14.0));
    });
}

fn panel_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(Color32::from_rgba_unmultiplied(8, 11, 20, 205))
        .inner_margin(egui::Margin::same(16))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(120, 160, 255, 30)))
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(10.0);
    ui.label(RichText::new(title.to_uppercase()).size(11.0).color(DIM).strong());
    ui.add_space(2.0);
}

fn search(cat: &Catalog, q: &str) -> Vec<Hit> {
    let q = q.trim().to_lowercase();
    if q.len() < 2 {
        return vec![];
    }
    let mut hits: Vec<(f32, Hit)> = cat
        .constellations
        .iter()
        .enumerate()
        .filter(|(_, c)| format!("{} {} {}", c.name, c.abbr, c.meaning).to_lowercase().contains(&q))
        .map(|(i, c)| (if c.name.to_lowercase().starts_with(&q) { -60.0 } else { -40.0 }, Hit::Con(i)))
        .collect();
    hits.extend(cat.objs.iter().enumerate().filter(|(_, o)| o.key.contains(&q)).map(|(i, o)| {
        let mut r = o.mag.unwrap_or(15.0);
        if o.named { r -= 30.0 }
        if o.name.to_lowercase().starts_with(&q) { r -= 25.0 }
        if o.name.to_lowercase() == q { r -= 50.0 }
        (r, Hit::Obj(i))
    }));
    hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    hits.into_iter().take(12).map(|h| h.1).collect()
}

fn ui(mut contexts: EguiContexts, mut st: ResMut<UiState>, mut nav: ResMut<Nav>, cat: Res<Cat>, idx: Res<Index>, window: Query<&Window, With<PrimaryWindow>>) {
    let ctx = contexts.ctx_mut();
    if !st.styled {
        style(ctx);
        st.styled = true;
    }
    let cat = &cat.0;
    let Ok(win) = window.single() else { return };
    let st = &mut *st;

    egui::SidePanel::left("nav").resizable(false).exact_width(300.0).frame(panel_frame()).show(ctx, |ui| {
        ui.label(RichText::new("KOSMOS").size(26.0).strong().color(Color32::WHITE).extra_letter_spacing(6.0));
        ui.label(RichText::new("An atlas of the observable universe").size(13.0).color(DIM));
        ui.add_space(12.0);
        let resp = ui.add(egui::TextEdit::singleline(&mut st.search).hint_text("Search stars, galaxies, black holes…").desired_width(f32::INFINITY));
        if resp.changed() {
            st.results = search(cat, &st.search);
        }
        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            if let Some(&h) = st.results.first() {
                st.selected = h;
                go_to(&mut nav, cat, h, false);
            }
        }
        for &h in &st.results.clone() {
            let (name, kind, color) = match h {
                Hit::Obj(i) => (cat.objs[i].name.clone(), cat.objs[i].kind.label().to_string(), kind_color(cat.objs[i].kind)),
                Hit::Con(c) => (cat.constellations[c].name.clone(), "Constellation".to_string(), ACCENT),
                Hit::None => continue,
            };
            let r = ui.selectable_label(st.selected == h, RichText::new(format!("{name}   ")).color(color).append_dim(&kind));
            if r.clicked() {
                st.selected = h;
                go_to(&mut nav, cat, h, false);
            }
        }

        section(ui, "Journey");
        for (i, p) in PRESETS.iter().enumerate() {
            let r = ui.add(egui::Button::new(RichText::new(format!("{}  {}", i + 1, p.name)).append_dim(&format!("   {}", p.hint))).frame(false));
            if r.clicked() {
                nav.fly_to(Nav::preset(i));
            }
        }

        section(ui, "Layers");
        for (i, n) in LAYER_NAMES.iter().enumerate() {
            ui.checkbox(&mut st.show[i], *n);
        }
        section(ui, "View");
        ui.add(egui::Slider::new(&mut st.exposure, -3.0..=6.0).text("Exposure (mag)"));
        ui.checkbox(&mut nav.orbit_drift, "Slow orbit");

        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            ui.label(RichText::new("Data: HYG v4.1 (Hipparcos/Yale/Gliese), OpenNGC, Stellarium modern sky culture — CC BY-SA 4.0. 2MASS Redshift Survey (Huchra et al. 2012, ApJS 199, 26). Distances from redshift use Planck 2018 ΛCDM. Black holes & distances: curated literature values.").size(10.5).color(DIM));
        });
    });

    if st.selected != Hit::None {
        egui::SidePanel::right("info").resizable(false).exact_width(330.0).frame(panel_frame()).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| info_panel(ui, st, &mut nav, cat));
        });
    }

    // HUD
    let readout = if nav.sky {
        format!("Viewing from Earth · field of view {:.0}°", nav.fov.to_degrees())
    } else {
        format!("Viewing distance {} · camera {} from the Sun", data::ly(nav.dist), data::ly(nav.cam_ly().length()))
    };
    egui::Area::new(egui::Id::new("hud")).anchor(Align2::CENTER_BOTTOM, [0.0, -14.0]).interactable(false).show(ctx, |ui| {
        ui.vertical_centered(|ui| {
            ui.label(RichText::new(readout).size(13.0).color(Color32::from_rgb(200, 212, 235)));
            ui.label(RichText::new("drag orbit · scroll zoom · click select · double-click / F fly · E view from Earth · 1–7 journey · F12 screenshot").size(11.0).color(DIM));
        });
    });

    draw_labels(ctx, st, &nav, cat, &idx, Vec2::new(win.width(), win.height()));
}

trait Dim {
    fn append_dim(self, s: &str) -> egui::text::LayoutJob;
}
impl Dim for RichText {
    fn append_dim(self, s: &str) -> egui::text::LayoutJob {
        let mut job = egui::text::LayoutJob::default();
        let style = egui::Style::default();
        self.append_to(&mut job, &style, egui::FontSelection::Default, egui::Align::Center);
        RichText::new(s).size(12.0).color(DIM).append_to(&mut job, &style, egui::FontSelection::Default, egui::Align::Center);
        job
    }
}

fn row(ui: &mut egui::Ui, k: &str, v: impl Into<String>) {
    ui.label(RichText::new(k).color(DIM).size(12.5));
    ui.add(egui::Label::new(RichText::new(v.into()).color(Color32::from_rgb(225, 232, 245))).wrap());
    ui.end_row();
}

fn info_panel(ui: &mut egui::Ui, st: &mut UiState, nav: &mut Nav, cat: &Catalog) {
    match st.selected {
        Hit::Con(c) => {
            let con = &cat.constellations[c];
            ui.label(RichText::new(&con.name).size(24.0).strong().color(Color32::WHITE));
            ui.label(RichText::new(format!("Constellation · {} · “{}”", con.abbr, con.meaning)).color(ACCENT));
            ui.add_space(8.0);
            let stars: std::collections::BTreeSet<usize> = con.segs.iter().flat_map(|&(a, b)| [a, b]).collect();
            let (near, far) = stars.iter().fold((f64::MAX, 0f64), |(n, f), &i| (n.min(cat.objs[i].dist), f.max(cat.objs[i].dist)));
            ui.label(RichText::new(format!(
                "Its {} figure stars lie between {} and {} from us — the shape only exists from Earth's vantage point. Fly out and watch it come apart.",
                stars.len(), data::ly(near), data::ly(far))).color(DIM));
            ui.add_space(8.0);
            egui::Grid::new("con").num_columns(2).spacing([10.0, 4.0]).show(ui, |ui| {
                let mut v: Vec<&Obj> = stars.iter().map(|&i| &cat.objs[i]).collect();
                v.sort_by(|a, b| a.mag.unwrap_or(99.0).total_cmp(&b.mag.unwrap_or(99.0)));
                for o in v.into_iter().take(14) {
                    row(ui, &o.name, format!("{} · m {:.2}", data::ly(o.dist), o.mag.unwrap_or(f32::NAN)));
                }
            });
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if ui.button("View from Earth").clicked() {
                    go_to(nav, cat, st.selected, true);
                }
                if ui.button("Close").clicked() {
                    st.selected = Hit::None;
                }
            });
        }
        Hit::Obj(i) => {
            let o = &cat.objs[i];
            ui.label(RichText::new(&o.name).size(24.0).strong().color(Color32::WHITE));
            let sub = if o.sub.is_empty() { o.kind.label().to_string() } else if o.kind == Kind::Star { format!("Star · spectral type {}", o.sub) } else { o.sub.clone() };
            ui.label(RichText::new(sub).color(kind_color(o.kind)));
            if !o.alt.is_empty() {
                ui.add(egui::Label::new(RichText::new(&o.alt).size(12.0).color(DIM)).wrap());
            }
            ui.add_space(10.0);
            egui::Grid::new("obj").num_columns(2).spacing([12.0, 5.0]).min_col_width(92.0).show(ui, |ui| {
                if !o.con.is_empty() {
                    row(ui, "Constellation", cat.con_names.get(&o.con).cloned().unwrap_or(o.con.clone()));
                }
                if o.dist > 0.0 {
                    row(ui, "Right ascension", data::fmt_ra(o.ra));
                    row(ui, "Declination", data::fmt_dec(o.dec));
                    let (l, b) = data::galactic_lb(o.pos);
                    row(ui, "Galactic l, b", format!("{l:.3}°, {b:+.3}°"));
                    let pc = o.dist / LY_PER_PC;
                    let pcs = if pc > 1e6 { format!("{:.2} Mpc", pc / 1e6) } else if pc > 1e3 { format!("{:.2} kpc", pc / 1e3) } else { format!("{pc:.2} pc") };
                    row(ui, if o.z.is_some_and(|z| z > 0.05) { "Distance (comoving)" } else { "Distance" }, format!("{} ({pcs})", data::ly(o.dist)));
                    if let Some(z) = o.z.filter(|&z| z > 0.01) {
                        row(ui, "Light travel time", format!("{:.2} billion years", data::lookback_gyr(z)));
                    }
                }
                row(ui, "From camera", data::ly((o.pos - nav.cam_ly()).length()));
                if let Some(m) = o.mag {
                    row(ui, "Apparent mag.", format!("{m:.2}"));
                }
                if matches!(o.kind, Kind::Star | Kind::Galaxy | Kind::Cluster | Kind::Nebula) && o.dist > 0.0 {
                    row(ui, "Absolute mag.", format!("{:.2}", o.absmag));
                }
                for (k, v) in &o.notes {
                    row(ui, k, v.clone());
                }
            });
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                if ui.button("Fly to").clicked() {
                    go_to(nav, cat, st.selected, false);
                }
                if o.dist > 0.0 && ui.button("View from Earth").clicked() {
                    go_to(nav, cat, st.selected, true);
                }
                if ui.button("Close").clicked() {
                    st.selected = Hit::None;
                }
            });
        }
        Hit::None => {}
    }
}

fn draw_labels(ctx: &egui::Context, st: &UiState, nav: &Nav, cat: &Catalog, idx: &Index, size: Vec2) {
    let v = Viewer::new(nav, size, st.exposure);
    // Called after the side panels, so this is the free map area: keep labels out of the panels.
    let area = ctx.available_rect();
    let painter = ctx.layer_painter(egui::LayerId::background()).with_clip_rect(area);
    let mut placed: Vec<egui::Rect> = vec![];
    let pos2 = |p: Vec2| egui::pos2(p.x, p.y);

    // Selection reticle.
    match st.selected {
        Hit::Obj(i) => {
            let o = &cat.objs[i];
            if let Some(p) = v.project(o.pos) {
                let r = if o.kind == Kind::Structure { structure_radius(&v, o).unwrap_or(10.0) } else { v.appearance(o, idx, i).1.clamp(6.0, 400.0) } + 6.0;
                painter.circle_stroke(pos2(p), r, Stroke::new(1.5_f32, ACCENT));
            }
        }
        Hit::Con(c) => {
            if let Some(p) = v.project(cat.constellations[c].center) {
                painter.circle_stroke(pos2(p), 30.0, Stroke::new(1.0_f32, ACCENT.gamma_multiply(0.5)));
            }
        }
        Hit::None => {}
    }
    if !st.show[L_LABELS] {
        return;
    }

    let mut cands: Vec<(f32, usize, Vec2, f32)> = vec![];
    for &i in &idx.labels {
        let o = &cat.objs[i];
        let on = match o.kind {
            Kind::Star => st.show[L_STARS],
            Kind::BlackHole => st.show[L_HOLES],
            Kind::Structure => st.show[L_STRUCT],
            _ => st.show[L_DEEP],
        };
        if !on {
            continue;
        }
        let Some(p) = v.project(o.pos) else { continue };
        if o.kind == Kind::Structure {
            let Some(r) = structure_radius(&v, o) else { continue };
            if (18.0..size.y * 0.7).contains(&r) {
                painter.circle_stroke(pos2(p), r, Stroke::new(1.0_f32, kind_color(o.kind).gamma_multiply(0.35)));
                cands.push((3.0 + (r / 100.0).min(2.0), i, p - Vec2::new(0.0, r), 0.0));
            }
            continue;
        }
        let (b, r) = v.appearance(o, idx, i);
        let mut pri = b + match o.kind {
            Kind::BlackHole => 1.2,
            Kind::Galaxy | Kind::Nebula | Kind::Cluster => 0.3,
            _ => 0.0,
        };
        if i == idx.sun && !nav.sky && nav.dist > 2.0 && nav.dist < 3e6 {
            pri = pri.max(0.0) + 6.0; // always show "you are here"
        }
        if i == idx.milky_way && !nav.sky && nav.dist > 6e5 {
            pri = pri.max(0.0) + 6.0;
        }
        if pri > 0.6 {
            cands.push((pri, i, p, r));
        }
    }
    let lf = nav.lines_fade();
    if st.show[L_LINES] && lf > 0.05 {
        for (c, con) in cat.constellations.iter().enumerate() {
            if let Some(p) = v.project(con.center) {
                let txt = con.name.to_uppercase();
                let g = painter.layout_no_wrap(txt, FontId::proportional(11.5), Color32::from_rgba_unmultiplied(120, 165, 255, (150.0 * lf) as u8));
                let rect = egui::Rect::from_center_size(pos2(p), g.size());
                if area.contains_rect(rect) && !placed.iter().any(|r| r.intersects(rect)) {
                    painter.galley(rect.min, g, Color32::WHITE);
                    placed.push(rect.expand(2.0));
                }
                let _ = c;
            }
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (pri, i, p, r) in cands.into_iter().take(400) {
        if placed.len() > 90 {
            break;
        }
        let o = &cat.objs[i];
        let a = (pri.min(2.5) / 2.5 * 200.0 + 55.0) as u8;
        let c = kind_color(o.kind);
        let text = if (i == idx.sun || i == idx.milky_way) && !nav.sky { format!("{} · you are here", o.name) } else { o.name.clone() };
        let g = painter.layout_no_wrap(text, FontId::proportional(if o.kind == Kind::Structure { 13.0 } else { 12.5 }), Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a));
        let off = r.min(30.0) + 5.0;
        let rect = if o.kind == Kind::Structure {
            egui::Rect::from_center_size(egui::pos2(p.x, p.y - 10.0), g.size())
        } else {
            egui::Rect::from_min_size(egui::pos2(p.x + off, p.y - g.size().y / 2.0), g.size())
        };
        if placed.iter().any(|q| q.intersects(rect)) || !area.contains_rect(rect) {
            continue;
        }
        painter.galley(rect.min, g, Color32::WHITE);
        placed.push(rect.expand(3.0));
    }
    if let Some((c, r, up)) = cmb_silhouette(nav) {
        if let Some(p) = v.project(c + up * r) {
            painter.text(pos2(p) + egui::vec2(0.0, -6.0), Align2::CENTER_BOTTOM, "Observable universe · cosmic microwave background, 46.5 Gly", FontId::proportional(13.0), Color32::from_rgba_unmultiplied(255, 150, 110, 200));
        }
    }
    // Distance ring labels.
    if st.show[L_GRID] && !nav.sky {
        let k = nav.dist.log10().floor();
        for r in [10f64.powf(k), 10f64.powf(k + 1.0)].into_iter().filter(|r| *r < data::OBSERVABLE_LY) {
            let edge = nav.focus + DVec3::new(r, 0.0, 0.0) * if nav.dir().x > 0.0 { -1.0 } else { 1.0 };
            if let Some(p) = v.project(edge) {
                painter.text(pos2(p) + egui::vec2(4.0, -8.0), Align2::LEFT_BOTTOM, data::ly(r), FontId::proportional(11.0), Color32::from_rgba_unmultiplied(120, 170, 240, 150));
            }
        }
    }
}

/// `--preset N`, `--goto NAME` and `--shot FILE` for scripted captures.
fn cli_driver(mut cli: ResMut<Cli>, mut nav: ResMut<Nav>, mut ui: ResMut<UiState>, cat: Res<Cat>, mut commands: Commands, mut exit: EventWriter<AppExit>) {
    cli.frame += 1;
    if cli.frame == 2 {
        if let Some(p) = cli.preset {
            *nav = Nav::preset(p.min(PRESETS.len() - 1));
        }
        if let Some(q) = cli.goto.clone() {
            if let Some(&h) = search(&cat.0, &q).first() {
                ui.selected = h;
                go_to(&mut nav, &cat.0, h, false);
                if let Some(f) = nav.fly.take() {
                    *nav = *f.to;
                }
            }
        }
    }
    if let Some(path) = cli.shot.clone() {
        if cli.frame == 90 {
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
        }
        if cli.frame == 130 {
            exit.write(AppExit::Success);
        }
    }
}
