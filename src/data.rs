//! Catalog loading, coordinate frames and cosmology.
//!
//! World frame: heliocentric Galactic coordinates in light-years, mapped onto
//! Bevy's Y-up axes: +X → Galactic centre (l=0°), +Y → north Galactic pole,
//! −Z → l=90° (direction of Galactic rotation).

use bevy::math::DVec3;
use std::collections::HashMap;
use std::path::Path;

pub const LY_PER_PC: f64 = 3.261_563_777;
const H0: f64 = 67.7; // km/s/Mpc, Planck 2018
const OMEGA_M: f64 = 0.31;
const C_KMS: f64 = 299_792.458;
/// Hubble distance c/H0 in light-years.
const HUBBLE_LY: f64 = C_KMS / H0 * 1e6 * LY_PER_PC;
/// Hubble time 1/H0 in Gyr.
const HUBBLE_GYR: f64 = 977.792 / H0;
/// Sun – Galactic centre distance (GRAVITY Collaboration 2019, 8.178 kpc).
pub const R0_LY: f64 = 8178.0 * LY_PER_PC;
/// Comoving radius of the observable universe (particle horizon).
pub const OBSERVABLE_LY: f64 = 46.5e9;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Kind {
    Star,
    Galaxy,
    Nebula,
    Cluster,
    BlackHole,
    Structure,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Star => "Star",
            Kind::Galaxy => "Galaxy",
            Kind::Nebula => "Nebula",
            Kind::Cluster => "Star cluster",
            Kind::BlackHole => "Black hole",
            Kind::Structure => "Large-scale structure",
        }
    }
}

pub struct Obj {
    pub name: String,
    /// Other designations, " · " separated.
    pub alt: String,
    pub kind: Kind,
    /// Spectral type, Hubble type, BH class, structure type…
    pub sub: String,
    pub pos: DVec3,
    pub ra: f64,
    pub dec: f64,
    /// Distance from the Sun, ly (comoving for cosmological objects).
    pub dist: f64,
    pub z: Option<f64>,
    /// Apparent magnitude seen from Earth.
    pub mag: Option<f32>,
    /// Absolute magnitude used for rendering (pseudo-magnitude for black holes).
    pub absmag: f32,
    /// Physical diameter, ly (0 = point source).
    pub size: f32,
    pub color: [f32; 3],
    pub con: String,
    pub notes: Vec<(String, String)>,
    pub named: bool,
    /// Lower-case name + designations, for search.
    pub key: String,
}

pub struct Constellation {
    pub abbr: String,
    pub name: String,
    pub meaning: String,
    pub segs: Vec<(usize, usize)>,
    pub center: DVec3,
}

pub struct Catalog {
    pub objs: Vec<Obj>,
    pub constellations: Vec<Constellation>,
    pub con_names: HashMap<String, String>,
}

// ---------------------------------------------------------------- frames ---

/// ICRS (J2000 equatorial) → Galactic rotation (Hipparcos, ESA 1997).
const EQ_TO_GAL: [[f64; 3]; 3] = [
    [-0.054_875_539_390, -0.873_437_104_725, -0.483_834_991_775],
    [0.494_109_453_633, -0.444_829_594_298, 0.746_982_248_696],
    [-0.867_666_135_681, -0.198_076_389_622, 0.455_983_794_523],
];

fn eq_cart_to_world(e: DVec3) -> DVec3 {
    let m = EQ_TO_GAL;
    let g = DVec3::new(
        m[0][0] * e.x + m[0][1] * e.y + m[0][2] * e.z,
        m[1][0] * e.x + m[1][1] * e.y + m[1][2] * e.z,
        m[2][0] * e.x + m[2][1] * e.y + m[2][2] * e.z,
    );
    DVec3::new(g.x, g.z, -g.y)
}

pub fn radec_to_world(ra_deg: f64, dec_deg: f64, dist: f64) -> DVec3 {
    let (ra, dec) = (ra_deg.to_radians(), dec_deg.to_radians());
    eq_cart_to_world(DVec3::new(dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()) * dist)
}

/// Galactic longitude/latitude (degrees) of a world position.
pub fn galactic_lb(p: DVec3) -> (f64, f64) {
    let r = p.length().max(1e-12);
    ((-p.z).atan2(p.x).to_degrees().rem_euclid(360.0), (p.y / r).asin().to_degrees())
}

/// Galactocentric (R kpc-free, in ly; azimuth β from the Sun direction, increasing
/// with Galactic rotation) → world position. Used by the Milky Way model.
pub fn galactocentric(r: f64, beta: f64, height: f64) -> DVec3 {
    DVec3::new(R0_LY - r * beta.cos(), height, -(r * beta.sin()))
}

// ------------------------------------------------------------- cosmology ---

fn e_of_z(z: f64) -> f64 {
    (OMEGA_M * (1.0 + z).powi(3) + (1.0 - OMEGA_M)).sqrt()
}

fn simpson(z: f64, f: impl Fn(f64) -> f64) -> f64 {
    let n = 2000;
    let h = z / n as f64;
    let s: f64 = (0..=n)
        .map(|i| {
            let w = if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
            w * f(i as f64 * h)
        })
        .sum();
    s * h / 3.0
}

/// Line-of-sight comoving distance in ly (flat ΛCDM, Planck 2018).
pub fn comoving_ly(z: f64) -> f64 {
    HUBBLE_LY * simpson(z, |z| 1.0 / e_of_z(z))
}

/// Light-travel (lookback) time in Gyr.
pub fn lookback_gyr(z: f64) -> f64 {
    HUBBLE_GYR * simpson(z, |z| 1.0 / ((1.0 + z) * e_of_z(z)))
}

// ------------------------------------------------------------ star color ---

/// B−V colour index → effective temperature (Ballesteros 2012).
pub fn bv_to_kelvin(bv: f64) -> f64 {
    4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62))
}

/// Blackbody temperature → linear RGB (Tanner Helland fit, mildly saturated).
pub fn kelvin_to_rgb(k: f64) -> [f32; 3] {
    let t = (k / 100.0).clamp(10.0, 400.0);
    let r = if t <= 66.0 { 255.0 } else { 329.7 * (t - 60.0).powf(-0.1332) };
    let g = if t <= 66.0 { 99.47 * t.ln() - 161.12 } else { 288.12 * (t - 60.0).powf(-0.0755) };
    let b = if t >= 66.0 { 255.0 } else if t <= 19.0 { 0.0 } else { 138.52 * (t - 10.0).ln() - 305.04 };
    let srgb = [r, g, b].map(|c| (c / 255.0).clamp(0.0, 1.0));
    let lin = srgb.map(|c| c.powf(2.2));
    // ponytail: gentle saturation boost so spectral classes read at a glance.
    let l = (lin[0] + lin[1] + lin[2]) / 3.0;
    lin.map(|c| ((l + (c - l) * 1.35).max(0.0) / lin.iter().cloned().fold(0.0, f64::max).max(1e-6)) as f32)
}

// ---------------------------------------------------------------- loading ---

fn greek(abbr: &str) -> String {
    const G: [(&str, &str); 24] = [
        ("Alp", "α"), ("Bet", "β"), ("Gam", "γ"), ("Del", "δ"), ("Eps", "ε"), ("Zet", "ζ"),
        ("Eta", "η"), ("The", "θ"), ("Iot", "ι"), ("Kap", "κ"), ("Lam", "λ"), ("Mu", "μ"),
        ("Nu", "ν"), ("Xi", "ξ"), ("Omi", "ο"), ("Pi", "π"), ("Rho", "ρ"), ("Sig", "σ"),
        ("Tau", "τ"), ("Ups", "υ"), ("Phi", "φ"), ("Chi", "χ"), ("Psi", "ψ"), ("Ome", "ω"),
    ];
    let (base, idx) = abbr.split_once('-').unwrap_or((abbr, ""));
    let sup: String = idx
        .chars()
        .map(|c| match c {
            '1' => '¹', '2' => '²', '3' => '³', '4' => '⁴', '5' => '⁵', c => c,
        })
        .collect();
    G.iter().find(|(a, _)| *a == base).map(|(_, g)| format!("{g}{sup}")).unwrap_or_else(|| abbr.to_string())
}

fn num(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

fn reader(path: &Path, delim: u8) -> Result<(csv::Reader<std::fs::File>, HashMap<String, usize>), String> {
    let mut r = csv::ReaderBuilder::new()
        .delimiter(delim)
        .flexible(true)
        .from_path(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let h = r.headers().map_err(|e| e.to_string())?;
    let idx = h.iter().enumerate().map(|(i, n)| (n.trim().to_string(), i)).collect();
    Ok((r, idx))
}

fn finish(mut o: Obj) -> Obj {
    o.key = format!("{} {}", o.name, o.alt).to_lowercase();
    o
}

fn blank(kind: Kind) -> Obj {
    Obj {
        name: String::new(), alt: String::new(), kind, sub: String::new(), pos: DVec3::ZERO,
        ra: 0.0, dec: 0.0, dist: 0.0, z: None, mag: None, absmag: 0.0, size: 0.0,
        color: [1.0; 3], con: String::new(), notes: vec![], named: false, key: String::new(),
    }
}

fn load_hyg(path: &Path, out: &mut Vec<Obj>, hip_index: &mut HashMap<u32, usize>) -> Result<(), String> {
    let (mut r, h) = reader(path, b',')?;
    let col = |n: &str| h.get(n).copied().ok_or(format!("HYG: missing column {n}"));
    let [id, hip, hd, hr, gl, proper, ra, dec, dist, mag, absmag, spect, ci, x, y, z, bayer, flam, con, lum, var] =
        ["id", "hip", "hd", "hr", "gl", "proper", "ra", "dec", "dist", "mag", "absmag", "spect", "ci", "x", "y",
         "z", "bayer", "flam", "con", "lum", "var"]
            .map(col);
    let (id, hip, hd, hr, gl, proper, ra, dec, dist, mag, absmag, spect, ci, x, y, z, bayer, flam, con, lum, var) =
        (id?, hip?, hd?, hr?, gl?, proper?, ra?, dec?, dist?, mag?, absmag?, spect?, ci?, x?, y?, z?, bayer?,
         flam?, con?, lum?, var?);
    for rec in r.records() {
        let rec = rec.map_err(|e| e.to_string())?;
        let f = |i: usize| rec.get(i).unwrap_or("").trim();
        let Some(d_pc) = num(f(dist)) else { continue };
        if d_pc >= 100_000.0 {
            continue; // HYG marks stars without a usable parallax this way
        }
        let mut o = blank(Kind::Star);
        let pc = DVec3::new(num(f(x)).unwrap_or(0.0), num(f(y)).unwrap_or(0.0), num(f(z)).unwrap_or(0.0));
        o.pos = eq_cart_to_world(pc * LY_PER_PC);
        o.ra = num(f(ra)).unwrap_or(0.0) * 15.0;
        o.dec = num(f(dec)).unwrap_or(0.0);
        o.dist = d_pc * LY_PER_PC;
        o.mag = num(f(mag)).map(|v| v as f32);
        o.absmag = num(f(absmag)).unwrap_or(5.0) as f32;
        o.sub = f(spect).to_string();
        o.con = f(con).to_string();
        let bv = num(f(ci)).unwrap_or(0.65);
        o.color = kelvin_to_rgb(bv_to_kelvin(bv));
        let mut ids = vec![];
        if !f(bayer).is_empty() {
            ids.push(format!("{} {}", greek(f(bayer)), o.con));
        }
        if !f(flam).is_empty() {
            ids.push(format!("{} {}", f(flam), o.con));
        }
        for (p, i) in [("HIP", hip), ("HD", hd), ("HR", hr)] {
            if !f(i).is_empty() {
                ids.push(format!("{p} {}", f(i)));
            }
        }
        if !f(gl).is_empty() {
            ids.push(f(gl).to_string());
        }
        let prop = f(proper);
        if f(id) == "0" {
            o.name = "Sun".into();
            ids.insert(0, "Sol".into());
            o.named = true;
        } else if !prop.is_empty() {
            o.name = prop.to_string();
            o.named = true;
        } else if let Some(first) = ids.first() {
            o.name = first.clone();
            ids.remove(0);
        } else {
            o.name = format!("HYG {}", f(id));
        }
        o.alt = ids.join(" · ");
        if let Some(t) = num(f(ci)).map(bv_to_kelvin) {
            o.notes.push(("Temperature".into(), format!("{:.0} K (from B−V {bv:.2})", t)));
        }
        if let Some(l) = num(f(lum)) {
            o.notes.push(("Luminosity".into(), format!("{} L☉", sig(l))));
        }
        if !f(var).is_empty() {
            o.notes.push(("Variable".into(), f(var).to_string()));
        }
        if let Some(h) = num(f(hip)) {
            hip_index.insert(h as u32, out.len());
        }
        out.push(finish(o));
    }
    Ok(())
}

fn hms(s: &str) -> Option<f64> {
    let neg = s.trim_start().starts_with('-');
    let p: Vec<f64> = s.trim().trim_start_matches(['+', '-']).split(':').filter_map(num).collect();
    let v = p.first()? + p.get(1).unwrap_or(&0.0) / 60.0 + p.get(2).unwrap_or(&0.0) / 3600.0;
    Some(if neg { -v } else { v })
}

/// "NGC0224" / "NGC 224" / "ngc224" → "NGC224".
pub fn norm_id(s: &str) -> String {
    let s: String = s.chars().filter(|c| !c.is_whitespace()).collect::<String>().to_uppercase();
    let split = s.find(|c: char| c.is_ascii_digit()).unwrap_or(s.len());
    let (p, n) = s.split_at(split);
    let n = n.trim_start_matches('0');
    format!("{p}{n}")
}

fn pretty_id(s: &str) -> String {
    let n = norm_id(s);
    let split = n.find(|c: char| c.is_ascii_digit()).unwrap_or(n.len());
    format!("{} {}", &n[..split], &n[split..])
}

/// Rough absolute magnitude from physical size when no photometry exists.
fn absmag_from_size(diam_ly: f64) -> f32 {
    (4.0 - 5.0 * diam_ly.max(1.0).log10()) as f32
}

fn hubble_color(t: &str) -> [f32; 3] {
    let t = t.trim();
    if t.starts_with('E') || t.starts_with("S0") {
        [1.0, 0.78, 0.55] // old red populations
    } else if t.starts_with("Sa") {
        [1.0, 0.86, 0.7]
    } else if t.starts_with('I') || t.starts_with("Sd") || t.starts_with("Sm") {
        [0.62, 0.74, 1.0] // star-forming irregulars
    } else {
        [0.82, 0.86, 1.0]
    }
}

struct Curated {
    messier: HashMap<u32, (f64, String)>,
    extra: Vec<HashMap<String, String>>,
}

fn rows(path: &Path) -> Vec<HashMap<String, String>> {
    let Ok((mut r, h)) = reader(path, b',') else { return vec![] };
    let names: Vec<(String, usize)> = h.into_iter().collect();
    r.records()
        .filter_map(Result::ok)
        .map(|rec| names.iter().map(|(n, i)| (n.clone(), rec.get(*i).unwrap_or("").trim().to_string())).collect())
        .collect()
}

fn load_ngc(path: &Path, cur: &Curated, out: &mut Vec<Obj>) -> Result<(), String> {
    let extra_by_id: HashMap<String, &HashMap<String, String>> =
        cur.extra.iter().map(|r| (norm_id(&r["id"]), r)).collect();
    let (mut r, h) = reader(path, b';')?;
    let g = |rec: &csv::StringRecord, n: &str| h.get(n).and_then(|&i| rec.get(i)).unwrap_or("").trim().to_string();
    for rec in r.records() {
        let rec = rec.map_err(|e| e.to_string())?;
        let ty = g(&rec, "Type");
        let kind = match ty.as_str() {
            "G" | "GPair" | "GTrpl" | "GGroup" => Kind::Galaxy,
            "PN" | "HII" | "EmN" | "RfN" | "Neb" | "SNR" | "Cl+N" => Kind::Nebula,
            "OCl" | "GCl" | "*Ass" => Kind::Cluster,
            _ => continue,
        };
        let (Some(ra), Some(dec)) = (hms(&g(&rec, "RA")), hms(&g(&rec, "Dec"))) else { continue };
        let id = g(&rec, "Name");
        let messier = num(&g(&rec, "M")).map(|m| m as u32);
        let extra = extra_by_id.get(&norm_id(&id));
        let z = num(&g(&rec, "Redshift")).or_else(|| num(&g(&rec, "RadVel")).map(|v| v / C_KMS));
        let curated = messier
            .and_then(|m| cur.messier.get(&m).map(|(d, _)| *d))
            .or_else(|| extra.and_then(|e| num(&e["distance_ly"])));
        let dist = match (curated, z) {
            (Some(d), _) => d,
            (None, Some(z)) if kind == Kind::Galaxy && z >= 0.003 => comoving_ly(z),
            _ => continue, // no trustworthy distance → can't place it in 3D
        };
        let mut o = blank(kind);
        o.ra = ra * 15.0;
        o.dec = dec;
        o.dist = dist;
        o.pos = radec_to_world(o.ra, dec, dist);
        o.z = z.filter(|_| kind == Kind::Galaxy);
        o.con = g(&rec, "Const");
        let vmag = num(&g(&rec, "V-Mag")).or_else(|| num(&g(&rec, "B-Mag")).map(|b| b - 0.8));
        o.mag = vmag.map(|v| v as f32);
        let maj = num(&g(&rec, "MajAx")).unwrap_or(0.0);
        o.size = (dist * (maj / 60.0).to_radians()) as f32;
        o.absmag = vmag
            .map(|m| (m - 5.0 * (dist / LY_PER_PC / 10.0).log10()) as f32)
            .unwrap_or_else(|| absmag_from_size(o.size as f64));
        let hub = g(&rec, "Hubble");
        o.sub = match kind {
            Kind::Galaxy => if hub.is_empty() { ty_name(&ty).into() } else { format!("{} ({hub})", ty_name(&ty)) },
            _ => ty_name(&ty).into(),
        };
        o.color = match ty.as_str() {
            "PN" => [0.45, 1.0, 0.85],
            "HII" | "EmN" | "Cl+N" => [1.0, 0.42, 0.55],
            "RfN" => [0.5, 0.65, 1.0],
            "SNR" => [1.0, 0.6, 0.45],
            "GCl" => [1.0, 0.88, 0.7],
            "OCl" | "*Ass" => [0.75, 0.85, 1.0],
            _ => hubble_color(&hub),
        };
        let common = g(&rec, "Common names");
        let mut alt = vec![];
        if let Some(m) = messier {
            alt.push(format!("M{m}"));
        }
        alt.push(pretty_id(&id));
        alt.extend(g(&rec, "Identifiers").split(',').filter(|s| s.starts_with("PGC") || s.starts_with("UGC")).map(|s| s.trim().to_string()));
        let ename = extra.map(|e| e["name"].clone()).filter(|s| !s.is_empty());
        o.name = if let Some(c) = common.split(',').next().filter(|s| !s.is_empty()) {
            c.trim().to_string()
        } else if let Some(n) = ename {
            n
        } else {
            alt.remove(0)
        };
        o.named = !common.is_empty() || messier.is_some() || extra.is_some();
        o.alt = alt.into_iter().filter(|a| *a != o.name).collect::<Vec<_>>().join(" · ");
        if let Some(z) = o.z {
            o.notes.push(("Redshift".into(), format!("z = {z:.5}  ({:.0} km/s)", z * C_KMS)));
        }
        if o.size > 0.0 {
            o.notes.push(("Diameter".into(), format!("{} ({maj:.1}′ on the sky)", ly(o.size as f64))));
        }
        let src = if curated.is_some() { "curated literature value" } else { "Hubble flow from redshift (Planck18)" };
        o.notes.push(("Distance source".into(), src.into()));
        if let Some((_, note)) = messier.and_then(|m| cur.messier.get(&m)).filter(|(_, n)| !n.is_empty()) {
            o.notes.push(("Note".into(), note.clone()));
        }
        if let Some(n) = extra.map(|e| e.get("note").cloned().unwrap_or_default()).filter(|n| !n.is_empty()) {
            o.notes.push(("Note".into(), n));
        }
        out.push(finish(o));
    }
    Ok(())
}

fn ty_name(t: &str) -> &'static str {
    match t {
        "G" => "Galaxy", "GPair" => "Galaxy pair", "GTrpl" => "Galaxy triplet", "GGroup" => "Galaxy group",
        "PN" => "Planetary nebula", "HII" => "H II region", "EmN" => "Emission nebula", "RfN" => "Reflection nebula",
        "Neb" => "Nebula", "SNR" => "Supernova remnant", "Cl+N" => "Cluster with nebulosity",
        "OCl" => "Open cluster", "GCl" => "Globular cluster", "*Ass" => "Stellar association", _ => "Object",
    }
}

/// Objects in neither NGC.csv nor its addendum that the curated tables provide.
fn load_extra(cur: &Curated, already: &std::collections::HashSet<String>, out: &mut Vec<Obj>) {
    // Messier objects that OpenNGC keeps in its addendum (not downloaded).
    let addendum = [(24, "Sagittarius Star Cloud", 274.20, -18.55, 4.6), (40, "Winnecke 4", 185.55, 58.083, 9.65), (45, "Pleiades", 56.75, 24.1167, 1.6)];
    for (m, name, ra, dec, v) in addendum {
        let Some((d, note)) = cur.messier.get(&m) else { continue };
        let mut o = blank(if m == 40 { Kind::Star } else { Kind::Cluster });
        (o.name, o.alt, o.ra, o.dec, o.dist, o.mag) = (name.into(), format!("M{m}"), ra, dec, *d, Some(v));
        o.pos = radec_to_world(ra, dec, *d);
        o.absmag = (v as f64 - 5.0 * (d / LY_PER_PC / 10.0).log10()) as f32;
        o.size = if m == 45 { 43.0 } else { 0.0 };
        o.sub = if m == 40 { "Double star".into() } else { "Open cluster".into() };
        o.color = [0.6, 0.75, 1.0];
        o.named = true;
        if !note.is_empty() {
            o.notes.push(("Note".into(), note.clone()));
        }
        out.push(finish(o));
    }
    for e in &cur.extra {
        if already.contains(&norm_id(&e["id"])) {
            continue;
        }
        let (Some(ra), Some(dec), Some(d)) = (num(&e["ra_deg"]), num(&e["dec_deg"]), num(&e["distance_ly"])) else { continue };
        let ty = e.get("type").map(String::as_str).unwrap_or("");
        let kind = match ty {
            "galaxy" | "dwarf" => Kind::Galaxy,
            "globular" | "open" => Kind::Cluster,
            _ => Kind::Nebula,
        };
        let mut o = blank(kind);
        o.name = if e["name"].is_empty() { e["id"].clone() } else { e["name"].clone() };
        o.alt = if e["name"].is_empty() { String::new() } else { e["id"].clone() };
        (o.ra, o.dec, o.dist) = (ra, dec, d);
        o.pos = radec_to_world(ra, dec, d);
        o.size = num(e.get("diameter_ly").map(String::as_str).unwrap_or("")).unwrap_or(0.0) as f32;
        let v = e.get("vmag").and_then(|s| num(s));
        o.mag = v.map(|v| v as f32);
        o.absmag = v.map(|v| (v - 5.0 * (d / LY_PER_PC / 10.0).log10()) as f32).unwrap_or_else(|| absmag_from_size(o.size as f64));
        o.sub = match ty {
            "dwarf" => "Dwarf galaxy", "galaxy" => "Galaxy", "globular" => "Globular cluster", "open" => "Open cluster",
            "planetary" => "Planetary nebula", "snr" => "Supernova remnant", _ => "Nebula",
        }
        .into();
        o.color = match ty {
            "dwarf" => [0.9, 0.85, 0.8],
            "galaxy" => [0.8, 0.85, 1.0],
            "globular" => [1.0, 0.88, 0.7],
            "planetary" => [0.45, 1.0, 0.85],
            "snr" => [1.0, 0.6, 0.45],
            "open" => [0.75, 0.85, 1.0],
            _ => [1.0, 0.45, 0.6],
        };
        o.named = true;
        if o.size > 0.0 {
            o.notes.push(("Diameter".into(), ly(o.size as f64)));
        }
        if let Some(n) = e.get("note").filter(|n| !n.is_empty()) {
            o.notes.push(("Note".into(), n.clone()));
        }
        out.push(finish(o));
    }
}

fn load_black_holes(path: &Path, out: &mut Vec<Obj>) {
    for r in rows(path) {
        let (Some(ra), Some(dec)) = (num(&r["ra_deg"]), num(&r["dec_deg"])) else { continue };
        let z = num(&r["redshift"]);
        let Some(d) = num(&r["distance_ly"]).or_else(|| z.map(comoving_ly)) else { continue };
        let mass = num(&r["mass_msun"]).unwrap_or(10.0);
        let mut o = blank(Kind::BlackHole);
        (o.name, o.ra, o.dec, o.dist, o.z) = (r["name"].clone(), ra, dec, d, z);
        o.pos = radec_to_world(ra, dec, d);
        o.con = r.get("constellation").cloned().unwrap_or_default();
        let class = r["kind"].as_str();
        o.sub = match class {
            "smbh" => "Supermassive black hole",
            "imbh" => "Intermediate-mass black hole",
            _ => "Stellar-mass black hole",
        }
        .into();
        // Pseudo-magnitudes: make the map show stellar BHs at Galactic scale,
        // SMBHs out to cosmological scale. Not a physical luminosity.
        o.absmag = match class {
            "smbh" => (-14.0 - 2.0 * (mass / 1e6).max(1.0).log10()) as f32,
            "imbh" => -12.0,
            _ => -10.0,
        };
        o.color = [1.0, 0.62, 0.25];
        o.named = true;
        o.notes.push(("Mass".into(), format!("{} M☉", sig(mass))));
        let rs_km = 2.953_25 * mass;
        o.notes.push((
            "Event horizon".into(),
            if rs_km < 1.496e8 * 0.05 {
                format!("Schwarzschild radius {} km", sig(rs_km))
            } else {
                format!("Schwarzschild radius {} AU", sig(rs_km / 1.495_978_7e8))
            },
        ));
        if !r["host"].is_empty() {
            o.notes.push(("Host".into(), r["host"].clone()));
        }
        if let Some(z) = z {
            o.notes.push(("Redshift".into(), format!("z = {z}")));
        }
        for k in ["note", "ref"] {
            if let Some(v) = r.get(k).filter(|v| !v.is_empty()) {
                o.notes.push((if k == "ref" { "Reference".into() } else { "Note".into() }, v.clone()));
            }
        }
        out.push(finish(o));
    }
}

/// ZCAT morphological T-type (first two characters of the 2MRS `type` column).
fn t_type_name(t: i32) -> Option<(&'static str, &'static str)> {
    // (label, Hubble prefix for hubble_color)
    Some(match t {
        -9 => ("QSO / AGN", "E"),
        -7..=-4 => ("Elliptical", "E"),
        -3..=-1 => ("Lenticular (S0)", "S0"),
        0 => ("S0/a", "Sa"),
        1 | 2 => ("Spiral (Sa–Sab)", "Sa"),
        3..=5 => ("Spiral (Sb–Sc)", "Sb"),
        6..=9 => ("Late spiral (Scd–Sm)", "Sd"),
        10 | 11 | 16 => ("Irregular", "I"),
        _ => return None,
    })
}

/// 2MASS Redshift Survey (Huchra et al. 2012): all-sky, Ks ≤ 11.75, ~43.5k redshifts to z ≈ 0.1.
/// Skips galaxies OpenNGC already placed, and those too close for redshift to give a distance.
fn load_2mrs(path: &Path, known_ids: &std::collections::HashSet<String>, out: &mut Vec<Obj>) {
    let Ok(text) = std::fs::read_to_string(path) else { return };
    // ponytail: 3′ sky cells catch NGC duplicates listed under another name; misses pairs split across a cell edge.
    let cell = |ra: f64, dec: f64| ((ra * 20.0).round() as i64, (dec * 20.0).round() as i64);
    let known_cells: std::collections::HashSet<_> =
        out.iter().filter(|o| o.kind == Kind::Galaxy).map(|o| cell(o.ra, o.dec)).collect();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 29 {
            continue;
        }
        let (Some(ra), Some(dec), Some(kt), Some(r_ext), Some(v)) = (num(f[1]), num(f[2]), num(f[8]), num(f[19]), num(f[24])) else { continue };
        let cat_id = f[28..].join(" ");
        // ZCAT names pad with underscores: "ESO_137-_G_006" → "ESO 137-G 006".
        let id = cat_id.replace("MESSIER_", "M").replace('_', " ").split_whitespace().collect::<Vec<_>>().join(" ").replace("- ", "-");
        if v < 900.0 || known_ids.contains(&norm_id(&id)) || known_cells.contains(&cell(ra, dec)) {
            continue;
        }
        let z = v / C_KMS;
        let dist = comoving_ly(z);
        let mut o = blank(Kind::Galaxy);
        o.name = if ["NGC", "IC", "UGC", "PGC"].iter().any(|p| id.starts_with(p)) { pretty_id(&id) } else { id };
        o.alt = format!("2MASX J{}", f[0]);
        if o.name.is_empty() {
            o.name = std::mem::take(&mut o.alt);
        }
        o.ra = ra;
        o.dec = dec;
        o.dist = dist;
        o.pos = radec_to_world(ra, dec, dist);
        o.z = Some(z);
        o.size = (dist * (2.0 * 10f64.powf(r_ext) / 3600.0).to_radians()) as f32;
        // ponytail: V ≈ Ks + 2.9 (typical galaxy V−K); swap in per-type colours if ever needed.
        o.absmag = (kt + 2.9 - 5.0 * (dist / LY_PER_PC / 10.0).log10()) as f32;
        let t = f[22].get(..2).and_then(|t| t.trim_end_matches(|c: char| !c.is_ascii_digit()).parse::<i32>().ok());
        let (label, hub) = t.and_then(t_type_name).unwrap_or(("Galaxy", ""));
        o.sub = if label == "Galaxy" { "Galaxy".into() } else { format!("Galaxy ({label})") };
        o.color = hubble_color(hub);
        o.notes.push(("Redshift".into(), format!("z = {z:.5}  ({v:.0} km/s)")));
        o.notes.push(("Ks magnitude".into(), format!("{kt:.2} (2MASS total, extinction-corrected)")));
        if o.size > 0.0 {
            o.notes.push(("Diameter".into(), ly(o.size as f64)));
        }
        o.notes.push(("Distance source".into(), "Hubble flow from redshift (Planck18)".into()));
        o.notes.push(("Survey".into(), "2MASS Redshift Survey (Huchra et al. 2012)".into()));
        out.push(finish(o));
    }
}

fn load_structures(path: &Path, out: &mut Vec<Obj>) {
    for r in rows(path) {
        let (Some(ra), Some(dec), Some(d)) = (num(&r["ra_deg"]), num(&r["dec_deg"]), num(&r["distance_ly"])) else { continue };
        let mut o = blank(Kind::Structure);
        (o.name, o.ra, o.dec, o.dist) = (r["name"].clone(), ra, dec, d);
        o.pos = radec_to_world(ra, dec, d);
        o.size = (2.0 * num(&r["radius_ly"]).unwrap_or(d * 0.05)) as f32;
        o.sub = r["kind"].clone();
        o.named = true;
        o.notes.push(("Extent".into(), format!("radius ≈ {}", ly(o.size as f64 / 2.0))));
        if !r["note"].is_empty() {
            o.notes.push(("Note".into(), r["note"].clone()));
        }
        out.push(finish(o));
    }
}

fn load_constellations(path: &Path, objs: &[Obj], hip: &HashMap<u32, usize>) -> Result<(Vec<Constellation>, HashMap<String, String>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let mut out = vec![];
    let mut names = HashMap::new();
    for c in v["constellations"].as_array().ok_or("constellations.json: no constellations")? {
        let abbr = c["id"].as_str().unwrap_or("").rsplit(' ').next().unwrap_or("").to_string();
        let name = c["common_name"]["native"].as_str().unwrap_or(&abbr).to_string();
        let meaning = c["common_name"]["english"].as_str().unwrap_or("").to_string();
        let mut segs = vec![];
        for line in c["lines"].as_array().into_iter().flatten() {
            let ids: Vec<usize> = line.as_array().into_iter().flatten().filter_map(|h| h.as_u64()).filter_map(|h| hip.get(&(h as u32)).copied()).collect();
            segs.extend(ids.windows(2).map(|w| (w[0], w[1])));
        }
        if segs.is_empty() {
            continue;
        }
        let stars: Vec<usize> = segs.iter().flat_map(|&(a, b)| [a, b]).collect();
        let dir = stars.iter().map(|&i| objs[i].pos.normalize()).sum::<DVec3>().normalize();
        let mean_d = stars.iter().map(|&i| objs[i].dist).sum::<f64>() / stars.len() as f64;
        names.insert(abbr.clone(), name.clone());
        out.push(Constellation { abbr, name, meaning, segs, center: dir * mean_d });
    }
    Ok((out, names))
}

pub fn load(dir: &Path) -> Result<Catalog, String> {
    let cur_dir = dir.join("curated");
    let messier = rows(&cur_dir.join("messier.csv"))
        .into_iter()
        .filter_map(|r| Some((num(&r["m"])? as u32, (num(&r["distance_ly"])?, r.get("note").cloned().unwrap_or_default()))))
        .collect();
    let cur = Curated { messier, extra: rows(&cur_dir.join("extra_dso.csv")) };

    let mut objs = vec![];
    let mut hip = HashMap::new();
    load_hyg(&dir.join("hygdata_v41.csv"), &mut objs, &mut hip)?;
    load_ngc(&dir.join("NGC.csv"), &cur, &mut objs)?;
    let ngc_ids = objs.iter().filter(|o| o.kind != Kind::Star).flat_map(|o| o.alt.split(" · ").map(norm_id)).collect();
    load_extra(&cur, &ngc_ids, &mut objs);
    load_2mrs(&dir.join("2mrs_1175_done.dat"), &ngc_ids, &mut objs);
    load_black_holes(&cur_dir.join("black_holes.csv"), &mut objs);
    load_structures(&cur_dir.join("structures.csv"), &mut objs);

    // The Milky Way as a whole, seen from outside (its stars are a procedural model).
    let mut mw = blank(Kind::Galaxy);
    mw.name = "Milky Way".into();
    mw.sub = "Barred spiral galaxy (SBbc)".into();
    mw.pos = DVec3::new(R0_LY, 0.0, 0.0);
    mw.dist = R0_LY;
    mw.absmag = -20.8;
    mw.size = 87_400.0;
    mw.color = [1.0, 0.92, 0.82];
    mw.named = true;
    mw.notes = vec![
        ("Stellar disc".into(), "≈ 87,400 ly across; 100–400 billion stars".into()),
        ("Sun's position".into(), format!("{} from the centre, ≈ 68 ly above the plane", ly(R0_LY))),
        ("Spiral arms".into(), "Model after Reid et al. 2019 (maser parallaxes), extrapolated beyond measured segments".into()),
    ];
    objs.push(finish(mw));

    let (constellations, con_names) =
        load_constellations(&dir.join("constellations.json"), &objs, &hip)?;
    Ok(Catalog { objs, constellations, con_names })
}

// ------------------------------------------------------------- formatting ---

/// Three significant figures with thousands separators / scientific suffixes.
pub fn sig(v: f64) -> String {
    let a = v.abs();
    if a >= 1e6 {
        let e = a.log10().floor() as i32;
        format!("{:.2} × 10{}", v / 10f64.powi(e), sup(e))
    } else if a >= 1000.0 {
        let r = v.round() as i64;
        let s = r.abs().to_string();
        let mut out = String::new();
        for (i, c) in s.chars().enumerate() {
            if i > 0 && (s.len() - i) % 3 == 0 {
                out.push(',');
            }
            out.push(c);
        }
        if r < 0 { format!("-{out}") } else { out }
    } else if a >= 10.0 {
        format!("{v:.1}")
    } else if a >= 0.01 || a == 0.0 {
        format!("{v:.3}")
    } else {
        format!("{v:.2e}")
    }
}

fn sup(e: i32) -> String {
    e.to_string().chars().map(|c| match c {
        '-' => '⁻', '0' => '⁰', '1' => '¹', '2' => '²', '3' => '³', '4' => '⁴',
        '5' => '⁵', '6' => '⁶', '7' => '⁷', '8' => '⁸', '9' => '⁹', c => c,
    }).collect()
}

/// Human distance: ly / kly / Mly / Gly.
pub fn ly(d: f64) -> String {
    let (v, u) = if d >= 1e9 {
        (d / 1e9, "billion ly")
    } else if d >= 1e6 {
        (d / 1e6, "million ly")
    } else {
        (d, "ly")
    };
    let n = if v >= 100.0 { format!("{}", sig(v.round())) } else if v >= 10.0 { format!("{v:.1}") } else { format!("{v:.2}") };
    format!("{n} {u}")
}

pub fn fmt_ra(deg: f64) -> String {
    let h = deg.rem_euclid(360.0) / 15.0;
    let (hh, m) = (h.floor(), (h.fract() * 60.0));
    format!("{:02}h {:02}m {:04.1}s", hh as u32, m.floor() as u32, m.fract() * 60.0)
}

pub fn fmt_dec(deg: f64) -> String {
    let a = deg.abs();
    let m = a.fract() * 60.0;
    format!("{}{:02}° {:02}′ {:02.0}″", if deg < 0.0 { '−' } else { '+' }, a.floor() as u32, m.floor() as u32, m.fract() * 60.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn galactic_frame() {
        // Sgr A* sits at the Galactic centre: l ≈ 359.94°, b ≈ −0.05°.
        let (l, b) = galactic_lb(radec_to_world(266.416_83, -29.007_8, 1.0));
        assert!((l - 359.944).abs() < 0.01 && (b + 0.046).abs() < 0.01, "{l} {b}");
        // Sirius: l = 227.23°, b = −8.89°.
        let (l, b) = galactic_lb(radec_to_world(101.287, -16.716, 8.6));
        assert!((l - 227.23).abs() < 0.02 && (b + 8.89).abs() < 0.02, "{l} {b}");
        // +X points at the Galactic centre.
        assert!(galactocentric(0.0, 0.0, 0.0).distance(DVec3::new(R0_LY, 0.0, 0.0)) < 1e-6);
    }

    #[test]
    fn cosmology() {
        // TON 618, z = 2.219: comoving ≈ 18.2 Gly, light-travel ≈ 10.8 Gyr (Planck18).
        let d = comoving_ly(2.219) / 1e9;
        let t = lookback_gyr(2.219);
        assert!((d - 18.2).abs() < 0.3 && (t - 10.8).abs() < 0.2, "{d} {t}");
        // Low-z limit is Hubble's law: z = 0.01 → ≈ 144 Mly.
        assert!((comoving_ly(0.01) / 1e6 - 143.7).abs() < 2.0);
    }

    #[test]
    fn ids_and_format() {
        assert_eq!(norm_id("NGC0224"), "NGC224");
        assert_eq!(pretty_id("IC0434"), "IC 434");
        assert_eq!(greek("Alp-1"), "α¹");
        assert_eq!(sig(1234567.0), "1.23 × 10⁶");
        assert_eq!(ly(2.537e6), "2.54 million ly");
    }
}
