# Kosmos — an atlas of the universe

A 3D map of the universe written in Rust (Bevy 0.16 + egui). It covers about 109k stars, 88 constellations, about 45k galaxies (OpenNGC plus the 2MASS Redshift Survey), nebulae and clusters, 52 confirmed black holes and 29 large-scale structures. You fly continuously from the night sky over your head out to the edge of the observable universe.

## Run

```bash
./fetch_data.sh          # one-off: downloads the catalogs (~75 MB) into data/
cargo run --release
```

The app reads `data/` from the current directory. The shader is compiled into the binary.

| Input | Action |
|---|---|
| drag / scroll | orbit / zoom (in sky view, scroll changes the field of view) |
| click / double-click | select / fly to |
| `F` / `E` / `Esc` | fly to selection / view the selection from Earth / deselect |
| `1`–`7` | the Journey presets, from the night sky to the observable universe |
| `F12` | screenshot to `screenshots/` |

CLI for scripted shots: `kosmos --preset N --goto "Andromeda" --shot out.png`.

## The science

- **Positions.** All positions use a heliocentric Galactic frame in light-years (+X toward the Galactic centre, +Y toward the north Galactic pole). Stars use HYG parallax distances. Galaxies use catalog distances where known, or redshift converted to comoving distance with Planck 2018 flat ΛCDM (H₀ = 67.7, Ωₘ = 0.31).
- **Brightness.** Every object's apparent magnitude is computed in the shader from its absolute magnitude and the camera's actual position. Fly to Betelgeuse and the Sun becomes a faint dot. The magnitude limit adapts to zoom like an exposure setting.
- **Milky Way.** This is a model, not a catalog. It has a bar and bulge, an exponential disc, and spiral arms from Reid et al. 2019 (ApJ 885, 131) with their measured pitch angles. It thins out within about 3,000 ly of the Sun, where real catalog stars take over.
- **Cosmic web.** The 2MASS Redshift Survey covers the whole sky down to Ks = 11.75, about 43.5k galaxies out to z ≈ 0.1 (~1.3 Gly). Its filaments and voids show at the Laniakea scale. Two artefacts are real features of the data, not bugs. A band within 5–8° of the Galactic plane is empty: the Milky Way's dust hides it (the zone of avoidance). Rich clusters look stretched toward the Sun because their galaxies' orbital velocities add to the redshift ("fingers of God"). Galaxy brightness uses V ≈ Ks + 2.9.
- **Black holes** are drawn as photon rings. Masses and distances are curated literature values.
- **Observable universe.** The CMB last-scattering surface is drawn at a comoving radius of 46.5 Gly.

## Data and licences

| Source | Content | Licence |
|---|---|---|
| [HYG v4.1](https://github.com/astronexus/HYG-Database) | Hipparcos, Yale and Gliese stars | CC BY-SA 4.0 |
| [OpenNGC](https://github.com/mattiaverga/OpenNGC) | NGC/IC galaxies, nebulae, clusters | CC BY-SA 4.0 |
| [Stellarium modern sky culture](https://github.com/Stellarium/stellarium) | constellation figures | CC BY-SA 4.0 |
| [2MRS v2.4](http://tdc-www.harvard.edu/2mrs/) (Huchra et al. 2012, ApJS 199, 26) | 43,533 galaxy redshifts | free to use with citation; **don't redistribute**, so `fetch_data.sh` downloads it from the source |
| `data/curated/*.csv` | Messier distances, black holes, extra deep-sky objects, superclusters and voids | hand-compiled for this project |

**Caveats on the curated files.** The values were compiled from memory of published sources and have not been checked line by line against them. Treat them as approximate.
- Some black-hole masses are uncertain or are lower limits: GX 339-4, Phoenix A, OJ 287, NGC 1277, TON 618, S5 0014+81, ω Cen, NGC 4395 and M33 X-7.
- Some distances are uncertain: GRO J1655-40, GX 339-4, M77 and the Trifid Nebula. Planetary-nebula distances are good to only ±20–30%.
- Structure centres and sizes are approximate.

## Layout

`src/data.rs` holds the catalog loaders and coordinate maths. `src/sky.rs` holds the sprite mesh, material and Milky Way model. `assets/sky.wgsl` holds the shader. `src/main.rs` holds the camera, UI and labels.

## License

The code is MIT (see `LICENSE`). The catalogs keep their own licences, listed above.
