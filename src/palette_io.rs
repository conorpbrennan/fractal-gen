//! Palette JSON model and disk I/O.
//!
//! On-disk schema (SPEC 6): `{ name, cyclic, stops: [{pos, r, g, b}], density }`.
//! Kept separate from `color::Palette` (which carries no name/density) so the
//! file format stays stable independent of the in-memory colour model. Stops
//! are authored in sRGB [0,1], matching `color::Stop`.

use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::color::{Palette, Stop};

/// One control point as stored on disk. sRGB components in [0,1].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StopDoc {
    pub pos: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

/// A palette document: the full JSON payload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PaletteDoc {
    pub name: String,
    pub cyclic: bool,
    pub stops: Vec<StopDoc>,
    pub density: f32,
}

/// Failure loading or validating a palette document.
#[derive(Debug)]
pub enum LoadError {
    Io(io::Error),
    Parse(serde_json::Error),
    Invalid(String),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "io error: {e}"),
            LoadError::Parse(e) => write!(f, "invalid palette JSON: {e}"),
            LoadError::Invalid(m) => write!(f, "invalid palette: {m}"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<io::Error> for LoadError {
    fn from(e: io::Error) -> Self {
        LoadError::Io(e)
    }
}

impl From<serde_json::Error> for LoadError {
    fn from(e: serde_json::Error) -> Self {
        LoadError::Parse(e)
    }
}

impl PaletteDoc {
    /// Build a document from an in-memory palette plus its name and density.
    pub fn from_parts(name: &str, palette: &Palette, density: f32) -> Self {
        Self {
            name: name.to_string(),
            cyclic: palette.cyclic,
            density,
            stops: palette
                .stops
                .iter()
                .map(|s| StopDoc {
                    pos: s.pos,
                    r: s.srgb[0],
                    g: s.srgb[1],
                    b: s.srgb[2],
                })
                .collect(),
        }
    }

    /// Convert to the in-memory palette (drops name/density).
    pub fn to_palette(&self) -> Palette {
        Palette {
            cyclic: self.cyclic,
            stops: self
                .stops
                .iter()
                .map(|s| Stop {
                    pos: s.pos,
                    srgb: [s.r, s.g, s.b],
                })
                .collect(),
        }
    }

    /// Clamp positions to [0,1] and sort by position ascending. Applied to
    /// loaded documents so downstream code can trust the ordering (house rule:
    /// validate/normalize at the I/O boundary, trust internal callers).
    fn normalize(&mut self) {
        for s in &mut self.stops {
            s.pos = s.pos.clamp(0.0, 1.0);
        }
        self.stops.sort_by(|a, b| {
            a.pos
                .partial_cmp(&b.pos)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    /// Boundary validation: a palette needs at least two stops to interpolate.
    fn validate(&self) -> Result<(), LoadError> {
        if self.stops.len() < 2 {
            return Err(LoadError::Invalid(format!(
                "need at least 2 stops, got {}",
                self.stops.len()
            )));
        }
        Ok(())
    }
}

/// Turn a palette name into a safe file stem (alphanumeric, dash, underscore).
fn sanitize(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "palette".to_string()
    } else {
        s
    }
}

/// Write `doc` to `<dir>/<sanitized-name>.json`, creating `dir` if needed.
/// Returns the path written.
pub fn save(dir: &Path, doc: &PaletteDoc) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let path = dir.join(format!("{}.json", sanitize(&doc.name)));
    let json = serde_json::to_string_pretty(doc).map_err(io::Error::from)?;
    fs::write(&path, json)?;
    Ok(path)
}

/// Read and validate a palette document from `path`.
pub fn load(path: &Path) -> Result<PaletteDoc, LoadError> {
    let text = fs::read_to_string(path)?;
    let mut doc: PaletteDoc = serde_json::from_str(&text)?;
    doc.validate()?;
    doc.normalize();
    Ok(doc)
}

/// List `*.json` files in `dir`, sorted by name. A missing directory yields an
/// empty list rather than an error.
pub fn list(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = match fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .collect(),
        Err(_) => Vec::new(),
    };
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> PaletteDoc {
        PaletteDoc {
            name: "test".to_string(),
            cyclic: true,
            density: 0.05,
            stops: vec![
                StopDoc {
                    pos: 0.0,
                    r: 0.0,
                    g: 0.0,
                    b: 0.0,
                },
                StopDoc {
                    pos: 0.5,
                    r: 0.2,
                    g: 0.4,
                    b: 0.6,
                },
                StopDoc {
                    pos: 1.0,
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                },
            ],
        }
    }

    #[test]
    fn test_palettedoc_json_roundtrip_preserves_stops() {
        let doc = sample();
        let json = serde_json::to_string_pretty(&doc).expect("serialize");
        let back: PaletteDoc = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(doc, back);
    }

    #[test]
    fn test_palettedoc_parses_known_json() {
        let json = r#"{
            "name": "duo",
            "cyclic": false,
            "density": 0.03,
            "stops": [
                {"pos": 0.0, "r": 0.1, "g": 0.2, "b": 0.3},
                {"pos": 1.0, "r": 0.9, "g": 0.8, "b": 0.7}
            ]
        }"#;
        let doc: PaletteDoc = serde_json::from_str(json).expect("parse");
        assert_eq!(doc.name, "duo");
        assert!(!doc.cyclic);
        assert_eq!(doc.density, 0.03);
        assert_eq!(doc.stops.len(), 2);
        assert_eq!(
            doc.stops[0],
            StopDoc {
                pos: 0.0,
                r: 0.1,
                g: 0.2,
                b: 0.3
            }
        );
        assert_eq!(
            doc.stops[1],
            StopDoc {
                pos: 1.0,
                r: 0.9,
                g: 0.8,
                b: 0.7
            }
        );
    }

    #[test]
    fn test_to_palette_maps_rgb_to_srgb_stops() {
        let pal = sample().to_palette();
        assert!(pal.cyclic);
        assert_eq!(pal.stops.len(), 3);
        assert_eq!(pal.stops[1].pos, 0.5);
        assert_eq!(pal.stops[1].srgb, [0.2, 0.4, 0.6]);
    }

    #[test]
    fn test_from_parts_roundtrips_through_to_palette() {
        let doc = sample();
        let rebuilt = PaletteDoc::from_parts(&doc.name, &doc.to_palette(), doc.density);
        assert_eq!(doc, rebuilt);
    }

    #[test]
    fn test_load_rejects_too_few_stops() {
        let dir = std::env::temp_dir().join("fractal_gen_palette_test_few");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("one.json");
        let doc = PaletteDoc {
            name: "one".to_string(),
            cyclic: false,
            density: 0.03,
            stops: vec![StopDoc {
                pos: 0.0,
                r: 0.0,
                g: 0.0,
                b: 0.0,
            }],
        };
        fs::write(&path, serde_json::to_string(&doc).unwrap()).unwrap();
        let err = load(&path).expect_err("should reject 1-stop palette");
        assert!(matches!(err, LoadError::Invalid(_)), "got {err:?}");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_load_normalizes_out_of_order_and_out_of_range() {
        let dir = std::env::temp_dir().join("fractal_gen_palette_test_norm");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("messy.json");
        let json = r#"{"name":"m","cyclic":false,"density":0.03,"stops":[
            {"pos":1.5,"r":1.0,"g":1.0,"b":1.0},
            {"pos":-0.2,"r":0.0,"g":0.0,"b":0.0}
        ]}"#;
        fs::write(&path, json).unwrap();
        let doc = load(&path).expect("load");
        assert_eq!(doc.stops[0].pos, 0.0);
        assert_eq!(doc.stops[1].pos, 1.0);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_save_then_load_roundtrip_on_disk() {
        let dir = std::env::temp_dir().join("fractal_gen_palette_test_save");
        let doc = sample();
        let path = save(&dir, &doc).expect("save");
        assert!(path.exists());
        let loaded = load(&path).expect("load");
        assert_eq!(doc, loaded);
        let listed = list(&dir);
        assert!(listed.iter().any(|p| p == &path));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_builtins_roundtrip_through_palettedoc() {
        for (name, pal, density) in Palette::builtins() {
            let doc = PaletteDoc::from_parts(name, &pal, density);
            let back = doc.to_palette();
            assert_eq!(back.cyclic, pal.cyclic, "{name}: cyclic flag lost");
            assert_eq!(back.stops.len(), pal.stops.len(), "{name}: stop count lost");
            for (o, r) in pal.stops.iter().zip(back.stops.iter()) {
                assert_eq!(o.pos, r.pos, "{name}: pos lost");
                assert_eq!(o.srgb, r.srgb, "{name}: srgb lost");
            }
        }
    }

    #[test]
    fn test_sanitize_strips_unsafe_chars() {
        assert_eq!(sanitize("my palette/v2!"), "my_palette_v2_");
        assert_eq!(sanitize(""), "palette");
    }
}
