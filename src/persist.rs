//! Palette persistence, abstracted over the target. Native writes JSON files in
//! `palettes/` (delegating to [`crate::palette_io`]); the browser stores the
//! same JSON in `localStorage`. Both expose the same name-keyed API so the UI
//! (`crate::app`) is platform-agnostic.
//!
//! Web note: `localStorage` (synchronous, ~5 MB) is used instead of IndexedDB.
//! Palettes are a few hundred bytes of JSON, so the async IndexedDB API buys
//! nothing here and cannot be exercised from a headless build; IndexedDB is left
//! as future work if larger web-side storage is ever needed.

use crate::palette_io::PaletteDoc;

/// Result of a save: a human-readable status line for the UI, or an error msg.
pub type OpResult = Result<String, String>;

#[cfg(not(target_arch = "wasm32"))]
mod backend {
    use super::*;
    use std::path::{Path, PathBuf};

    /// Directory (relative to the working dir) where user palettes are saved.
    const PALETTE_DIR: &str = "palettes";

    fn dir() -> &'static Path {
        Path::new(PALETTE_DIR)
    }

    fn name_of(path: &Path) -> Option<String> {
        path.file_stem().and_then(|s| s.to_str()).map(String::from)
    }

    pub fn list() -> Vec<String> {
        crate::palette_io::list(dir())
            .iter()
            .filter_map(|p| name_of(p))
            .collect()
    }

    pub fn save(doc: &PaletteDoc) -> OpResult {
        crate::palette_io::save(dir(), doc)
            .map(|p| format!("saved {}", p.display()))
            .map_err(|e| format!("save failed: {e}"))
    }

    pub fn load(name: &str) -> Result<PaletteDoc, String> {
        let path: PathBuf = dir().join(format!("{name}.json"));
        crate::palette_io::load(&path).map_err(|e| format!("load failed: {e}"))
    }
}

#[cfg(target_arch = "wasm32")]
mod backend {
    use super::*;

    /// Key prefix so palette entries don't collide with other localStorage use.
    const PREFIX: &str = "fractal-palette:";

    fn storage() -> Result<web_sys::Storage, String> {
        web_sys::window()
            .ok_or_else(|| "no window".to_string())?
            .local_storage()
            .map_err(|_| "localStorage unavailable".to_string())?
            .ok_or_else(|| "localStorage disabled".to_string())
    }

    pub fn list() -> Vec<String> {
        let Ok(store) = storage() else {
            return Vec::new();
        };
        let len = store.length().unwrap_or(0);
        let mut names = Vec::new();
        for i in 0..len {
            if let Ok(Some(key)) = store.key(i) {
                if let Some(name) = key.strip_prefix(PREFIX) {
                    names.push(name.to_string());
                }
            }
        }
        names.sort();
        names
    }

    pub fn save(doc: &PaletteDoc) -> OpResult {
        let store = storage()?;
        let json = serde_json::to_string(doc).map_err(|e| format!("encode failed: {e}"))?;
        store
            .set_item(&format!("{PREFIX}{}", doc.name), &json)
            .map_err(|_| "localStorage write failed".to_string())?;
        Ok(format!("saved {}", doc.name))
    }

    pub fn load(name: &str) -> Result<PaletteDoc, String> {
        let store = storage()?;
        let json = store
            .get_item(&format!("{PREFIX}{name}"))
            .map_err(|_| "localStorage read failed".to_string())?
            .ok_or_else(|| format!("no palette named {name}"))?;
        serde_json::from_str(&json).map_err(|e| format!("load failed: {e}"))
    }
}

pub use backend::{list, load, save};
