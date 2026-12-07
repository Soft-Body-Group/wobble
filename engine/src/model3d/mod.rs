//! 3D models for the Model node: a glTF file (`.glb` / `.gltf`) as flat
//! triangles, the edges to draw as lines, and the rig that poses them. No
//! GPU here; `neongpu` draws them.
//!
//! - [`read`]: the file → one [`read::Part`] per mesh node, and its bones;
//! - [`mesh`]: parts → the [`Model`] the renderer uploads: corners with
//!   their face's normal and a smooth one for the outline hull, the lines;
//! - [`rig`]: the node tree, skins and clips, posed at a time.
//!
//! **The glowing lines are authored in Blender.** Each vertex carries its
//! Blender index in the attribute `_VERT_INDEX`, and the mesh's node has a
//! custom property `gltf_primitive_extras`, a string of JSON:
//! `{"visibleEdges": [[a, b], …], "edgePalette": [slot or -1, …]}` in those
//! indices. A line glows in its ends' vertex colours (`COLOR_0`), or in the
//! renderer's palette where it has a slot. A mesh with no picks draws its
//! creases and borders.
//!
//! Axes are glTF's, which are wobble's: Y up, right-handed, metres.

pub mod mesh;
pub mod prim;
pub mod read;
pub mod rig;

pub use mesh::{Bounds, Corner, Line, Model};
pub use prim::Shape;
pub use rig::{Clip, Rig};

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

struct Entry {
    stamp: Option<SystemTime>,
    /// The last good read, kept while a newer file does not parse (Blender
    /// is still writing it).
    model: Option<Arc<Model>>,
    error: Option<String>,
}

/// Path, and the crease angle its lines were built at (in 1/100 degree).
type Key = (String, i32);

fn cache() -> &'static Mutex<HashMap<Key, Entry>> {
    static C: OnceLock<Mutex<HashMap<Key, Entry>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// When the file was last written.
pub fn stamp_of(path: &str) -> Option<SystemTime> {
    std::fs::metadata(crate::paths::expand_home(path)).and_then(|m| m.modified()).ok()
}

/// [`stamp_of`] as a number, for the render-cache key.
pub fn stamp_num(path: &str) -> u64 {
    stamp_of(path)
        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as u64)
}

/// The model at `path`, read on first use and again when the file changes.
/// The error is for a person; with a good read still held it comes beside
/// the model, not instead of it.
pub fn load(path: &str, crease: f32) -> (Option<Arc<Model>>, Option<String>) {
    if path.is_empty() {
        return (None, Some("pick a .glb or .gltf".into()));
    }
    let key = (path.to_string(), (crease * 100.0).round() as i32);
    let stamp = stamp_of(path);
    let mut c = cache().lock().unwrap();
    if let Some(e) = c.get(&key) {
        if e.stamp == stamp {
            return (e.model.clone(), e.error.clone());
        }
    }
    let held = c.get(&key).and_then(|e| e.model.clone());
    let entry = match read::load(&crate::paths::expand_home(path), key.1 as f32 / 100.0) {
        Ok(m) => Entry { stamp, model: Some(Arc::new(m)), error: None },
        Err(e) => Entry { stamp, model: held, error: Some(e) },
    };
    let out = (entry.model.clone(), entry.error.clone());
    // A crease drag makes a model per step: keep only the current one.
    c.retain(|k, _| k.0 != key.0 || c_keep(k.1, key.1));
    c.insert(key, entry);
    out
}

/// Two nodes may hold one file at two creases; a slider passes through
/// hundreds. Whole degrees stay.
fn c_keep(k: i32, now: i32) -> bool {
    k == now || k % 100 == 0
}

/// Hand a model to the cache under a name, for tests.
pub fn insert(path: &str, crease: f32, model: Model) {
    let key = (path.to_string(), (crease * 100.0).round() as i32);
    cache()
        .lock()
        .unwrap()
        .insert(key, Entry { stamp: stamp_of(path), model: Some(Arc::new(model)), error: None });
}
