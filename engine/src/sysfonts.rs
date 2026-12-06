//! The fonts installed on this machine: one scan of the system's font
//! folders (fontdb), shared by every Text, Burnin and 2dini Text node.
//!
//! The scan reads every face's name table: tens of milliseconds, or about a
//! second with thousands of fonts installed. So it runs once, on its own
//! thread, when a font picker first opens ([`warm`]), never at startup and
//! never in a frame. The one exception is [`find`]: a comp naming a face
//! whose file is not where it was saved (another machine, a moved font)
//! waits for the scan the first time, to find the face again by family and
//! style. A page has no font folders, so on wasm the list is empty.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// One installed face.
#[derive(Clone, Debug, PartialEq)]
pub struct SysFace {
    pub family: String,
    /// "Bold Italic", "Condensed Light": from the face's weight, slope and
    /// width, so every family's styles read the same way.
    pub style: String,
    pub path: String,
    /// The face's index in its file (a .ttc holds several).
    pub index: u32,
    pub weight: u16,
    pub italic: bool,
}

static FACES: OnceLock<Vec<SysFace>> = OnceLock::new();
static STARTED: AtomicBool = AtomicBool::new(false);

/// Starts the scan on its own thread, once. Cheap to call every frame.
pub fn warm() {
    if STARTED.swap(true, Ordering::Relaxed) {
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::spawn(|| {
        FACES.get_or_init(scan);
    });
    #[cfg(target_arch = "wasm32")]
    FACES.get_or_init(Vec::new);
}

/// Every installed face, by family then weight, once the scan is done;
/// `None` while it runs (call [`warm`] first).
pub fn list() -> Option<&'static [SysFace]> {
    FACES.get().map(|v| v.as_slice())
}

/// The installed face of `family` in `style`, else that family's upright
/// face nearest regular. Waits for the scan if it has not run.
pub fn find(family: &str, style: &str) -> Option<SysFace> {
    static HITS: OnceLock<Mutex<HashMap<(String, String), Option<SysFace>>>> = OnceLock::new();
    let key = (family.to_lowercase(), style.to_lowercase());
    if let Some(hit) = HITS.get_or_init(Default::default).lock().ok()?.get(&key) {
        return hit.clone();
    }
    STARTED.store(true, Ordering::Relaxed);
    let faces = FACES.get_or_init(scan);
    let hit = pick(faces, &key.0, &key.1);
    HITS.get_or_init(Default::default).lock().ok()?.insert(key, hit.clone());
    hit
}

fn pick(faces: &[SysFace], family: &str, style: &str) -> Option<SysFace> {
    let fam: Vec<&SysFace> = faces.iter().filter(|f| f.family.to_lowercase() == family).collect();
    fam.iter()
        .find(|f| f.style.to_lowercase() == style)
        .or_else(|| fam.iter().min_by_key(|f| (f.italic, (f.weight as i32 - 400).abs())))
        .map(|f| (*f).clone())
}

/// A style's name from its weight, slope and width.
pub fn style_name(weight: u16, italic: bool, oblique: bool, width: &str) -> String {
    let w = match weight.saturating_add(50) / 100 {
        0 | 1 => "Thin",
        2 => "ExtraLight",
        3 => "Light",
        4 => "Regular",
        5 => "Medium",
        6 => "SemiBold",
        7 => "Bold",
        8 => "ExtraBold",
        _ => "Black",
    };
    let mut parts: Vec<&str> = Vec::new();
    if width != "Normal" {
        parts.push(width);
    }
    if w != "Regular" || !(italic || oblique) && parts.is_empty() {
        parts.push(w);
    }
    if italic {
        parts.push("Italic");
    } else if oblique {
        parts.push("Oblique");
    }
    parts.join(" ")
}

#[cfg(not(target_arch = "wasm32"))]
fn scan() -> Vec<SysFace> {
    let mut db = fontdb::Database::new();
    db.load_system_fonts();
    let mut out: Vec<SysFace> = db
        .faces()
        .filter_map(|f| {
            let path = match &f.source {
                fontdb::Source::File(p) => p.clone(),
                fontdb::Source::SharedFile(p, _) => p.clone(),
                fontdb::Source::Binary(_) => return None,
            };
            // fontdb puts the English name first.
            let family = f.families.first()?.0.trim().to_string();
            // Apple's hidden UI faces (".SF NS", ".Keyboard") are not for picking.
            if family.is_empty() || family.starts_with('.') {
                return None;
            }
            let italic = f.style == fontdb::Style::Italic;
            let oblique = f.style == fontdb::Style::Oblique;
            Some(SysFace {
                style: style_name(f.weight.0, italic, oblique, &format!("{:?}", f.stretch)),
                family,
                path: path.to_string_lossy().into_owned(),
                index: f.index,
                weight: f.weight.0,
                italic: italic || oblique,
            })
        })
        .collect();
    out.sort_by(|a, b| {
        a.family
            .to_lowercase()
            .cmp(&b.family.to_lowercase())
            .then(a.style.contains("ondensed").cmp(&b.style.contains("ondensed")))
            .then(a.weight.cmp(&b.weight))
            .then(a.italic.cmp(&b.italic))
    });
    // The same face installed twice (user + system folders) lists once.
    out.dedup_by(|a, b| a.family == b.family && a.style == b.style);
    out
}

#[cfg(target_arch = "wasm32")]
fn scan() -> Vec<SysFace> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn style_names_read_like_a_type_menu() {
        assert_eq!(style_name(400, false, false, "Normal"), "Regular");
        assert_eq!(style_name(400, true, false, "Normal"), "Italic");
        assert_eq!(style_name(700, true, false, "Normal"), "Bold Italic");
        assert_eq!(style_name(300, false, false, "Condensed"), "Condensed Light");
        assert_eq!(style_name(400, false, false, "Condensed"), "Condensed");
        assert_eq!(style_name(900, false, true, "Normal"), "Black Oblique");
    }

    #[test]
    fn a_missing_style_takes_the_family_regular() {
        let f = |style: &str, weight, italic| SysFace {
            family: "Fam".into(),
            style: style.into(),
            path: format!("/f/{style}.ttf"),
            index: 0,
            weight,
            italic,
        };
        let faces = vec![f("Light", 300, false), f("Regular", 400, false), f("Italic", 400, true), f("Bold", 700, false)];
        assert_eq!(pick(&faces, "fam", "bold").unwrap().style, "Bold");
        assert_eq!(pick(&faces, "fam", "condensed").unwrap().style, "Regular");
        assert!(pick(&faces, "other", "regular").is_none());
    }

    /// The real scan, where every machine has the same font: Helvetica is
    /// a .ttc on macOS, so its Bold is not face 0, and a comp whose path
    /// went stale still finds it by name.
    #[cfg(target_os = "macos")]
    #[test]
    fn macos_finds_helvetica_bold_inside_its_collection() {
        let bold = find("Helvetica", "Bold").expect("Helvetica is installed on every Mac");
        assert_eq!(bold.style, "Bold");
        assert!(bold.index > 0, "Bold is a later face of Helvetica.ttc: {bold:?}");
        let moved = crate::geotext::TextFont::Face {
            family: "Helvetica".into(),
            style: "Bold".into(),
            path: "/no/longer/here.ttc".into(),
            index: 0,
        };
        assert!(crate::geotext::font_loads(&moved));
        assert!(list().is_some_and(|l| l.len() > 50));
    }
}
