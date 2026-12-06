//! Pictures on the system clipboard, both ways.
//!
//! - **In:** an image pasted over the node graph (a screenshot, a browser's
//!   "copy image") is written out as a PNG and lands as an ordinary Load
//!   pointing at it, through the same `pathpaste::paste_loads` a pasted
//!   path takes. The file goes in `pasted/` beside the saved comp, or in
//!   `~/.wobble/pasted/` while the comp has never been saved.
//! - **Out:** ⌘C / ctrl+C over the viewer puts the displayed picture on the
//!   clipboard: the output at its own resolution with the view transform,
//!   the channel view and the alpha view applied (`read_output_rgba8`, the
//!   same pixels `viewer_capture` returns), opaque.
//!
//! egui-winit only ever reads TEXT off the clipboard on ⌘V, and sends no
//! `Paste` event at all when there is none, so an image-only clipboard is
//! invisible to egui. [`note_event`] watches the raw window events for the
//! paste chord instead, and the graph asks [`take_paste_chord`].
//!
//! Native only: arboard has no web backend.

use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    use winit::event::{ElementState, WindowEvent};
    use winit::keyboard::{Key, KeyCode, ModifiersState, NamedKey, PhysicalKey};

    static MODS: Mutex<ModifiersState> = Mutex::new(ModifiersState::empty());
    static PASTE_AT: Mutex<Option<Instant>> = Mutex::new(None);
    /// A chord older than this belongs to some other pane's frame.
    const FRESH: Duration = Duration::from_millis(500);

    pub fn note_event(event: &WindowEvent) {
        match event {
            WindowEvent::ModifiersChanged(m) => {
                if let Ok(mut s) = MODS.lock() {
                    *s = m.state();
                }
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                let mods = MODS.lock().map(|m| *m).unwrap_or_default();
                let cmd = if cfg!(target_os = "macos") { mods.super_key() } else { mods.control_key() };
                let v = matches!(&event.logical_key, Key::Character(c) if c.eq_ignore_ascii_case("v"))
                    || event.physical_key == PhysicalKey::Code(KeyCode::KeyV);
                let paste_key = matches!(event.logical_key, Key::Named(NamedKey::Paste));
                if (cmd && v) || paste_key {
                    if let Ok(mut p) = PASTE_AT.lock() {
                        *p = Some(Instant::now());
                    }
                }
            }
            _ => {}
        }
    }

    pub fn take_paste_chord() -> bool {
        PASTE_AT
            .lock()
            .ok()
            .and_then(|mut p| p.take())
            .is_some_and(|t| t.elapsed() < FRESH)
    }

    /// One clipboard for the app's life: on X11 the copied picture is only
    /// served while its `Clipboard` lives.
    pub fn with_clipboard<T>(f: impl FnOnce(&mut arboard::Clipboard) -> Result<T, String>) -> Result<T, String> {
        static CB: Mutex<Option<arboard::Clipboard>> = Mutex::new(None);
        let mut g = CB.lock().map_err(|_| "clipboard lock poisoned".to_string())?;
        if g.is_none() {
            *g = Some(arboard::Clipboard::new().map_err(|e| e.to_string())?);
        }
        f(g.as_mut().expect("just set"))
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::{note_event, take_paste_chord};

#[cfg(target_arch = "wasm32")]
pub fn take_paste_chord() -> bool {
    false
}

/// A line the viewer shows for a moment: what a copy or a paste just did.
static NOTE: std::sync::Mutex<Option<(String, web_time::Instant)>> = std::sync::Mutex::new(None);

pub fn note(msg: impl Into<String>) {
    let msg = msg.into();
    log::info!("{msg}");
    if let Ok(mut n) = NOTE.lock() {
        *n = Some((msg, web_time::Instant::now()));
    }
}

/// The note, while it is still worth showing.
pub fn current_note() -> Option<String> {
    let n = NOTE.lock().ok()?;
    n.as_ref().filter(|(_, t)| t.elapsed().as_secs_f32() < 3.0).map(|(m, _)| m.clone())
}

/// Where a pasted picture is written: `pasted/` beside the saved comp, else
/// `~/.wobble/pasted/`.
pub fn paste_dir(comp: Option<&Path>) -> PathBuf {
    match comp.and_then(Path::parent) {
        Some(d) if !d.as_os_str().is_empty() => d.join("pasted"),
        _ => crate::home_dir().unwrap_or_else(std::env::temp_dir).join(".wobble").join("pasted"),
    }
}

/// The clipboard's image written as a PNG in `dir`. `Ok(None)` when the
/// clipboard holds no image.
#[cfg(not(target_arch = "wasm32"))]
pub fn paste_image(dir: &Path) -> Result<Option<PathBuf>, String> {
    let img = native::with_clipboard(|cb| match cb.get_image() {
        Ok(i) => Ok(Some((i.width as u32, i.height as u32, i.bytes.into_owned()))),
        Err(arboard::Error::ContentNotAvailable) => Ok(None),
        Err(e) => Err(e.to_string()),
    })?;
    let Some((w, h, rgba)) = img else { return Ok(None) };
    if w == 0 || h == 0 || rgba.len() < (w * h * 4) as usize {
        return Err(format!("clipboard image is {w}x{h} with {} bytes", rgba.len()));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let base = crate::recorder::share::stamp_name().replacen("wobble-", "paste-", 1);
    let mut path = dir.join(format!("{base}.png"));
    let mut n = 1;
    while path.exists() {
        n += 1;
        path = dir.join(format!("{base}-{n}.png"));
    }
    write_png(&path, w, h, &rgba[..(w * h * 4) as usize]).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Some(path))
}

#[cfg(target_arch = "wasm32")]
pub fn paste_image(_dir: &Path) -> Result<Option<PathBuf>, String> {
    Ok(None)
}

/// Put an RGBA8 picture on the system clipboard.
#[cfg(not(target_arch = "wasm32"))]
pub fn copy_rgba(w: u32, h: u32, rgba: Vec<u8>) -> Result<(), String> {
    native::with_clipboard(|cb| {
        cb.set_image(arboard::ImageData { width: w as usize, height: h as usize, bytes: rgba.into() })
            .map_err(|e| e.to_string())
    })
}

#[cfg(target_arch = "wasm32")]
pub fn copy_rgba(_w: u32, _h: u32, _rgba: Vec<u8>) -> Result<(), String> {
    Err("no image clipboard in a browser".into())
}

#[cfg(not(target_arch = "wasm32"))]
fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> anyhow::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(rgba)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pasted_pictures_go_beside_the_comp() {
        let d = paste_dir(Some(Path::new("/shows/a/comp/a_v001.wbl")));
        assert_eq!(d, Path::new("/shows/a/comp/pasted"));
        let d = paste_dir(None);
        assert!(d.ends_with(".wobble/pasted"), "{}", d.display());
    }

    #[test]
    fn png_round_trips() {
        let dir = std::env::temp_dir().join(format!("wobble-clipimage-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.png");
        let px: Vec<u8> = (0..2 * 3 * 4).map(|i| i as u8).collect();
        write_png(&p, 2, 3, &px).unwrap();
        let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(&p).unwrap()));
        let mut r = dec.read_info().unwrap();
        let mut buf = vec![0; r.output_buffer_size().unwrap()];
        let info = r.next_frame(&mut buf).unwrap();
        assert_eq!((info.width, info.height), (2, 3));
        assert_eq!(&buf[..px.len()], &px[..]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
