//! Model, Lamp and Neon Render: glTF geometry drawn as dark glossy facets
//! with glowing edges — a fill lit by a studio light with a glint, an
//! outline round the silhouette, and the edges picked in Blender as lines.
//!
//! **Model** and **Lamp** ride the scene pipe beside Camera and Card, so a
//! Blend 3D gathers them. **Neon Render** takes a Camera and a scene.
//! [`lower`] — after animation, next to `scene3d::expand` — walks the
//! scene, drops the wires and leaves the frame's cameras, models and lamps
//! (one of each per shutter sample) in the transient
//! [`NeonRenderParams::lowered`]; the engine sees a generator.
//!
//! **The picture is a LAYER, never topology** (the Splat precedent):
//! `neongpu` draws it into a per-node texture outside the fused pass, only
//! when something in it moved. Every number is data; `topo_tag` carries
//! only which nodes are in the scene, because their wires are gone by the
//! time anything hashes the graph.
//!
//! **Depth is a second lowered node** (`depth_of`), drawn only when used.
//!
//! **A Model's image input is laid on through its UVs**, straight emissive:
//! the picture as it is, no light or shading. [`lower`] wires each such
//! picture to a port of the Neon Render past its two (2, 3, …, the Render3D
//! precedent), so its subtree is in the comp, decoded and keyed like any
//! input; the compositor renders it (fused subtrees only, like a Particles
//! input) into the layer before the draw.
//!
//! **Lights are in the camera's frame** unless `world_lights`: a studio
//! light stays at the top left of the picture however the camera turns.
//! Each model's own studio light and the eye its glint is seen from stand a
//! little way off it (`eye_distance`), so even a flat face catches a
//! highlight that falls off across it.

use crate::codegen::Emit;
use crate::graph::{Graph, NodeId, NodeKind};
use crate::model3d::rig::ClipPick;
use crate::model3d::{self, Model};
use crate::neongpu::{Draw, FrameU, PlacedU, Reflected, Scene};
use crate::nodes::NodeDef;
use crate::scene3d::{CameraParams, Mat4, Xform};
use glam::{Mat4 as M4, Vec3, Vec4};
use std::sync::Arc;

/// Channel prefixes for the keyable numbers (`Channel::Custom`).
pub const MODEL_PREFIX: &str = "model.";
pub const LAMP_PREFIX: &str = "lamp.";
pub const RENDER_PREFIX: &str = "neon.";

/// Neon Render's ports.
pub const CAMERA_PORT: usize = 0;
pub const SCENE_PORT: usize = 1;
/// Once lowered, the Models' pictures from here on.
pub const PICTURE_PORTS: usize = 2;
/// A Model's port: the picture laid on through its UVs.
pub const PICTURE_INPUT: usize = 0;

/// Shutter samples.
pub const MAX_SAMPLES: usize = 64;
/// Palette slots a line can glow in.
pub const PALETTE: usize = 8;
/// How near (times its size) a glossy face's reflection must pass a model
/// to take its colour fully; it fades out to three times that.
const REFLECTED_REACH: f32 = 0.5;
/// How far the view leans for the reflections (tangent).
const MIRROR_SLANT: f32 = 0.35;
/// Lines are pulled toward the eye by this much of the model's size, so
/// they win over the faces they lie on.
const LINE_PULL: f32 = 0.01;

/// How a model is drawn. Widths are pixels of a picture 1080 high.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct Look {
    /// Multiplies the outline and the lines.
    pub brightness: f32,
    pub outline: f32,
    pub line: f32,
    /// What the outline, lines and glint glow, unless the vertices say.
    pub color: [f32; 3],
    /// The file's vertex colours (else `color`).
    pub vertex_colors: bool,
    /// A line with a palette slot glows in the render's palette.
    pub palette_lines: bool,
    /// The faces' colour: what they reflect of the light.
    pub fill: [f32; 3],
    /// How strongly the render's lights and the lamps light the faces.
    pub scene_light: f32,
    /// The model's own light, and where it stands: degrees round from the
    /// top of the picture, clockwise, and how far toward the viewer (0
    /// raking, 90 straight on).
    pub studio_light: f32,
    pub studio_color: [f32; 3],
    pub light_angle: f32,
    pub light_height: f32,
    /// How far (times the model's size) that light and the glint's eye
    /// stand off the model.
    pub eye_distance: f32,
    pub shininess: f32,
    pub glint: f32,
    /// How much the faces mirror lamps and the models that are not glossy;
    /// 0 makes this one of those.
    pub reflections: f32,
    /// How far in front of the glass what it mirrors seems to stand.
    pub mirror_depth: f32,
    /// Which way the view leans for the reflections, degrees round from the
    /// top.
    pub mirror_lean: f32,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            brightness: 2.55,
            outline: 1.87,
            line: 0.705,
            color: [0.4886, 0.7812, 0.3063],
            vertex_colors: true,
            palette_lines: true,
            fill: [0.0; 3],
            scene_light: 2.0,
            studio_light: 2.0,
            studio_color: [1.0; 3],
            light_angle: 34.5,
            light_height: 30.8,
            eye_distance: 1.145,
            shininess: 148.0,
            glint: 1.666,
            reflections: 2.0,
            mirror_depth: 5.0,
            mirror_lean: 146.5,
        }
    }
}

/// A glTF model on the scene pipe.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct ModelParams {
    /// A file, or one of the built-in shapes (then `path` is unused).
    pub shape: model3d::Shape,
    pub path: String,
    pub xform: Xform,
    pub clip: ClipPick,
    /// Comp frames a second of the clip.
    pub fps: f32,
    pub play: bool,
    pub repeat: bool,
    pub speed: f32,
    /// The comp frame the clip starts on.
    pub start: f32,
    /// Seconds into the clip, on top of what plays.
    pub time: f32,
    /// Nodes left out, by (part of) their names, comma separated.
    pub hide: String,
    /// Where the file picks no lines, edges folding this much draw one.
    pub crease: f32,
    pub look: Look,
    /// The file's write time, for the render-cache key (`key_kind`); 0 in a
    /// comp.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "is_zero"))]
    pub stamp: u64,
    /// The comp frame. Set where the graph is built, never authored.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub frame: f32,
}

#[cfg(feature = "serde")]
fn is_zero(v: &u64) -> bool {
    *v == 0
}

impl Default for ModelParams {
    fn default() -> Self {
        Self {
            shape: model3d::Shape::File,
            path: String::new(),
            xform: Xform::default(),
            clip: ClipPick::First,
            fps: 24.0,
            play: true,
            repeat: true,
            speed: 1.0,
            start: 0.0,
            time: 0.0,
            hide: String::new(),
            crease: 30.0,
            look: Look::default(),
            stamp: 0,
            frame: 0.0,
        }
    }
}

/// A point light on the scene pipe: it lights a Neon Render's models, and
/// their glossy faces mirror it.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct LampParams {
    pub kind: LampKind,
    pub translate: [f32; 3],
    /// A sun's aim, Euler degrees as a Card's: it shines down its own -Z,
    /// as Blender's does. Where it stands only places its handle.
    pub rotate: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    /// Where its light has fallen to nothing.
    pub radius: f32,
}

impl Default for LampParams {
    fn default() -> Self {
        Self {
            kind: LampKind::Point,
            translate: [1.0, 1.0, 1.0],
            rotate: [-45.0, 30.0, 0.0],
            color: [1.0; 3],
            intensity: 2.0,
            radius: 5.0,
        }
    }
}

/// A point light falls off to nothing at its radius; a sun is a direction,
/// the same strength everywhere.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LampKind {
    #[default]
    Point,
    Sun,
}

impl LampParams {
    /// Toward a sun, in the world (its local +Z).
    pub fn toward(&self) -> Vec3 {
        let r = crate::scene3d::rotation(self.rotate);
        Vec3::new(r[0][2], r[1][2], r[2][2]).normalize_or(Vec3::Y)
    }
}

/// A directional light: where it is on screen (as a [`Look`]'s), its
/// colour and strength.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct DirLight {
    pub color: [f32; 3],
    pub strength: f32,
    pub angle: f32,
    pub height: f32,
}

impl Default for DirLight {
    fn default() -> Self {
        Self { color: [1.0; 3], strength: 0.0, angle: 0.0, height: 10.0 }
    }
}

impl DirLight {
    fn rgb(&self) -> [f32; 4] {
        let [r, g, b] = self.color.map(|c| c * self.strength);
        [r, g, b, 0.0]
    }
}

/// Toward a light at `angle` / `height` degrees: x right, y up, z toward
/// the viewer.
fn toward(angle: f32, height: f32) -> Vec3 {
    let (sa, ca) = angle.to_radians().sin_cos();
    let (sh, ch) = height.to_radians().sin_cos();
    Vec3::new(sa * ch, ca * ch, sh)
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct NeonRenderParams {
    pub size: (u32, u32),
    pub inherit: bool,
    /// Samples across the shutter; each is also jittered inside the pixel,
    /// so with the shutter at 0 they are antialiasing alone.
    pub samples: u32,
    /// Shutter open, as a fraction of a frame.
    pub shutter: f32,
    /// Where it sits about the frame: 0 centred, +0.5 opening on it.
    pub offset: f32,
    /// No perspective: the view is `ortho_width` scene units across.
    pub ortho: bool,
    pub ortho_width: f32,
    pub key: DirLight,
    pub left: DirLight,
    pub right: DirLight,
    pub ambient: [f32; 3],
    /// The lights hold their place in the world, not in the picture.
    pub world_lights: bool,
    /// What lines with a palette slot glow.
    pub palette: [[f32; 3]; PALETTE],
    /// Light spilling off what is brighter than `bloom_from`.
    pub bloom: f32,
    pub bloom_from: f32,
    /// How much of each wider blur counts: 0 tight, 1 wide.
    pub bloom_spread: f32,
    /// What [`lower`] made of the scene for this frame.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub lowered: Option<Arc<Lowered>>,
    /// Set by [`lower`] on the depth copy: the node whose layer it reads.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub depth_of: Option<NodeId>,
    /// Set by [`lower`]: Rec.709 to the working primaries.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub to_working: [[f32; 3]; 3],
}

impl Default for NeonRenderParams {
    fn default() -> Self {
        let mut palette = [[1.0; 3]; PALETTE];
        palette[0] = [5.36, 0.062, 0.062];
        palette[1] = [0.0, 0.784, 0.451];
        palette[2] = [3.434, 1.429, 0.107];
        palette[3] = [0.109, 0.153, 0.195];
        Self {
            size: (1920, 1080),
            inherit: true,
            samples: 16,
            shutter: 0.5,
            offset: 0.0,
            ortho: false,
            ortho_width: 4.0,
            key: DirLight { strength: 1.0, angle: 57.0, height: 30.0, ..Default::default() },
            left: DirLight { angle: -85.0, ..Default::default() },
            right: DirLight { angle: 90.0, ..Default::default() },
            ambient: [0.1; 3],
            world_lights: false,
            palette,
            bloom: 1.29,
            bloom_from: 1.0,
            bloom_spread: 0.7,
            lowered: None,
            depth_of: None,
            to_working: crate::color::IDENTITY,
        }
    }
}

/// A Neon Render's scene for a frame, a pose per shutter sample.
#[derive(Clone, Debug, PartialEq)]
pub struct Lowered {
    pub cams: Vec<CameraParams>,
    /// A model and its poses.
    pub models: Vec<(Arc<Model>, Vec<ModelParams>)>,
    /// Parallel to `models`: which picture (port `PICTURE_PORTS + j`) it is
    /// filled with.
    pub pictures: Vec<Option<usize>>,
    pub lamps: Vec<Vec<LampParams>>,
    /// Which nodes these are, for `topo_tag`.
    pub ids: Vec<NodeId>,
    pub depth_used: bool,
}

macro_rules! numbers {
    ($t:ty, $names:ident, $p:ident, [$($name:literal => $e:expr);* $(;)?]) => {
        const $names: &[&str] = &[$($name),*];
        impl $t {
            /// Every keyable number's name (after its prefix).
            pub fn names() -> &'static [&'static str] {
                $names
            }
            fn field(&mut self, name: &str) -> Option<&mut f32> {
                let $p = self;
                Some(match name {
                    $($name => &mut $e,)*
                    _ => return None,
                })
            }
            pub fn get(&self, name: &str) -> Option<f32> {
                self.clone().field(name).map(|v| *v)
            }
            pub fn set(&mut self, name: &str, v: f32) -> bool {
                match self.field(name) {
                    Some(f) => {
                        *f = v;
                        true
                    }
                    None => false,
                }
            }
        }
    };
}

numbers!(ModelParams, MODEL_NAMES, p, [
    "translate.x" => p.xform.translate[0];
    "translate.y" => p.xform.translate[1];
    "translate.z" => p.xform.translate[2];
    "rotate.x" => p.xform.rotate[0];
    "rotate.y" => p.xform.rotate[1];
    "rotate.z" => p.xform.rotate[2];
    "scale.x" => p.xform.scale[0];
    "scale.y" => p.xform.scale[1];
    "scale.z" => p.xform.scale[2];
    "speed" => p.speed;
    "start" => p.start;
    "time" => p.time;
    "brightness" => p.look.brightness;
    "outline" => p.look.outline;
    "line" => p.look.line;
    "color.r" => p.look.color[0];
    "color.g" => p.look.color[1];
    "color.b" => p.look.color[2];
    "fill.r" => p.look.fill[0];
    "fill.g" => p.look.fill[1];
    "fill.b" => p.look.fill[2];
    "scene light" => p.look.scene_light;
    "studio light" => p.look.studio_light;
    "studio.r" => p.look.studio_color[0];
    "studio.g" => p.look.studio_color[1];
    "studio.b" => p.look.studio_color[2];
    "light angle" => p.look.light_angle;
    "light height" => p.look.light_height;
    "eye distance" => p.look.eye_distance;
    "shininess" => p.look.shininess;
    "glint" => p.look.glint;
    "reflections" => p.look.reflections;
    "mirror depth" => p.look.mirror_depth;
    "mirror lean" => p.look.mirror_lean;
]);

numbers!(LampParams, LAMP_NAMES, p, [
    "translate.x" => p.translate[0];
    "translate.y" => p.translate[1];
    "translate.z" => p.translate[2];
    "color.r" => p.color[0];
    "color.g" => p.color[1];
    "color.b" => p.color[2];
    "intensity" => p.intensity;
    "radius" => p.radius;
    "rotate.x" => p.rotate[0];
    "rotate.y" => p.rotate[1];
    "rotate.z" => p.rotate[2];
]);

numbers!(NeonRenderParams, RENDER_NAMES, p, [
    "shutter" => p.shutter;
    "shutter offset" => p.offset;
    "width" => p.ortho_width;
    "key" => p.key.strength;
    "key.r" => p.key.color[0];
    "key.g" => p.key.color[1];
    "key.b" => p.key.color[2];
    "key angle" => p.key.angle;
    "key height" => p.key.height;
    "left" => p.left.strength;
    "left.r" => p.left.color[0];
    "left.g" => p.left.color[1];
    "left.b" => p.left.color[2];
    "left angle" => p.left.angle;
    "left height" => p.left.height;
    "right" => p.right.strength;
    "right.r" => p.right.color[0];
    "right.g" => p.right.color[1];
    "right.b" => p.right.color[2];
    "right angle" => p.right.angle;
    "right height" => p.right.height;
    "ambient.r" => p.ambient[0];
    "ambient.g" => p.ambient[1];
    "ambient.b" => p.ambient[2];
    "bloom" => p.bloom;
    "bloom from" => p.bloom_from;
    "bloom spread" => p.bloom_spread;
]);

/// Ours is row-major, glam's column-major.
fn glam_of(m: &Mat4) -> M4 {
    M4::from_cols_array_2d(m).transpose()
}

impl ModelParams {
    /// Seconds into the clip at `frame`.
    pub fn clip_time(&self) -> f32 {
        let played = if self.play { (self.frame - self.start) / self.fps.max(1e-3) * self.speed } else { 0.0 };
        played + self.time
    }

    pub fn hidden(&self) -> Vec<&str> {
        self.hide.split(',').map(str::trim).filter(|s| !s.is_empty()).collect()
    }

    /// Model space → world.
    pub fn placement(&self) -> M4 {
        glam_of(&self.xform.matrix())
    }

    /// The model's longest side in the world.
    fn size(&self, m: &Model) -> f32 {
        m.bounds.longest() * self.xform.scale.iter().fold(0.0f32, |a, s| a.max(s.abs()))
    }

    /// Place and scale the model so the default camera sees all of it.
    pub fn fit(&mut self, m: &Model) {
        let s = 0.45 / m.bounds.longest().max(1e-6);
        self.xform = Xform { translate: m.bounds.center().map(|c| -c * s), rotate: [0.0; 3], scale: [s; 3] };
    }

    /// A built-in shape at a size the default Camera frames (a quarter of
    /// Blender's), glowing in the look's colour (it has no vertex colours).
    pub fn primitive(shape: model3d::Shape) -> Self {
        let mut p = Self { shape, ..Default::default() };
        p.xform.scale = [0.25; 3];
        p.look.vertex_colors = false;
        p
    }

    pub fn load(&self) -> (Option<Arc<Model>>, Option<String>) {
        if self.shape != model3d::Shape::File {
            return (model3d::prim::model(self.shape, self.crease), None);
        }
        model3d::load(&self.path, self.crease)
    }

    /// What the panel shows under the file row.
    pub fn status(&self) -> String {
        let (m, err) = self.load();
        let mut s = match &m {
            Some(m) => {
                let lines = if m.picked > 0 && m.picked == m.lines.len() {
                    format!("{} lines from Blender", m.lines.len())
                } else if m.picked > 0 {
                    format!("{} lines, {} from Blender", m.lines.len(), m.picked)
                } else {
                    format!("{} crease lines (none picked in Blender)", m.lines.len())
                };
                let clips = m.rig.clips.len();
                format!("{} triangles, {lines}, {clips} clip{}", m.corners.len() / 3, if clips == 1 { "" } else { "s" })
            }
            None => String::new(),
        };
        if m.as_ref().is_some_and(|m| !m.has_uvs) {
            s += "; no UVs, so a picture on the image input lays on as one colour";
        }
        for n in m.iter().flat_map(|m| m.notes.iter()).take(3) {
            s += "; ";
            s += n;
        }
        if let Some(e) = err {
            s = if s.is_empty() { e } else { format!("{e} (showing the last good read: {s})") };
        }
        s
    }
}

/// The Models and Lamps behind a Neon Render's (or any) scene port, depth
/// first, each once.
pub fn scene_of(g: &Graph, from: NodeId) -> Vec<NodeId> {
    let (mut out, mut seen) = (Vec::new(), Vec::new());
    let mut stack = vec![from];
    while let Some(n) = stack.pop() {
        if seen.contains(&n) || g.disabled.contains(&n) {
            continue;
        }
        seen.push(n);
        match g.nodes.get(&n) {
            Some(NodeKind::Model3D(_) | NodeKind::Lamp3D(_)) => out.push(n),
            Some(NodeKind::Scene3D(p)) => {
                stack.extend((0..p.input_count()).rev().filter_map(|i| g.input_of(n, i)));
            }
            _ => {}
        }
    }
    out
}

impl NeonRenderParams {
    /// The shutter sample times, in frames about the frame.
    pub fn shutter_times(&self) -> Vec<f32> {
        let n = self.samples.clamp(1, MAX_SAMPLES as u32);
        let open = if n == 1 { 0.0 } else { self.shutter.max(0.0) };
        (0..n)
            .map(|i| if open > 0.0 { self.offset + open * ((i as f32 + 0.5) / n as f32 - 0.5) } else { 0.0 })
            .collect()
    }

    /// Everything `neongpu` draws, for a `w` x `h` picture.
    pub fn scene(&self, w: u32, h: u32) -> Scene {
        let (wf, hf) = (w.max(1) as f32, h.max(1) as f32);
        let mut s = Scene {
            palette: self.palette.map(|c| [c[0], c[1], c[2], 1.0]),
            bloom: [self.bloom.max(0.0), self.bloom_from.max(0.0), self.bloom_spread.clamp(0.0, 1.0), 0.0],
            ..Default::default()
        };
        let Some(l) = self.lowered.as_deref() else { return s };
        s.depth = l.depth_used;
        s.meshes = l.models.iter().map(|m| m.0.clone()).collect();
        let n = l.cams.len();
        for (i, cam) in l.cams.iter().enumerate() {
            let view = glam_of(&Xform { scale: [1.0; 3], ..cam.xform }.inverse_scaled([1.0; 3]));
            // Scene units across at one unit of distance (perspective), or
            // everywhere.
            let f_px = if self.ortho { wf / self.ortho_width.max(1e-6) } else { cam.focal_px(wf) };
            let near = cam.near.max(1e-4);
            let lit = |d: &DirLight| {
                let v = toward(d.angle, d.height);
                (if self.world_lights { view.transform_vector3(v) } else { v }).extend(0.0).to_array()
            };
            // What glossy faces mirror: the rest, each a ball of its
            // colour as it glows, and the lamps.
            let first_reflected = s.reflected.len() as u32;
            let any_glossy = l.models.iter().any(|(_, p)| p[i].look.reflections > 0.0);
            let px = hf / 1080.0;
            let mut draws = Vec::new();
            for (k, (m, poses)) in l.models.iter().enumerate() {
                let p = &poses[i];
                let places = m.rig.places(&p.clip, p.clip_time(), p.repeat, &p.hidden());
                let mv = view * p.placement();
                let size = p.size(m);
                let moved = m.travel(&places);
                let middle = mv.transform_point3(moved);
                if any_glossy && p.look.reflections <= 0.0 {
                    let c = if p.look.vertex_colors { m.mean_color } else { p.look.color };
                    let at = mv.transform_point3(Vec3::from(m.bounds.center()) + moved);
                    let [r, g, b] = c.map(|c| c * p.look.brightness);
                    s.reflected.push(Reflected { at: at.extend(REFLECTED_REACH * size).to_array(), color: [r, g, b, 0.0] });
                }
                let first_bone = s.bones.len();
                s.bones.extend(m.rig.bones(&places).iter().map(M4::to_cols_array_2d));
                let k_light = toward(p.look.light_angle, p.look.light_height);
                let k_light = if self.world_lights { view.transform_vector3(k_light) } else { k_light };
                let off = (p.look.eye_distance * size).max(1e-3);
                // The glint's eye: toward the camera, `off` away.
                let eye = if self.ortho { Vec3::Z } else { (-middle).normalize_or(Vec3::Z) };
                let lean = p.look.mirror_lean.to_radians();
                let [r, g, b] = p.look.fill;
                let [tr, tg, tb] = p.look.color;
                let [kr, kg, kb] = p.look.studio_color.map(|c| c * p.look.studio_light);
                let flags = p.look.vertex_colors as u32 + 2 * p.look.palette_lines as u32;
                let at = |v: Vec3, w: f32| v.extend(w).to_array();
                let texture = l.pictures.get(k).copied().flatten();
                let flags = flags + 4 * texture.is_some() as u32;
                draws.push(Draw {
                    mesh: k,
                    texture,
                    outline: p.look.outline > 0.0,
                    line: p.look.line > 0.0,
                    u: PlacedU {
                        mv: mv.to_cols_array_2d(),
                        fill: [r, g, b, p.look.shininess.max(1.0)],
                        tint: [tr, tg, tb, flags as f32],
                        widths: [p.look.outline * px, p.look.line * px, p.look.brightness, p.look.glint],
                        misc: [LINE_PULL * size, first_bone as f32, p.look.scene_light, p.look.reflections],
                        studio: [kr, kg, kb, 0.0],
                        lamp: at(middle + k_light * off, 0.0),
                        eye: at(middle + eye * off, 0.0),
                        mirror: [
                            p.look.mirror_depth,
                            MIRROR_SLANT * lean.sin(),
                            MIRROR_SLANT * lean.cos(),
                            0.0,
                        ],
                    },
                });
            }
            for lamp in &l.lamps {
                let p = &lamp[i];
                let [r, g, b] = p.color.map(|c| c * p.intensity);
                s.reflected.push(match p.kind {
                    LampKind::Point => {
                        let at = view.transform_point3(Vec3::from(p.translate));
                        Reflected { at: at.extend(p.radius.max(1e-4)).to_array(), color: [r, g, b, 1.0] }
                    }
                    LampKind::Sun => {
                        let to = view.transform_vector3(p.toward()).normalize_or(Vec3::Z);
                        Reflected { at: to.extend(0.0).to_array(), color: [r, g, b, 2.0] }
                    }
                });
            }
            // Each sample a different place inside the pixel.
            let (jx, jy) = if n > 1 { (halton(i + 1, 2) - 0.5, halton(i + 1, 3) - 0.5) } else { (0.0, 0.0) };
            let [ar, ag, ab] = self.ambient;
            let fw = glam::Mat3::from_cols_array_2d(&self.to_working).transpose().inverse();
            let fw = std::array::from_fn(|r| fw.row(r).extend(0.0).to_array());
            s.samples.push((
                FrameU {
                    lens: [2.0 * f_px / wf, 2.0 * f_px / hf, near, self.ortho as u32 as f32],
                    img: [wf, hf, 2.0 * jx / wf, 2.0 * jy / hf],
                    scale: [f_px, cam.far.max(near * 1.001), first_reflected as f32, s.reflected.len() as f32],
                    ambient: Vec4::new(ar, ag, ab, 0.0).to_array(),
                    key: self.key.rgb(),
                    key_dir: lit(&self.key),
                    left: self.left.rgb(),
                    left_dir: lit(&self.left),
                    right: self.right.rgb(),
                    right_dir: lit(&self.right),
                    from_working: fw,
                },
                draws,
            ));
        }
        s
    }
}

fn halton(mut i: usize, base: usize) -> f32 {
    let (mut f, mut r) = (1.0, 0.0);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

/// Lower every Neon Render in `g` (see the module docs). `at(node, dt)` is
/// the node `dt` frames from now, fully resolved; `None` uses the node as it
/// is in `g`. Run after animation and camera sources are applied.
pub fn lower(g: &mut Graph, at: &dyn Fn(NodeId, f32) -> Option<NodeKind>) {
    let mut ids: Vec<NodeId> = g
        .nodes
        .iter()
        .filter(|(_, k)| matches!(k, NodeKind::NeonRender(p) if p.lowered.is_none()))
        .map(|(id, _)| *id)
        .collect();
    if ids.is_empty() {
        return;
    }
    ids.sort_unstable();
    let to_working = crate::color::primaries_matrix(crate::color::Primaries::Rec709, g.working.primaries);
    let mut next = g.nodes.keys().copied().max().unwrap_or(0) + 1;
    for id in ids {
        let Some(NodeKind::NeonRender(params)) = g.nodes.get(&id) else { continue };
        let times = params.shutter_times();
        let pose = |n: NodeId, dt: f32| -> Option<NodeKind> {
            if dt != 0.0 {
                if let Some(k) = at(n, dt) {
                    return Some(k);
                }
            }
            g.nodes.get(&n).cloned().map(|mut k| {
                // Nothing keyed, but its clip still plays.
                if let NodeKind::Model3D(p) = &mut k {
                    p.frame += dt;
                }
                k
            })
        };
        let cam = g.input_of(id, CAMERA_PORT).filter(|c| matches!(g.nodes.get(c), Some(NodeKind::Camera3D(_))));
        let cams: Vec<CameraParams> = times
            .iter()
            .map(|dt| match cam.and_then(|c| pose(c, *dt)) {
                Some(NodeKind::Camera3D(c)) => c,
                _ => CameraParams::default(),
            })
            .collect();
        let scene = g.input_of(id, SCENE_PORT).map(|s| scene_of(g, s)).unwrap_or_default();
        let (mut models, mut lamps) = (Vec::new(), Vec::new());
        let (mut pictures, mut images) = (Vec::new(), Vec::new());
        for n in &scene {
            match g.nodes.get(n) {
                Some(NodeKind::Model3D(p)) => {
                    let Some(m) = p.load().0 else { continue };
                    let poses: Vec<ModelParams> = times
                        .iter()
                        .filter_map(|dt| match pose(*n, *dt) {
                            Some(NodeKind::Model3D(p)) => Some(p),
                            _ => None,
                        })
                        .collect();
                    if poses.len() == times.len() {
                        models.push((m, poses));
                        let img = g.input_port(*n, PICTURE_INPUT);
                        pictures.push(img.map(|_| images.len()));
                        images.extend(img);
                    }
                }
                Some(NodeKind::Lamp3D(_)) => {
                    let poses: Vec<LampParams> = times
                        .iter()
                        .filter_map(|dt| match pose(*n, *dt) {
                            Some(NodeKind::Lamp3D(p)) => Some(p),
                            _ => None,
                        })
                        .collect();
                    if poses.len() == times.len() {
                        lamps.push(poses);
                    }
                }
                _ => {}
            }
        }
        for port in [CAMERA_PORT, SCENE_PORT] {
            g.edges.remove(&(id, port));
            g.edge_out.remove(&(id, port));
        }
        for (j, (src, out)) in images.iter().enumerate() {
            g.connect_out(id, PICTURE_PORTS + j, *src, *out);
        }
        let depth_users: Vec<(NodeId, usize)> = g
            .edges
            .iter()
            .filter(|(k, s)| **s == id && g.edge_out.get(k).copied() == Some(1))
            .map(|(k, _)| *k)
            .collect();
        let viewed = g.view == Some(id) && g.view_out == 1;
        let depth_used = viewed || !depth_users.is_empty();
        let ids: Vec<NodeId> = cam.into_iter().chain(scene).collect();
        let lowered = Arc::new(Lowered { cams, models, pictures, lamps, ids, depth_used });
        let Some(NodeKind::NeonRender(p)) = g.nodes.get_mut(&id) else { continue };
        p.lowered = Some(lowered);
        p.to_working = to_working;
        if !depth_used {
            continue;
        }
        let mut kid = p.clone();
        kid.depth_of = Some(id);
        let kid_id = next;
        next += 1;
        g.nodes.insert(kid_id, NodeKind::NeonRender(kid));
        g.format_alias.insert(kid_id, id);
        if g.disabled.contains(&id) {
            g.disabled.insert(kid_id);
        }
        for (dst, input) in depth_users {
            g.connect_out(dst, input, kid_id, 0);
        }
        if viewed {
            g.view = Some(kid_id);
            g.view_out = 0;
        }
    }
}

macro_rules! orphan_def {
    ($t:ty, $name:expr, $tag:expr, $inputs:expr) => {
        impl NodeDef for $t {
            const NAME: &'static str = $name;
            const INPUTS: usize = $inputs;
            const MASK_INPUT: Option<usize> = None;
            const VEC4_SLOTS: usize = 0;
            fn topo_tag(&self) -> u64 {
                $tag
            }
            fn pack(&self, _span: &mut [f32]) {}
            fn emit(&self, _e: &mut Emit) -> String {
                "vec4f(0.0)".into()
            }
        }
    };
}

// A Model's one input is its picture (wired to the Neon Render by `lower`).
orphan_def!(ModelParams, "Model", 0x3D_30, 1);
orphan_def!(LampParams, "Lamp", 0x3D_1A, 0);

impl NeonRenderParams {
    /// The camera and the scene; lowered, the Models' pictures after them.
    pub fn input_count(&self) -> usize {
        match &self.lowered {
            Some(l) => PICTURE_PORTS + l.pictures.iter().flatten().count(),
            None => Self::INPUTS,
        }
    }
}

impl NodeDef for NeonRenderParams {
    const NAME: &'static str = "Neon Render";
    /// The camera and the scene (lowered away before codegen).
    const INPUTS: usize = 2;
    const MASK_INPUT: Option<usize> = None;
    /// Rec.709 → working rows; the far clip in a w lane.
    const VEC4_SLOTS: usize = 3;

    fn topo_tag(&self) -> u64 {
        let ids: &[NodeId] = self.lowered.as_ref().map_or(&[], |l| &l.ids);
        let pics: Vec<u32> =
            self.lowered.as_ref().map_or(Vec::new(), |l| l.pictures.iter().map(|p| p.map_or(u32::MAX, |p| p as u32)).collect());
        let h = crate::diskcache::content_hash(&[bytemuck::cast_slice(ids), bytemuck::cast_slice(&pics)]);
        0x4E_0E00 ^ h ^ (self.depth_of.is_some() as u64)
    }

    fn pack(&self, v: &mut [f32]) {
        for r in 0..3 {
            v[r * 4..r * 4 + 3].copy_from_slice(&self.to_working[r]);
        }
        let cam = self.lowered.as_ref().and_then(|l| l.cams.first().cloned()).unwrap_or_default();
        v[3] = cam.far.max(cam.near.max(1e-4) * 1.001);
        v[7] = 0.0;
        v[11] = 0.0;
    }

    fn emit(&self, e: &mut Emit) -> String {
        let slot = e.slot();
        let pos = e.pos().to_string();
        let t = e.neon_layer(self.depth_of.unwrap_or(e.node()), self.depth_of.is_some());
        let (_, fns) = e.color_helpers();
        fns.entry("neon_px".into()).or_insert_with(|| {
            "fn neon_px(s: vec4f, slot: u32) -> vec4f {
    return vec4f(dot(P.v[slot].xyz, s.rgb), dot(P.v[slot + 1u].xyz, s.rgb), dot(P.v[slot + 2u].xyz, s.rgb), s.a);
}
fn neon_depth(s: vec4f, slot: u32) -> vec4f {
    let d = select(P.v[slot].w, s.r, s.a >= 0.5);
    return vec4f(d, d, d, 1.0);
}
"
            .into()
        });
        let f = if self.depth_of.is_some() { "neon_depth" } else { "neon_px" };
        let out = e.fresh();
        e.line(format_args!("let {out} = {f}(sample_px({t}, {pos}), {slot}u);"));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(path: &str) -> ModelParams {
        let m = Model::from_parts(&[crate::model3d::mesh::cube_part([1.0; 4], None)], 30.0, Default::default());
        crate::model3d::insert(path, 30.0, m);
        ModelParams { path: path.into(), ..Default::default() }
    }

    #[test]
    fn every_number_round_trips_by_its_name() {
        fn check<T>(p: &mut T, names: &[&str], get: fn(&T, &str) -> Option<f32>, set: fn(&mut T, &str, f32) -> bool) {
            for (i, n) in names.iter().enumerate() {
                assert!(set(p, n, 10.0 + i as f32), "{n}");
            }
            for (i, n) in names.iter().enumerate() {
                assert_eq!(get(p, n), Some(10.0 + i as f32), "{n} shares a field");
            }
        }
        check(&mut ModelParams::default(), ModelParams::names(), ModelParams::get, ModelParams::set);
        check(&mut LampParams::default(), LampParams::names(), LampParams::get, LampParams::set);
        check(&mut NeonRenderParams::default(), NeonRenderParams::names(), NeonRenderParams::get, NeonRenderParams::set);
    }

    fn scene() -> Graph {
        let mut g = Graph::default();
        g.nodes.insert(1, NodeKind::Camera3D(CameraParams { focal: 85.0, ..Default::default() }));
        g.nodes.insert(2, NodeKind::Model3D(cube("neon-test-lower")));
        g.nodes.insert(3, NodeKind::Lamp3D(Default::default()));
        g.nodes.insert(4, NodeKind::Scene3D(crate::graph::SceneParams { inputs: 2 }));
        g.nodes.insert(5, NodeKind::NeonRender(NeonRenderParams { samples: 2, ..Default::default() }));
        g.edges.insert((4, 0), 2);
        g.edges.insert((4, 1), 3);
        g.edges.insert((5, CAMERA_PORT), 1);
        g.edges.insert((5, SCENE_PORT), 4);
        g
    }

    #[test]
    fn the_scene_lands_and_the_wires_go() {
        let mut g = scene();
        let empty = NeonRenderParams::default().topo_tag();
        lower(&mut g, &|_, _| None);
        assert!(g.input_of(5, 0).is_none() && g.input_of(5, 1).is_none());
        let Some(NodeKind::NeonRender(p)) = g.nodes.get(&5) else { panic!() };
        let l = p.lowered.as_ref().unwrap();
        assert_eq!((l.cams.len(), l.cams[0].focal), (2, 85.0));
        assert_eq!((l.models.len(), l.lamps.len(), l.depth_used), (1, 1, false));
        // Unkeyed, its clip still runs across the shutter.
        assert!(l.models[0].1[1].frame > l.models[0].1[0].frame);
        assert_ne!(p.topo_tag(), empty, "what is in the scene is topology");
        let s = p.scene(64, 36);
        assert_eq!((s.samples.len(), s.samples[0].1.len(), s.reflected.len()), (2, 1, 2));
    }

    #[test]
    fn moving_things_is_not_topology() {
        let tag = |move_by: f32| {
            let mut g = scene();
            if let Some(NodeKind::Model3D(p)) = g.nodes.get_mut(&2) {
                p.xform.translate[0] = move_by;
                p.look.brightness = move_by;
            }
            lower(&mut g, &|_, _| None);
            let NodeKind::NeonRender(p) = &g.nodes[&5] else { panic!() };
            p.topo_tag()
        };
        assert_eq!(tag(0.0), tag(3.0));
    }

    #[test]
    fn a_used_depth_output_is_its_own_node() {
        let mut g = scene();
        g.nodes.insert(9, NodeKind::Gamma(Default::default()));
        g.connect_out(9, 0, 5, 1);
        lower(&mut g, &|_, _| None);
        let kid = g.input_of(9, 0).unwrap();
        let Some(NodeKind::NeonRender(k)) = g.nodes.get(&kid) else { panic!() };
        assert_eq!(k.depth_of, Some(5));
        assert_eq!(g.format_alias.get(&kid), Some(&5));
        assert!(k.lowered.as_ref().unwrap().depth_used);
    }

    #[test]
    fn a_disabled_model_leaves_the_scene() {
        let mut g = scene();
        g.disabled.insert(2);
        assert_eq!(scene_of(&g, 4), vec![3]);
    }
}
