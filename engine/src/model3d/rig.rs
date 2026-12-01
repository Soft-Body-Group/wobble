//! What moves a model: its node tree, its skins' joints and its clips.
//!
//! Every vertex is carried by a blend of up to four BONES, matrices taking
//! it into model space. The bones are each node's place in turn (a mesh
//! that is not skinned rides its node, so a node animation moves it), then
//! each skin joint's (its place times its inverse bind matrix).

use glam::{Mat4, Quat, Vec3, Vec4};

/// A node's local translation, rotation, scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trs {
    pub t: Vec3,
    pub r: Quat,
    pub s: Vec3,
}

impl Trs {
    pub const IDENTITY: Self = Self { t: Vec3::ZERO, r: Quat::IDENTITY, s: Vec3::ONE };

    fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.s, self.r, self.t)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Path {
    Translation,
    Rotation,
    Scale,
}

/// How a channel gets from key to key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Blend {
    Step,
    Linear,
    /// `values` holds (in-tangent, value, out-tangent) per key.
    Cubic,
}

/// One node's keys for one of its properties.
#[derive(Clone, Debug)]
pub struct Channel {
    pub node: usize,
    pub path: Path,
    pub blend: Blend,
    /// Seconds, rising.
    pub times: Vec<f32>,
    /// xyz for translation and scale; xyzw for rotation.
    pub values: Vec<Vec4>,
}

#[derive(Clone, Debug)]
pub struct Clip {
    pub name: String,
    /// Seconds: the last key of any channel.
    pub duration: f32,
    pub channels: Vec<Channel>,
}

impl Clip {
    /// Set what the clip moves, `t` seconds in, on `locals`.
    pub fn apply(&self, t: f32, locals: &mut [Trs]) {
        for c in &self.channels {
            let Some(local) = locals.get_mut(c.node) else { continue };
            let v = c.sample(t);
            match c.path {
                Path::Translation => local.t = v.truncate(),
                Path::Rotation => {
                    local.r = Quat::from_vec4(v).try_normalize_or_identity();
                }
                Path::Scale => local.s = v.truncate(),
            }
        }
    }
}

trait NormalizeOr {
    fn try_normalize_or_identity(self) -> Quat;
}

impl NormalizeOr for Quat {
    fn try_normalize_or_identity(self) -> Quat {
        if self.length_squared() > 1e-12 {
            self.normalize()
        } else {
            Quat::IDENTITY
        }
    }
}

impl Channel {
    fn key(&self, i: usize) -> Vec4 {
        if self.blend == Blend::Cubic {
            self.values[3 * i + 1]
        } else {
            self.values[i]
        }
    }

    pub fn sample(&self, t: f32) -> Vec4 {
        let next = self.times.partition_point(|&k| k <= t);
        if next == 0 {
            return self.key(0);
        }
        if next >= self.times.len() {
            return self.key(self.times.len() - 1);
        }
        let (a, b) = (self.key(next - 1), self.key(next));
        let span = self.times[next] - self.times[next - 1];
        let f = if span > 0.0 { (t - self.times[next - 1]) / span } else { 0.0 };
        match self.blend {
            Blend::Step => a,
            Blend::Cubic => {
                let (m0, m1) = (self.values[3 * (next - 1) + 2] * span, self.values[3 * next] * span);
                let (f2, f3) = (f * f, f * f * f);
                a * (2.0 * f3 - 3.0 * f2 + 1.0) + m0 * (f3 - 2.0 * f2 + f) + b * (3.0 * f2 - 2.0 * f3) + m1 * (f3 - f2)
            }
            Blend::Linear => match self.path {
                Path::Rotation => Quat::from_vec4(a).slerp(Quat::from_vec4(b), f).into(),
                _ => a.lerp(b, f),
            },
        }
    }
}

/// Which of a model's clips play.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ClipPick {
    /// The file's first.
    #[default]
    First,
    /// Every clip at once: a file with an action per object.
    All,
    /// None: the rest pose.
    Rest,
    Named(String),
}

#[derive(Clone, Debug, Default)]
pub struct Rig {
    pub parents: Vec<Option<usize>>,
    /// Each node's name in the file ("" for none).
    pub names: Vec<String>,
    /// Each node's place in the file, before any clip.
    pub rest: Vec<Trs>,
    /// Every skin's joints in turn: (node, inverse bind matrix).
    pub joints: Vec<(usize, Mat4)>,
    pub clips: Vec<Clip>,
}

impl Rig {
    /// The bone of entry `joint` of `joints`. (A node's bone is its index.)
    pub fn joint_bone(&self, joint: usize) -> usize {
        self.rest.len() + joint
    }

    /// The clips `pick` plays.
    pub fn picked<'a>(&'a self, pick: &'a ClipPick) -> Vec<&'a Clip> {
        match pick {
            ClipPick::First => self.clips.iter().take(1).collect(),
            ClipPick::All => self.clips.iter().collect(),
            ClipPick::Rest => Vec::new(),
            ClipPick::Named(n) => self.clips.iter().filter(|c| c.name == *n).take(1).collect(),
        }
    }

    /// Every node's place in model space, `pick` playing at `time` seconds,
    /// the nodes whose name holds one of `hide` shrunk to nothing.
    pub fn places(&self, pick: &ClipPick, time: f32, repeat: bool, hide: &[&str]) -> Vec<Mat4> {
        let mut locals = self.rest.clone();
        let clips = self.picked(pick);
        // Clips played together loop together, over the longest.
        let length = clips.iter().map(|c| c.duration).fold(0.0f32, f32::max);
        let t = match (length > 0.0, repeat) {
            (false, _) => 0.0,
            (_, true) => time.rem_euclid(length),
            (_, false) => time.clamp(0.0, length),
        };
        for clip in clips {
            clip.apply(t, &mut locals);
        }
        for (i, name) in self.names.iter().enumerate() {
            if hide.iter().any(|h| !h.is_empty() && name.contains(h)) {
                locals[i].s = Vec3::ZERO;
            }
        }
        let mut places: Vec<Option<Mat4>> = vec![None; locals.len()];
        for node in 0..locals.len() {
            self.place(node, &locals, &mut places);
        }
        places.into_iter().map(|p| p.unwrap_or(Mat4::IDENTITY)).collect()
    }

    fn place(&self, node: usize, locals: &[Trs], places: &mut [Option<Mat4>]) -> Mat4 {
        if let Some(done) = places[node] {
            return done;
        }
        // (Marked first, so a malformed file with a cycle cannot recurse
        // forever.)
        places[node] = Some(Mat4::IDENTITY);
        let parent = match self.parents[node] {
            Some(p) => self.place(p, locals, places),
            None => Mat4::IDENTITY,
        };
        let place = parent * locals[node].matrix();
        places[node] = Some(place);
        place
    }

    /// The bones of a pose (at least one: a model with no nodes is drawn by
    /// the identity).
    pub fn bones(&self, places: &[Mat4]) -> Vec<Mat4> {
        let mut bones = places.to_vec();
        bones.extend(self.joints.iter().map(|(node, bind)| places[*node] * *bind));
        if bones.is_empty() {
            bones.push(Mat4::IDENTITY);
        }
        bones
    }

    /// The pose a model is framed by: the first clip's first moment, or the
    /// rest pose when it has none (a rigged character's rest is often a T).
    pub fn framing(&self) -> Vec<Mat4> {
        self.places(&ClipPick::First, 0.0, true, &[])
    }

    /// The file is a shot, not a set of moves to pick from: several clips,
    /// each moving objects no other does (Blender writes an action per
    /// object).
    pub fn is_shot(&self) -> bool {
        let mut by = std::collections::HashMap::new();
        for (i, c) in self.clips.iter().enumerate() {
            for ch in &c.channels {
                if *by.entry(ch.node).or_insert(i) != i {
                    return false;
                }
            }
        }
        self.clips.len() > 1
    }

    /// The rate the clips were baked at: one over the closest spacing of
    /// their keys, when that is a whole rate. Blender bakes a key a frame.
    pub fn baked_fps(&self) -> Option<f32> {
        let gap = self
            .clips
            .iter()
            .flat_map(|c| &c.channels)
            .flat_map(|c| c.times.windows(2).map(|w| w[1] - w[0]))
            .filter(|d| *d > 1e-4)
            .fold(f32::MAX, f32::min);
        let fps = 1.0 / gap;
        ((fps - fps.round()).abs() < 0.05 && (10.0..=240.0).contains(&fps)).then(|| fps.round())
    }
}

/// A point carried by up to four bones.
pub fn skin_point(bones: &[Mat4], joints: [u16; 4], weights: [f32; 4], p: [f32; 3]) -> Vec3 {
    let p = Vec3::from(p);
    joints
        .iter()
        .zip(weights)
        .filter(|(_, w)| *w > 0.0)
        .map(|(&j, w)| bones.get(j as usize).map_or(p, |b| b.transform_point3(p)) * w)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A root at x = 1 and a child 1 above it, which a clip slides along x.
    fn arm() -> Rig {
        let trs = |t: Vec3| Trs { t, ..Trs::IDENTITY };
        let slide = Channel {
            node: 1,
            path: Path::Translation,
            blend: Blend::Linear,
            times: vec![0.0, 1.0],
            values: vec![Vec4::new(0.0, 1.0, 0.0, 0.0), Vec4::new(2.0, 1.0, 0.0, 0.0)],
        };
        Rig {
            parents: vec![None, Some(0)],
            names: vec!["root".into(), "child".into()],
            rest: vec![trs(Vec3::X), trs(Vec3::Y)],
            joints: vec![(1, Mat4::from_translation(-Vec3::new(1.0, 1.0, 0.0)))],
            clips: vec![Clip { name: "slide".into(), duration: 1.0, channels: vec![slide] }],
        }
    }

    #[test]
    fn a_skinned_vertex_moves_with_its_joint() {
        let rig = arm();
        let joint = rig.joint_bone(0) as u16;
        let at = |pick, t| {
            let b = rig.bones(&rig.places(&pick, t, true, &[]));
            skin_point(&b, [joint, 0, 0, 0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.5, 0.0])
        };
        assert_eq!(at(ClipPick::Rest, 0.0), Vec3::new(1.0, 1.5, 0.0));
        assert_eq!(at(ClipPick::First, 0.5), Vec3::new(2.0, 1.5, 0.0));
    }

    #[test]
    fn a_clip_repeats_or_holds() {
        let rig = arm();
        let x = |t, rep| rig.places(&ClipPick::First, t, rep, &[])[1].transform_point3(Vec3::ZERO).x;
        assert_eq!(x(1.5, true), x(0.5, true));
        assert_eq!(x(-0.5, true), x(0.5, true));
        assert_eq!(x(1.5, false), 3.0);
        assert_eq!(x(-1.0, false), 1.0);
    }

    #[test]
    fn a_hidden_node_takes_its_children() {
        let p = arm().places(&ClipPick::Rest, 0.0, true, &["root"]);
        assert_eq!(p[1].transform_point3(Vec3::ONE), Vec3::X);
    }

    #[test]
    fn clips_on_different_objects_are_a_shot_and_loop_together() {
        let mut r = arm();
        assert!(!r.is_shot());
        let mut root = r.clips[0].clone();
        root.duration = 2.0;
        root.channels[0].node = 0;
        root.channels[0].times = vec![0.0, 2.0];
        r.clips.push(root);
        assert!(r.is_shot());
        let x = |t| r.places(&ClipPick::All, t, true, &[])[0].w_axis.x;
        assert_eq!(x(1.5), 1.5, "past the shorter one's end");
        r.clips[1].channels[0].node = 1;
        assert!(!r.is_shot());
    }

    #[test]
    fn a_cubic_channel_passes_through_its_keys() {
        let v = |x| Vec4::new(x, 0.0, 0.0, 0.0);
        let c = Channel {
            node: 0,
            path: Path::Translation,
            blend: Blend::Cubic,
            times: vec![0.0, 1.0],
            values: vec![v(0.0), v(1.0), v(0.0), v(0.0), v(3.0), v(0.0)],
        };
        assert_eq!(c.sample(0.0).x, 1.0);
        assert_eq!(c.sample(0.5).x, 2.0);
        assert_eq!(c.sample(1.0).x, 3.0);
    }

    #[test]
    fn the_baked_rate_is_read_off_the_keys() {
        let mut r = arm();
        assert_eq!(r.baked_fps(), None);
        r.clips[0].channels[0].times = vec![1.0 / 24.0, 2.0 / 24.0];
        assert_eq!(r.baked_fps(), Some(24.0));
    }
}
