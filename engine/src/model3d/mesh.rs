//! Parts → the [`Model`] the renderer uploads: every triangle corner with
//! its face's normal (flat shading) and its smooth normal (the outline hull
//! is pushed out along it, so it stays closed at hard edges), and the edges
//! drawn as lines. Positions are each part's own; the bones carry them into
//! model space.

use super::read::Part;
use super::rig::{skin_point, Rig};
use glam::Vec3;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// One triangle corner, as the GPU reads it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Corner {
    pub pos: [f32; 3],
    /// The face's normal.
    pub normal: [f32; 3],
    /// The mean normal of every face at this place.
    pub smooth: [f32; 3],
    /// Linear rgba: the vertex colour, else the material's.
    pub color: [f32; 4],
    pub joints: [u16; 4],
    pub weights: [f32; 4],
    /// `TEXCOORD_0`: where on the Model's picture this corner sits.
    pub uv: [f32; 2],
}

/// One edge drawn as a line, as the GPU reads it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Line {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub color_a: [f32; 4],
    pub color_b: [f32; 4],
    pub joints_a: [u16; 4],
    pub joints_b: [u16; 4],
    pub weights_a: [f32; 4],
    pub weights_b: [f32; 4],
    /// The palette slot it glows in; -1 none, its colours.
    pub palette: f32,
}

/// The box a model fills, in model units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Bounds {
    pub fn center(&self) -> [f32; 3] {
        (0.5 * (Vec3::from(self.min) + Vec3::from(self.max))).to_array()
    }

    pub fn longest(&self) -> f32 {
        (Vec3::from(self.max) - Vec3::from(self.min)).max_element()
    }
}

#[derive(Clone, Debug)]
pub struct Model {
    /// Unique per read: what the GPU's copy is kept under.
    pub gen: u64,
    /// Three per triangle, counter-clockwise seen from outside.
    pub corners: Vec<Corner>,
    pub lines: Vec<Line>,
    /// Lines the file picked (the rest are creases).
    pub picked: usize,
    /// Where it is in its framing pose ([`Rig::framing`]).
    pub bounds: Bounds,
    /// The mean of its colours: what it looks like in a glossy face.
    pub mean_color: [f32; 3],
    pub rig: Rig,
    /// The nodes that carry geometry (a mesh's own, a skin's joints), and
    /// their mean place in the framing pose: how far the model has moved.
    movers: Vec<usize>,
    framed_at: Vec3,
    /// What was in the file and left out.
    pub notes: Vec<String>,
    /// Some part carried UVs: a picture can be laid on.
    pub has_uvs: bool,
}

impl PartialEq for Model {
    fn eq(&self, o: &Self) -> bool {
        self.gen == o.gen
    }
}

/// A vertex no skin carries rides bone 0 alone.
const UNSKINNED: ([u16; 4], [f32; 4]) = ([0; 4], [1.0, 0.0, 0.0, 0.0]);

fn mean_place(places: &[glam::Mat4], movers: &[usize]) -> Vec3 {
    if movers.is_empty() {
        return Vec3::ZERO;
    }
    movers.iter().filter_map(|n| places.get(*n)).map(|m| m.w_axis.truncate()).sum::<Vec3>() / movers.len() as f32
}

impl Model {
    /// Lines are the file's picks where a part has them, else the edges
    /// folding by `crease_deg` or more, and borders.
    pub fn from_parts(parts: &[Part], crease_deg: f32, rig: Rig) -> Self {
        static GEN: AtomicU64 = AtomicU64::new(1);
        let mut corners = Vec::new();
        let mut lines = Vec::new();
        let mut picked = 0;
        for part in parts {
            let bones = |i: u32| match (part.joints.get(i as usize), part.weights.get(i as usize)) {
                (Some(j), Some(w)) => (*j, *w),
                _ => UNSKINNED,
            };
            let smooth = smooth_normals(&part.positions, &part.triangles);
            for t in &part.triangles {
                let [a, b, c] = t.map(|i| Vec3::from(part.positions[i as usize]));
                let normal = (b - a).cross(c - a).normalize_or_zero().to_array();
                corners.extend(t.map(|i| {
                    let (joints, weights) = bones(i);
                    Corner {
                        pos: part.positions[i as usize],
                        normal,
                        smooth: smooth[i as usize],
                        color: part.colors[i as usize],
                        joints,
                        weights,
                        uv: part.uvs.get(i as usize).copied().unwrap_or_default(),
                    }
                }));
            }
            let edges: Vec<([u32; 2], i32)> = match &part.picked {
                Some(p) => {
                    picked += p.len();
                    p.clone()
                }
                None => {
                    crease_edges(&part.positions, &part.triangles, crease_deg).into_iter().map(|e| (e, -1)).collect()
                }
            };
            lines.extend(edges.iter().map(|&([a, b], slot)| {
                let ((joints_a, weights_a), (joints_b, weights_b)) = (bones(a), bones(b));
                Line {
                    a: part.positions[a as usize],
                    b: part.positions[b as usize],
                    color_a: part.colors[a as usize],
                    color_b: part.colors[b as usize],
                    joints_a,
                    joints_b,
                    weights_a,
                    weights_b,
                    palette: slot as f32,
                }
            }));
        }
        let framing = rig.framing();
        let bounds = bounds_posed(&corners, &rig, &framing);
        let mut used: Vec<usize> = corners.iter().flat_map(|c| c.joints.iter().zip(c.weights)).filter(|(_, w)| *w > 0.0).map(|(j, _)| *j as usize).collect();
        used.sort_unstable();
        used.dedup();
        let nodes = rig.rest.len();
        let mut movers: Vec<usize> = used
            .into_iter()
            .filter_map(|b| if b < nodes { Some(b) } else { rig.joints.get(b - nodes).map(|j| j.0) })
            .collect();
        movers.sort_unstable();
        movers.dedup();
        let framed_at = mean_place(&framing, &movers);
        let n = corners.len().max(1) as f32;
        let mut mean_color = [0.0f32; 3];
        for c in &corners {
            for k in 0..3 {
                mean_color[k] += c.color[k] / n;
            }
        }
        Self {
            gen: GEN.fetch_add(1, Ordering::Relaxed),
            corners,
            lines,
            picked,
            bounds,
            mean_color,
            rig,
            movers,
            framed_at,
            notes: Vec::new(),
            has_uvs: parts.iter().any(|p| p.has_uvs),
        }
    }

    /// How far the model has travelled from its framing pose, in model
    /// space: a clip that walks across the set takes its lights with it.
    pub fn travel(&self, places: &[glam::Mat4]) -> Vec3 {
        mean_place(places, &self.movers) - self.framed_at
    }
}

/// The box round every corner in a pose.
fn bounds_posed(corners: &[Corner], rig: &Rig, places: &[glam::Mat4]) -> Bounds {
    if corners.is_empty() {
        return Bounds::default();
    }
    let bones = rig.bones(places);
    let (mut min, mut max) = (Vec3::MAX, Vec3::MIN);
    for c in corners {
        let p = skin_point(&bones, c.joints, c.weights, c.pos);
        (min, max) = (min.min(p), max.max(p));
    }
    Bounds { min: min.to_array(), max: max.to_array() }
}

/// Positions closer than this (model units) are the same place.
const SNAP: f32 = 1e-4;

/// One id per position; equal ids mean the same place. glTF stores a
/// vertex once per distinct normal, colour and uv, so a cube arrives as 24
/// corners, not 8. Returns the ids and how many places there are.
fn weld(positions: &[[f32; 3]]) -> (Vec<u32>, usize) {
    let mut seen: HashMap<[i64; 3], u32> = HashMap::new();
    let ids = positions
        .iter()
        .map(|p| {
            let key = p.map(|v| (v / SNAP).round() as i64);
            let next = seen.len() as u32;
            *seen.entry(key).or_insert(next)
        })
        .collect();
    (ids, seen.len())
}

/// The area-weighted mean of the faces round each welded position.
fn smooth_normals(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let (ids, count) = weld(positions);
    let mut sums = vec![Vec3::ZERO; count];
    for t in triangles {
        let [a, b, c] = t.map(|i| Vec3::from(positions[i as usize]));
        let face = (b - a).cross(c - a);
        for i in t {
            sums[ids[*i as usize] as usize] += face;
        }
    }
    ids.iter().map(|&id| sums[id as usize].normalize_or_zero().to_array()).collect()
}

/// The edges to draw when the file picked none: where the surface folds by
/// at least `crease_deg`, and where it ends. A triangulated flat face shows
/// its border, not its diagonals.
fn crease_edges(positions: &[[f32; 3]], triangles: &[[u32; 3]], crease_deg: f32) -> Vec<[u32; 2]> {
    let (ids, _) = weld(positions);
    // Each welded edge: one pair of corners that draw it, and its faces.
    let mut faces: HashMap<(u32, u32), ([u32; 2], Vec<Vec3>)> = HashMap::new();
    for t in triangles {
        let [a, b, c] = t.map(|i| Vec3::from(positions[i as usize]));
        let n = (b - a).cross(c - a).normalize_or_zero();
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (wa, wb) = (ids[a as usize], ids[b as usize]);
            if wa != wb {
                faces.entry((wa.min(wb), wa.max(wb))).or_insert(([a, b], Vec::new())).1.push(n);
            }
        }
    }
    let fold = crease_deg.to_radians().cos();
    let mut edges: Vec<_> = faces
        .into_values()
        .filter(|(_, normals)| match normals.as_slice() {
            // (A hair over, so a crease of 0 takes flat edges too.)
            [a, b] => a.dot(*b) <= fold + 1e-5,
            _ => true, // a border, or where more than two faces meet
        })
        .map(|(corners, _)| corners)
        .collect();
    edges.sort_unstable(); // (the same model, the same lines, every load)
    edges
}

/// A 2-unit cube about the origin as glTF stores one: four corners a face,
/// two triangles each, wound outward. For tests.
#[doc(hidden)]
pub fn cube_part(color: [f32; 4], picked: Option<Vec<([u32; 2], i32)>>) -> Part {
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut triangles = Vec::new();
    for axis in 0..3 {
        for side in [-1.0f32, 1.0] {
            let n = Vec3::from_array(std::array::from_fn(|i| if i == axis { side } else { 0.0 }));
            let u = Vec3::from_array(std::array::from_fn(|i| if i == (axis + 1) % 3 { 1.0 } else { 0.0 }));
            let v = n.cross(u);
            let base = positions.len() as u32;
            for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                positions.push((n + u * su + v * sv).to_array());
                uvs.push([0.5 * (su + 1.0), 0.5 * (1.0 - sv)]);
            }
            triangles.push([base, base + 1, base + 2]);
            triangles.push([base, base + 2, base + 3]);
        }
    }
    let colors = vec![color; positions.len()];
    Part { name: "cube".into(), positions, colors, uvs, has_uvs: true, triangles, picked, ..Default::default() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_corner_faces_out_and_a_cube_has_twelve_lines() {
        let m = Model::from_parts(&[cube_part([1.0; 4], None)], 30.0, Rig::default());
        assert_eq!((m.corners.len(), m.lines.len()), (36, 12));
        for c in &m.corners {
            assert!(Vec3::from(c.normal).dot(c.pos.into()) > 0.0, "{c:?} faces in");
            let want = Vec3::from(c.pos).normalize();
            assert!(Vec3::from(c.smooth).distance(want) < 1e-5);
        }
        assert_eq!((m.bounds.center(), m.bounds.longest()), ([0.0; 3], 2.0));
    }

    #[test]
    fn a_crease_of_zero_draws_the_diagonals_too() {
        let m = Model::from_parts(&[cube_part([1.0; 4], None)], 0.0, Rig::default());
        assert_eq!(m.lines.len(), 18);
    }

    #[test]
    fn picked_edges_replace_the_creases_each_in_its_slot() {
        let p = cube_part([1.0; 4], Some(vec![([0, 1], -1), ([1, 2], 3)]));
        let m = Model::from_parts(&[p], 30.0, Rig::default());
        assert_eq!(m.lines.iter().map(|l| l.palette).collect::<Vec<_>>(), vec![-1.0, 3.0]);
        assert_eq!(m.picked, 2);
    }
}
