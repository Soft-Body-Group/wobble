//! Built-in shapes for the Model node, for laying a shot out before the
//! real glTF assets arrive: Blender's Add > Mesh set, at Blender's sizes (a
//! cube 2 across, a sphere of radius 1), Y up. They become a [`Model`] the
//! same way a file does, so their lines are the edges folding past the
//! crease and everything a Neon Render does to a file it does to these.

use super::read::Part;
use super::{Model, Rig};
use glam::Vec3;
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::sync::{Arc, Mutex, OnceLock};

/// Where a Model's geometry comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Shape {
    /// A `.glb` / `.gltf` on disk (the Model's `path`).
    #[default]
    File,
    Cube,
    Sphere,
    Plane,
    Cylinder,
    Cone,
    Torus,
}

impl Shape {
    pub const ALL: [Shape; 7] =
        [Shape::File, Shape::Cube, Shape::Sphere, Shape::Plane, Shape::Cylinder, Shape::Cone, Shape::Torus];

    pub fn label(self) -> &'static str {
        match self {
            Shape::File => "glTF file",
            Shape::Cube => "cube",
            Shape::Sphere => "UV sphere",
            Shape::Plane => "plane",
            Shape::Cylinder => "cylinder",
            Shape::Cone => "cone",
            Shape::Torus => "torus",
        }
    }
}

/// Around a cylinder, cone, sphere or torus.
const SEGMENTS: usize = 32;
/// Pole to pole on the sphere.
const RINGS: usize = 16;
/// Round the torus's tube, and its sizes (Blender's).
const TUBE: usize = 12;
const TORUS_MAJOR: f32 = 1.0;
const TORUS_MINOR: f32 = 0.25;

#[derive(Default)]
struct Build {
    pos: Vec<[f32; 3]>,
    tris: Vec<[u32; 3]>,
}

impl Build {
    fn v(&mut self, p: Vec3) -> u32 {
        self.pos.push(p.to_array());
        self.pos.len() as u32 - 1
    }

    /// A triangle wound so it faces `out` (counter-clockwise seen from
    /// there, as glTF has it).
    fn tri(&mut self, a: u32, b: u32, c: u32, out: Vec3) {
        let p = |i: u32| Vec3::from(self.pos[i as usize]);
        let n = (p(b) - p(a)).cross(p(c) - p(a));
        self.tris.push(if n.dot(out) >= 0.0 { [a, b, c] } else { [a, c, b] });
    }

    fn quad(&mut self, a: u32, b: u32, c: u32, d: u32, out: Vec3) {
        self.tri(a, b, c, out);
        self.tri(a, c, d, out);
    }

    /// A flat disc of `SEGMENTS` round a middle, facing `out`.
    fn disc(&mut self, y: f32, r: f32, out: Vec3) {
        let mid = self.v(Vec3::new(0.0, y, 0.0));
        let rim: Vec<u32> = (0..SEGMENTS).map(|j| self.v(ring(j, r, y))).collect();
        for j in 0..SEGMENTS {
            self.tri(mid, rim[j], rim[(j + 1) % SEGMENTS], out);
        }
    }

    fn part(self, name: &str) -> Part {
        let colors = vec![[1.0; 4]; self.pos.len()];
        Part { name: name.into(), positions: self.pos, colors, triangles: self.tris, ..Default::default() }
    }
}

fn ring(j: usize, r: f32, y: f32) -> Vec3 {
    let (s, c) = (TAU * j as f32 / SEGMENTS as f32).sin_cos();
    Vec3::new(r * c, y, r * s)
}

fn cube() -> Build {
    let mut b = Build::default();
    for axis in 0..3 {
        for side in [-1.0f32, 1.0] {
            let n = Vec3::from_array(std::array::from_fn(|i| if i == axis { side } else { 0.0 }));
            let u = Vec3::from_array(std::array::from_fn(|i| if i == (axis + 1) % 3 { 1.0 } else { 0.0 }));
            let v = n.cross(u);
            let k = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(su, sv)| b.v(n + u * su + v * sv));
            b.quad(k[0], k[1], k[2], k[3], n);
        }
    }
    b
}

fn sphere() -> Build {
    let mut b = Build::default();
    let top = b.v(Vec3::Y);
    let bottom = b.v(-Vec3::Y);
    let rings: Vec<Vec<u32>> = (1..RINGS)
        .map(|i| {
            let (s, c) = (PI * i as f32 / RINGS as f32).sin_cos();
            (0..SEGMENTS).map(|j| b.v(ring(j, s, c))).collect()
        })
        .collect();
    let out = |b: &Build, ids: &[u32]| ids.iter().map(|i| Vec3::from(b.pos[*i as usize])).sum::<Vec3>();
    for j in 0..SEGMENTS {
        let k = (j + 1) % SEGMENTS;
        let (a, c) = (rings[0][j], rings[0][k]);
        let o = out(&b, &[top, a, c]);
        b.tri(top, a, c, o);
        let last = &rings[RINGS - 2];
        let (a, c) = (last[j], last[k]);
        let o = out(&b, &[bottom, a, c]);
        b.tri(bottom, a, c, o);
        for i in 0..RINGS - 2 {
            let q = [rings[i][j], rings[i][k], rings[i + 1][k], rings[i + 1][j]];
            let o = out(&b, &q);
            b.quad(q[0], q[1], q[2], q[3], o);
        }
    }
    b
}

fn plane() -> Build {
    let mut b = Build::default();
    let k = [(-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0)].map(|(x, z)| b.v(Vec3::new(x, 0.0, z)));
    b.quad(k[0], k[1], k[2], k[3], Vec3::Y);
    b
}

/// Radius 1 at the bottom, `top` at the top, 2 high.
fn tube(top: f32) -> Build {
    let mut b = Build::default();
    let lo: Vec<u32> = (0..SEGMENTS).map(|j| b.v(ring(j, 1.0, -1.0))).collect();
    let hi: Vec<u32> = (0..SEGMENTS).map(|j| b.v(ring(j, top.max(0.0), 1.0))).collect();
    for j in 0..SEGMENTS {
        let k = (j + 1) % SEGMENTS;
        let out = ring(j, 1.0, 0.0) + ring(k, 1.0, 0.0);
        if top > 0.0 {
            b.quad(lo[j], lo[k], hi[k], hi[j], out);
        } else {
            // The cone's point: a vertex a side, welded where lines are
            // found, so no face folds to nothing.
            b.tri(lo[j], lo[k], hi[j], out);
        }
    }
    b.disc(-1.0, 1.0, -Vec3::Y);
    if top > 0.0 {
        b.disc(1.0, top, Vec3::Y);
    }
    b
}

fn torus() -> Build {
    let mut b = Build::default();
    let at = |j: usize, t: usize| {
        let (s, c) = (TAU * t as f32 / TUBE as f32).sin_cos();
        let mid = ring(j, TORUS_MAJOR, 0.0);
        (mid + mid.normalize() * TORUS_MINOR * c + Vec3::Y * TORUS_MINOR * s, mid)
    };
    let ids: Vec<Vec<u32>> = (0..SEGMENTS).map(|j| (0..TUBE).map(|t| b.v(at(j, t).0)).collect()).collect();
    for j in 0..SEGMENTS {
        let k = (j + 1) % SEGMENTS;
        for t in 0..TUBE {
            let u = (t + 1) % TUBE;
            let q = [ids[j][t], ids[k][t], ids[k][u], ids[j][u]];
            let centre: Vec3 = q.iter().map(|i| Vec3::from(b.pos[*i as usize])).sum::<Vec3>() / 4.0;
            let mid = ring(j, TORUS_MAJOR, 0.0) + ring(k, TORUS_MAJOR, 0.0);
            let out = centre - mid.normalize() * TORUS_MAJOR;
            b.quad(q[0], q[1], q[2], q[3], out);
        }
    }
    b
}

/// The shape as a part, before it becomes a model.
pub fn part(shape: Shape) -> Option<Part> {
    let (b, name) = match shape {
        Shape::File => return None,
        Shape::Cube => (cube(), "cube"),
        Shape::Sphere => (sphere(), "sphere"),
        Shape::Plane => (plane(), "plane"),
        Shape::Cylinder => (tube(1.0), "cylinder"),
        Shape::Cone => (tube(0.0), "cone"),
        Shape::Torus => (torus(), "torus"),
    };
    Some(b.part(name))
}

/// The shape as a model with its lines at `crease` degrees, made once.
pub fn model(shape: Shape, crease: f32) -> Option<Arc<Model>> {
    static C: OnceLock<Mutex<HashMap<(Shape, i32), Arc<Model>>>> = OnceLock::new();
    let key = (shape, (crease * 100.0).round() as i32);
    let mut c = C.get_or_init(Default::default).lock().unwrap();
    if let Some(m) = c.get(&key) {
        return Some(m.clone());
    }
    let m = Arc::new(Model::from_parts(&[part(shape)?], key.1 as f32 / 100.0, Rig::default()));
    // A crease drag passes through hundreds: keep whole degrees.
    c.retain(|k, _| k.1 % 100 == 0);
    c.insert(key, m.clone());
    Some(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shape_faces_out() {
        for s in Shape::ALL.into_iter().skip(1) {
            let p = part(s).unwrap();
            // Blender's sizes: nothing past 1 from the origin (the torus's
            // tube aside).
            let reach = if s == Shape::Torus { TORUS_MAJOR + TORUS_MINOR } else { 3f32.sqrt() };
            assert!(p.positions.iter().all(|v| Vec3::from(*v).length() <= reach + 1e-4), "{s:?}");
            if s == Shape::Plane {
                continue;
            }
            // Closed: the signed volume is positive when every face points out.
            let vol: f32 = p
                .triangles
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|i| Vec3::from(p.positions[i as usize]));
                    a.dot(b.cross(c)) / 6.0
                })
                .sum();
            assert!(vol > 0.0, "{s:?} faces in ({vol})");
        }
    }

    #[test]
    fn a_cube_draws_its_twelve_edges_and_a_cylinder_its_two_rims() {
        assert_eq!(model(Shape::Cube, 30.0).unwrap().lines.len(), 12);
        assert_eq!(model(Shape::Cylinder, 30.0).unwrap().lines.len(), 2 * SEGMENTS);
        assert_eq!(model(Shape::Plane, 30.0).unwrap().lines.len(), 4);
        assert!(model(Shape::File, 30.0).is_none());
    }
}
