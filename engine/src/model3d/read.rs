//! A `.glb`, or a `.gltf` with its files beside it → one [`Part`] per mesh
//! node, and the rig.
//!
//! Read: triangle primitives, positions, `COLOR_0` (else the material's
//! base colour), `TEXCOORD_0` (the picture on a Model's image input is laid
//! on through it), indices, skins, animation clips, the Blender-picked edges
//! (see the module above). Not: the file's own textures, morph targets, compressed
//! meshes (Draco, meshopt), embedded cameras (`scene3d::import` reads
//! those).

use super::mesh::Model;
use super::rig::{Blend, Channel, Clip, Path as Prop, Rig, Trs};
use glam::{Mat4, Quat, Vec3, Vec4};
use gltf::buffer::Source;
use gltf::mesh::{Mode, Semantic};
use std::collections::HashMap;
use std::path::Path;

/// One mesh node's triangles, in its own space (for a skinned mesh, its
/// skin's bind space).
#[derive(Clone, Debug, Default)]
pub struct Part {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    /// Per vertex: up to four bones and their weights. Empty: every vertex
    /// rides bone 0.
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    /// Linear rgba per vertex.
    pub colors: Vec<[f32; 4]>,
    /// Per vertex: `TEXCOORD_0`, glTF's way up (v = 0 the top of the
    /// picture). Zero where the file has none.
    pub uvs: Vec<[f32; 2]>,
    /// Whether any primitive carried `TEXCOORD_0`.
    pub has_uvs: bool,
    /// Counter-clockwise seen from outside.
    pub triangles: Vec<[u32; 3]>,
    /// Edges picked to draw (indices into `positions`), each with its
    /// palette slot (-1 none).
    pub picked: Option<Vec<([u32; 2], i32)>>,
}

/// A parsed file and its buffers' bytes.
pub struct File {
    pub gltf: gltf::Gltf,
    pub buffers: Vec<Vec<u8>>,
}

/// Open a file and everything it points at.
pub fn open(path: &Path) -> Result<File, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    open_bytes(&bytes, |uri| {
        let file = dir.join(uri);
        std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))
    })
}

fn open_bytes(bytes: &[u8], read_uri: impl Fn(&str) -> Result<Vec<u8>, String>) -> Result<File, String> {
    let gltf = gltf::Gltf::from_slice(bytes).map_err(|e| {
        let s = e.to_string();
        if s.contains("extensionsRequired") {
            "the file needs an extension this does not read: export without mesh compression".into()
        } else {
            s
        }
    })?;
    let mut buffers = Vec::new();
    for b in gltf.buffers() {
        let data = match b.source() {
            Source::Bin => gltf.blob.clone().ok_or("the .glb has no binary chunk")?,
            Source::Uri(uri) => match uri.strip_prefix("data:") {
                Some(d) => base64(d.split_once(";base64,").ok_or("a data: buffer that is not base64")?.1)?,
                None => read_uri(&percent_decode(uri))?,
            },
        };
        if data.len() < b.length() {
            return Err("a buffer is shorter than the file says".into());
        }
        buffers.push(data);
    }
    Ok(File { gltf, buffers })
}

/// Read a model file. Errors say what to change in the export.
pub fn load(path: &Path, crease: f32) -> Result<Model, String> {
    build(&open(path)?, crease)
}

fn build(file: &File, crease: f32) -> Result<Model, String> {
    let gltf = &file.gltf;
    let mut notes = Vec::new();
    let (rig, skin_starts) = read_rig(file, &mut notes);
    let rest = rig.places(&super::rig::ClipPick::Rest, 0.0, true, &[]);
    let scene = gltf.default_scene().or_else(|| gltf.scenes().next()).ok_or("the file has no scene")?;
    let mut parts = Vec::new();
    let mut stack: Vec<_> = scene.nodes().collect();
    // (A malformed file can loop: each node once.)
    let mut seen = vec![false; gltf.nodes().count()];
    while let Some(node) = stack.pop() {
        if std::mem::replace(&mut seen[node.index()], true) {
            continue;
        }
        stack.extend(node.children());
        if let Some(mesh) = node.mesh() {
            let skin = node.skin().map(|s| rig.joint_bone(skin_starts[s.index()]));
            let mirrored = rest[node.index()].determinant() < 0.0;
            let part = read_part(&node, &mesh, skin, mirrored, file, &mut notes);
            if !part.triangles.is_empty() {
                parts.push(part);
            }
        }
    }
    if parts.is_empty() {
        return Err("no triangles in the file".into());
    }
    let mut model = Model::from_parts(&parts, crease, rig);
    model.notes = notes;
    Ok(model)
}

/// One mesh node: its triangle primitives joined. `skin`: the bone of its
/// skin's first joint. `mirrored`: its node is at rest, which turns
/// triangles inside out, so they are wound back.
fn read_part(
    node: &gltf::Node,
    mesh: &gltf::Mesh,
    skin: Option<usize>,
    mirrored: bool,
    file: &File,
    notes: &mut Vec<String>,
) -> Part {
    let name = node.name().or(mesh.name()).unwrap_or("").to_string();
    let mut part = Part { name: name.clone(), ..Default::default() };
    // Blender's index of each vertex, where the file carries it.
    let mut blender_ids: Vec<Option<u32>> = Vec::new();
    let data = |b: gltf::Buffer| file.buffers.get(b.index()).map(Vec::as_slice);
    for prim in mesh.primitives() {
        if prim.mode() != Mode::Triangles {
            notes.push(format!("{name}: skipped a {:?} primitive (triangles only)", prim.mode()));
            continue;
        }
        if prim.morph_targets().next().is_some() {
            notes.push(format!("{name}: shape keys are not read"));
        }
        let reader = prim.reader(data);
        let Some(positions) = reader.read_positions() else { continue };
        let base = part.positions.len() as u32;
        part.positions.extend(positions);
        let count = part.positions.len() - base as usize;
        match skin.zip(reader.read_joints(0)).zip(reader.read_weights(0)) {
            Some(((first, joints), weights)) => {
                part.joints.extend(joints.into_u16().map(|j| j.map(|j| (first + j as usize) as u16)));
                part.weights.extend(weights.into_f32());
            }
            // Else it rides its node.
            None => {
                part.joints.extend(std::iter::repeat_n([node.index() as u16, 0, 0, 0], count));
                part.weights.extend(std::iter::repeat_n([1.0, 0.0, 0.0, 0.0], count));
            }
        }
        part.joints.resize(part.positions.len(), [0; 4]);
        part.weights.resize(part.positions.len(), [1.0, 0.0, 0.0, 0.0]);
        let material = prim.material().pbr_metallic_roughness().base_color_factor();
        match reader.read_colors(0) {
            Some(colors) => part.colors.extend(colors.into_rgba_f32()),
            None => part.colors.extend(std::iter::repeat_n(material, count)),
        }
        part.colors.resize(part.positions.len(), material);
        match reader.read_tex_coords(0) {
            Some(uvs) => {
                part.uvs.extend(uvs.into_f32());
                part.has_uvs = true;
            }
            None => part.uvs.extend(std::iter::repeat_n([0.0; 2], count)),
        }
        part.uvs.resize(part.positions.len(), [0.0; 2]);
        let ids = prim
            .get(&Semantic::Extras("VERT_INDEX".into()))
            .filter(|a| a.size() == 4)
            .and_then(|a| gltf::accessor::Iter::<f32>::new(a, data))
            .map(|ids| ids.map(|id| Some(id as u32)).collect::<Vec<_>>());
        blender_ids.extend(ids.unwrap_or_else(|| vec![None; count]));
        let indices: Vec<u32> = match reader.read_indices() {
            Some(i) => i.into_u32().collect(),
            None => (0..count as u32).collect(),
        };
        if indices.iter().any(|&i| i as usize >= count) {
            notes.push(format!("{name}: an index past its vertices; its triangles are skipped"));
            continue;
        }
        part.triangles.extend(indices.chunks_exact(3).map(|t| {
            let t = [t[0] + base, t[1] + base, t[2] + base];
            if mirrored {
                [t[0], t[2], t[1]]
            } else {
                t
            }
        }));
    }
    let picked =
        node.extras().as_ref().and_then(|e| picked_edges(e.get())).map(|picked| our_edges(&picked, &blender_ids));
    match picked {
        Some(p) if p.is_empty() => notes
            .push(format!("{name}: picked edges found, but no _VERT_INDEX to place them; drawing creases")),
        p => part.picked = p,
    }
    part
}

/// Picked edges in Blender's vertex indices → ours: each Blender index to
/// the first of our vertices that carries it. An edge whose end no vertex
/// carries is left out.
fn our_edges(picked: &[([u32; 2], i32)], blender_ids: &[Option<u32>]) -> Vec<([u32; 2], i32)> {
    let mut ours = HashMap::new();
    for (i, id) in blender_ids.iter().enumerate() {
        if let Some(id) = id {
            ours.entry(*id).or_insert(i as u32);
        }
    }
    picked.iter().filter_map(|([a, b], slot)| Some(([*ours.get(a)?, *ours.get(b)?], *slot))).collect()
}

/// The picked edges in a node's extras JSON, each with its palette slot.
fn picked_edges(extras: &str) -> Option<Vec<([u32; 2], i32)>> {
    let extras: serde_json::Value = serde_json::from_str(extras).ok()?;
    // (A string of JSON inside the extras.)
    let inner: serde_json::Value = serde_json::from_str(extras.get("gltf_primitive_extras")?.as_str()?).ok()?;
    let edges: Vec<[u32; 2]> = serde_json::from_value(inner.get("visibleEdges")?.clone()).ok()?;
    let slots: Vec<i32> =
        inner.get("edgePalette").and_then(|p| serde_json::from_value(p.clone()).ok()).unwrap_or_default();
    Some(edges.into_iter().enumerate().map(|(i, e)| (e, slots.get(i).copied().unwrap_or(-1))).collect())
}

/// The rig, and where each skin's joints start in `Rig::joints`.
pub fn read_rig(file: &File, notes: &mut Vec<String>) -> (Rig, Vec<usize>) {
    let gltf = &file.gltf;
    let data = |b: gltf::Buffer| file.buffers.get(b.index()).map(Vec::as_slice);
    let mut parents = vec![None; gltf.nodes().count()];
    for node in gltf.nodes() {
        for child in node.children() {
            parents[child.index()] = Some(node.index());
        }
    }
    let names = gltf.nodes().map(|n| n.name().unwrap_or("").to_string()).collect();
    let rest = gltf
        .nodes()
        .map(|node| {
            let (t, r, s) = node.transform().decomposed();
            Trs { t: Vec3::from(t), r: Quat::from_array(r), s: Vec3::from(s) }
        })
        .collect();
    let mut joints = Vec::new();
    let mut skin_starts = Vec::new();
    for skin in gltf.skins() {
        skin_starts.push(joints.len());
        let binds: Vec<Mat4> = skin
            .reader(data)
            .read_inverse_bind_matrices()
            .map(|m| m.map(|m| Mat4::from_cols_array_2d(&m)).collect())
            .unwrap_or_default();
        for (i, joint) in skin.joints().enumerate() {
            joints.push((joint.index(), binds.get(i).copied().unwrap_or(Mat4::IDENTITY)));
        }
    }
    let clips = gltf.animations().map(|a| read_clip(&a, file, notes)).collect();
    (Rig { parents, names, rest, joints, clips }, skin_starts)
}

fn read_clip(anim: &gltf::Animation, file: &File, notes: &mut Vec<String>) -> Clip {
    use gltf::animation::util::ReadOutputs;
    use gltf::animation::Interpolation;
    let data = |b: gltf::Buffer| file.buffers.get(b.index()).map(Vec::as_slice);
    let name = anim.name().unwrap_or("").to_string();
    let mut channels = Vec::new();
    for channel in anim.channels() {
        let reader = channel.reader(data);
        let Some(times) = reader.read_inputs().map(Iterator::collect::<Vec<f32>>) else { continue };
        let xyz = |v: [f32; 3]| Vec4::new(v[0], v[1], v[2], 0.0);
        let (path, values): (Prop, Vec<Vec4>) = match reader.read_outputs() {
            Some(ReadOutputs::Translations(v)) => (Prop::Translation, v.map(xyz).collect()),
            Some(ReadOutputs::Rotations(v)) => (Prop::Rotation, v.into_f32().map(Vec4::from_array).collect()),
            Some(ReadOutputs::Scales(v)) => (Prop::Scale, v.map(xyz).collect()),
            _ => {
                let n = format!("clip {name}: shape key animation is not read");
                if !notes.contains(&n) {
                    notes.push(n);
                }
                continue;
            }
        };
        let blend = match channel.sampler().interpolation() {
            Interpolation::Step => Blend::Step,
            Interpolation::Linear => Blend::Linear,
            Interpolation::CubicSpline => Blend::Cubic,
        };
        let per_key = if blend == Blend::Cubic { 3 } else { 1 };
        if times.is_empty() || values.len() < times.len() * per_key {
            continue;
        }
        channels.push(Channel { node: channel.target().node().index(), path, blend, times, values });
    }
    let duration = channels.iter().filter_map(|c| c.times.last().copied()).fold(0.0, f32::max);
    Clip { name, duration, channels }
}

fn base64(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0);
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => return Err("a data: buffer is not base64".into()),
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

/// `%20` → ` ` and so on, for file names in URIs.
fn percent_decode(uri: &str) -> String {
    let bytes = uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = bytes
            .get(i + 1..i + 3)
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match (bytes[i], hex) {
            (b'%', Some(byte)) => {
                out.push(byte);
                i += 3;
            }
            (b, _) => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A triangle as a whole `.gltf`, its buffer embedded: positions, then
    /// `_VERT_INDEX`, then two keys of a translation.
    fn triangle() -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for v in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            bytes.extend(v.to_le_bytes());
        }
        for v in [7.0f32, 8.0, 9.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0] {
            bytes.extend(v.to_le_bytes());
        }
        const ABC: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let b64: String = bytes
            .chunks(3)
            .flat_map(|c| {
                let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
                (0..4)
                    .map(move |k| if k <= c.len() { ABC[(n >> (18 - 6 * k) & 63) as usize] as char } else { '=' })
                    .collect::<Vec<_>>()
            })
            .collect();
        format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],
"nodes":[{{"name":"tri","mesh":0,"extras":{{"gltf_primitive_extras":"{{\"visibleEdges\": [[7, 9]], \"edgePalette\": [2]}}"}}}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"_VERT_INDEX":1}}}}]}}],
"animations":[{{"name":"move","channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}}],
"samplers":[{{"input":2,"output":3,"interpolation":"LINEAR"}}]}}],
"buffers":[{{"byteLength":80,"uri":"data:application/octet-stream;base64,{b64}"}}],
"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":12}},
{{"buffer":0,"byteOffset":48,"byteLength":8}},{{"buffer":0,"byteOffset":56,"byteLength":24}}],
"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
{{"bufferView":1,"componentType":5126,"count":3,"type":"SCALAR"}},
{{"bufferView":2,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}},
{{"bufferView":3,"componentType":5126,"count":2,"type":"VEC3"}}]}}"#
        )
    }

    #[test]
    fn a_file_reads_with_its_picked_edges_and_its_clip() {
        let f = open_bytes(triangle().as_bytes(), |u| Err(format!("{u}: gone"))).unwrap();
        let m = build(&f, 30.0).unwrap();
        assert_eq!(m.corners.len(), 3);
        assert_eq!(m.lines.len(), 1, "only the picked edge");
        assert_eq!((m.lines[0].a, m.lines[0].b, m.lines[0].palette), ([0.0; 3], [0.0, 1.0, 0.0], 2.0));
        let p = m.rig.places(&super::super::rig::ClipPick::First, 0.5, true, &[]);
        assert_eq!(p[0].w_axis.truncate(), Vec3::new(0.0, 0.0, 2.0));
        assert_eq!(m.travel(&p), Vec3::new(0.0, 0.0, 2.0));
    }

    #[test]
    fn picked_edges_need_the_vertex_index() {
        let s = triangle().replace(",\"_VERT_INDEX\":1", "");
        let m = build(&open_bytes(s.as_bytes(), |_| unreachable!()).unwrap(), 30.0).unwrap();
        assert_eq!(m.lines.len(), 3, "falls back to the borders");
        assert!(m.notes[0].contains("_VERT_INDEX"));
    }

    #[test]
    fn a_picked_edge_lands_on_the_first_vertex_of_each_blender_index() {
        let ids = [Some(5), None, Some(7), Some(5)];
        assert_eq!(our_edges(&[([5, 7], 2), ([7, 9], -1)], &ids), vec![([0, 2], 2)]);
    }

    #[test]
    fn file_names_in_uris_are_decoded() {
        assert_eq!(percent_decode("my%20ship.bin"), "my ship.bin");
        assert_eq!(percent_decode("100%"), "100%");
    }
}
