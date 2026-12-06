//! The drawing state of a GXM context and the draw calls: what the game sets before each `sceGxmDraw` is recorded,
//! and every draw is kept as a [`DrawCall`] snapshot for a renderer to consume. Nothing is rasterised here.
//!
//! Floating-point arguments arrive in `s0..`: measured on the game's `sceGxmSetViewport` calls, which carry
//! 480, 480, 272, -272, 0, 0 there and nothing meaningful in `r1..r3`.
//!
//! Prototypes come from the public vita-headers (`gxm.h`); the choices the headers do not state are listed in
//! docs/SOURCES.md.
use crate::patcher::VertexLayout;
use crate::{Error, Kernel, Res};
use loader::Memory;
use std::collections::HashMap;

pub const SCE_GXM_SET_VIEWPORT_ENABLE: u32 = 0x814f_61eb;
pub const SCE_GXM_SET_VIEWPORT: u32 = 0x3eb3_380b;
pub const SCE_GXM_SET_VERTEX_STREAM: u32 = 0x895d_f2e9;
pub const SCE_GXM_DRAW: u32 = 0xbc05_9afc;
pub const SCE_GXM_SET_VERTEX_PROGRAM: u32 = 0x31ff_8abd;
pub const SCE_GXM_SET_FRAGMENT_PROGRAM: u32 = 0xad2f_48d9;
pub const SCE_GXM_SET_UNIFORM_DATA_F: u32 = 0x65dd_0c84;
pub const SCE_GXM_SET_FRONT_STENCIL_REF: u32 = 0x8fa6_fe44;
pub const SCE_GXM_SET_FRONT_STENCIL_FUNC: u32 = 0xb864_5a9a;
pub const SCE_GXM_SET_FRONT_POLYGON_MODE: u32 = 0xfd93_209d;
pub const SCE_GXM_SET_BACK_POLYGON_MODE: u32 = 0xf66e_c6fe;
pub const SCE_GXM_RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER: u32 = 0x7b1f_abb6;
pub const SCE_GXM_RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER: u32 = 0x9711_8913;
pub const SCE_GXM_SET_FRAGMENT_TEXTURE: u32 = 0x29c3_4df5;
pub const SCE_GXM_SET_CULL_MODE: u32 = 0xe1ca_72ae;
pub const SCE_GXM_SET_FRONT_DEPTH_FUNC: u32 = 0x14bd_831f;
pub const SCE_GXM_SET_FRONT_DEPTH_WRITE_ENABLE: u32 = 0xf32c_bf34;

/// `SCE_GXM_ERROR_NOT_WITHIN_SCENE` and `SCE_GXM_ERROR_INVALID_VALUE`.
pub const ERR_NOT_WITHIN_SCENE: u32 = 0x805b_0006;
const ERR_INVALID_VALUE: u32 = 0x805b_0003;
/// `SCE_GXM_ERROR_RESERVE_FAILED`.
pub const ERR_RESERVE_FAILED: u32 = 0x805b_000b;
/// A context has eight vertex streams (`SCE_GXM_MAX_VERTEX_STREAMS`).
pub const MAX_VERTEX_STREAMS: usize = 8;
/// A stage has sixteen texture units (`SCE_GXM_MAX_TEXTURE_UNITS`).
pub const MAX_TEXTURE_UNITS: usize = 16;
/// Where the default uniform buffers live: one 64 KiB buffer per context slot, mapped on first use.
const UNIFORM_REGION: u32 = 0x6030_0000;
const UNIFORM_BUFFER_SIZE: u32 = 0x1_0000;
/// Each context slot has a vertex buffer and then a fragment buffer.
const UNIFORM_SLOTS: u32 = 16;
/// Most floats one `sceGxmSetUniformDataF` may copy.
const MAX_UNIFORM_FLOATS: u32 = 4096;
/// Draws kept for the scene being recorded.
const MAX_DRAWS: usize = 65536;

/// The stencil function of one side: function, the three operations, then the two masks and the reference.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stencil {
    pub func: u32,
    pub stencil_fail: u32,
    pub depth_fail: u32,
    pub depth_pass: u32,
    pub compare_mask: u8,
    pub write_mask: u8,
    pub reference: u32,
}

/// What a context holds between draws.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContextState {
    /// `SceGxmViewportMode` as given, and the six values of `sceGxmSetViewport` (offset and scale for x, y, z).
    pub viewport_mode: u32,
    pub viewport: Option<[f32; 6]>,
    pub vertex_program: u32,
    pub fragment_program: u32,
    pub streams: [u32; MAX_VERTEX_STREAMS],
    pub front_stencil: Stencil,
    pub front_polygon_mode: u32,
    pub back_polygon_mode: u32,
    /// The four control words of the texture in each fragment unit, copied when it was set.
    pub fragment_textures: [Option<[u32; 4]>; MAX_TEXTURE_UNITS],
    pub cull_mode: u32,
    pub front_depth_func: u32,
    pub front_depth_write: u32,
    /// The default uniform buffers of the two stages, once reserved.
    pub vertex_uniform_buffer: u32,
    pub fragment_uniform_buffer: u32,
    /// How many bytes of each buffer `sceGxmSetUniformDataF` has written since it was reserved.
    pub vertex_uniform_used: u32,
    pub fragment_uniform_used: u32,
}

/// One `sceGxmDraw`: the call and the state it ran with.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawCall {
    pub primitive: u32,
    pub index_format: u32,
    pub index_data: u32,
    pub index_count: u32,
    pub state: ContextState,
    /// The guest address of the program header behind each program handle when the draw was made (0 when the
    /// handle is not a built program), because a released program's handle can be reused.
    pub vertex_program_header: u32,
    pub fragment_program_header: u32,
    /// How the vertex program reads its streams (empty when the handle is not a built vertex program).
    pub vertex_layout: VertexLayout,
    /// The indices the draw used, widened to `u32`.
    pub indices: Vec<u32>,
    /// For each stream the program declares, the bytes of vertices `0..=max index` (empty when the stream is not
    /// set or unreadable), so later writes to the game's buffers cannot change a recorded draw.
    pub stream_data: Vec<Vec<u8>>,
    /// What the used part of each default uniform buffer held when the draw was made.
    pub vertex_uniforms: Vec<u8>,
    pub fragment_uniforms: Vec<u8>,
}

/// The most bytes one stream of one draw snapshot keeps.
const MAX_STREAM_SNAPSHOT: usize = 1 << 20;
/// The most stream bytes the draws of one scene keep together (the last scene is kept too, so twice this at most).
/// A draw that would pass it keeps its layout and indices but no stream bytes.
const MAX_SCENE_GEOMETRY: usize = 32 << 20;
/// The most indices one draw snapshot keeps.
const MAX_INDICES: u32 = 1 << 16;

/// The indices a draw reads: `SCE_GXM_INDEX_FORMAT_U16` is 0 and `U32` is 0x0100_0000 (vita-headers `gxm.h`). An unreadable
/// array, an unknown format or too many indices give none.
fn read_indices(memory: &Memory, format: u32, data: u32, count: u32) -> Vec<u32> {
    let width = match format {
        0 => 2,
        0x0100_0000 => 4,
        _ => return Vec::new(),
    };
    if data == 0 || count == 0 || count > MAX_INDICES {
        return Vec::new();
    }
    let Ok(bytes) = memory.read(data, count as usize * width) else {
        return Vec::new();
    };
    bytes
        .chunks_exact(width)
        .map(|c| match width {
            2 => u16::from_le_bytes([c[0], c[1]]) as u32,
            _ => u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
        })
        .collect()
}

#[derive(Debug, Default)]
pub struct Draws {
    contexts: HashMap<u32, ContextState>,
    uniform_mapped: bool,
    /// The uniform-buffer slot (0..8) each context that reserved one holds, until it is destroyed.
    uniform_slots: HashMap<u32, u32>,
    /// The draws of the scene being recorded, and of the last scene that ended.
    pub current: Vec<DrawCall>,
    pub last_scene: Vec<DrawCall>,
    /// Every draw since the library started.
    pub total: u64,
    /// Bytes of stream data the scene being recorded keeps.
    geometry_bytes: usize,
}

impl Draws {
    pub fn context(&self, context: u32) -> Option<&ContextState> {
        self.contexts.get(&context)
    }
}

impl Kernel {
    /// Forgets the state of one context (it was destroyed).
    pub(crate) fn draw_forget(&mut self, context: u32) {
        self.draws.contexts.remove(&context);
        self.draws.uniform_slots.remove(&context);
    }

    /// Forgets everything (the library was terminated); the uniform region stays mapped.
    pub(crate) fn draw_reset(&mut self) {
        let mapped = self.draws.uniform_mapped;
        self.draws = Draws {
            uniform_mapped: mapped,
            ..Draws::default()
        };
    }

    /// The scene ended: its draws are the last scene's.
    pub(crate) fn draw_end_scene(&mut self) {
        self.draws.last_scene = std::mem::take(&mut self.draws.current);
    }

    /// A scene began: it starts with no draws.
    pub(crate) fn draw_begin_scene(&mut self) {
        self.draws.current.clear();
        self.draws.geometry_bytes = 0;
    }

    /// The draws of the scene being recorded and of the last scene that ended.
    pub fn draws(&self) -> &Draws {
        &self.draws
    }

    /// The state calls and `sceGxmDraw`; `None` when `nid` is not one of them. `stack` is the caller's stack pointer.
    pub(crate) fn draw_call(
        &mut self,
        nid: u32,
        [a0, a1, a2, a3]: [u32; 4],
        stack: u32,
        fp: [u32; 6],
        memory: &mut Memory,
    ) -> Result<Option<Res>, Error> {
        let arg = |n: u32| memory.read_u32(stack + 4 * n).map_err(Error::Memory);
        let ret = |v: u32| Ok(Some(Res::Ret(v)));
        if nid == SCE_GXM_SET_UNIFORM_DATA_F {
            // `sceGxmSetUniformDataF(buffer, parameter, componentOffset, componentCount, sourceData)`: the floats
            // go `resourceIndex + componentOffset` words into the buffer (the resource index is the fourth word of
            // the parameter entry).
            let source = arg(0)?;
            if a3 == 0 || a3 > MAX_UNIFORM_FLOATS {
                return ret(ERR_INVALID_VALUE);
            }
            let resource = memory
                .read_u32(a1.wrapping_add(12))
                .map_err(Error::Memory)?;
            let at = a0
                .checked_add(resource.saturating_add(a2).saturating_mul(4))
                .ok_or(Error::BadArgument { nid })?;
            let bytes = memory
                .read(source, 4 * a3 as usize)
                .map_err(Error::Memory)?
                .to_vec();
            memory.write(at, &bytes).map_err(Error::Memory)?;
            // Remember how much of the buffer holds data, for the snapshot a draw takes.
            let used = at - a0 + 4 * a3;
            for state in self.draws.contexts.values_mut() {
                if state.vertex_uniform_buffer == a0 {
                    state.vertex_uniform_used = state.vertex_uniform_used.max(used);
                }
                if state.fragment_uniform_buffer == a0 {
                    state.fragment_uniform_used = state.fragment_uniform_used.max(used);
                }
            }
            return ret(0);
        }
        let known = matches!(
            nid,
            SCE_GXM_SET_VIEWPORT_ENABLE
                | SCE_GXM_SET_VIEWPORT
                | SCE_GXM_SET_VERTEX_STREAM
                | SCE_GXM_DRAW
                | SCE_GXM_SET_VERTEX_PROGRAM
                | SCE_GXM_SET_FRAGMENT_PROGRAM
                | SCE_GXM_SET_FRONT_STENCIL_REF
                | SCE_GXM_SET_FRONT_STENCIL_FUNC
                | SCE_GXM_SET_FRONT_POLYGON_MODE
                | SCE_GXM_SET_BACK_POLYGON_MODE
                | SCE_GXM_RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER
                | SCE_GXM_RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER
                | SCE_GXM_SET_CULL_MODE
                | SCE_GXM_SET_FRAGMENT_TEXTURE
                | SCE_GXM_SET_FRONT_DEPTH_FUNC
                | SCE_GXM_SET_FRONT_DEPTH_WRITE_ENABLE
        );
        if !known {
            return Ok(None);
        }
        // Everything below takes the context first.
        if !self.gxm.has_context(a0) {
            return if matches!(
                nid,
                SCE_GXM_DRAW | SCE_GXM_SET_VERTEX_STREAM | SCE_GXM_SET_FRAGMENT_TEXTURE
            ) || nid == SCE_GXM_RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER
                || nid == SCE_GXM_RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER
            {
                ret(ERR_INVALID_VALUE)
            } else {
                Err(Error::BadArgument { nid })
            };
        }
        // Read what the call needs from the stack before anything changes.
        let extra = match nid {
            SCE_GXM_SET_FRONT_STENCIL_FUNC => [arg(0)?, arg(1)?, arg(2)?],
            SCE_GXM_DRAW => [arg(0)?, 0, 0],
            _ => [0; 3],
        };
        if nid == SCE_GXM_RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER
            || nid == SCE_GXM_RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER
        {
            return self.reserve_uniform_buffer(nid, a0, a1, memory);
        }
        if nid == SCE_GXM_DRAW {
            // `sceGxmDraw(context, primType, indexType, indexData, indexCount)`.
            if self.gxm.scene_context() != Some(a0) {
                return ret(ERR_NOT_WITHIN_SCENE);
            }
            let state = self.draws.contexts.entry(a0).or_default().clone();
            if state.vertex_program == 0 || state.fragment_program == 0 {
                return ret(ERR_INVALID_VALUE);
            }
            let snapshot = |buffer: u32, used: u32| -> Result<Vec<u8>, Error> {
                if buffer == 0 || used == 0 {
                    return Ok(Vec::new());
                }
                Ok(memory
                    .read(buffer, used as usize)
                    .map_err(Error::Memory)?
                    .to_vec())
            };
            let vertex_uniforms = snapshot(state.vertex_uniform_buffer, state.vertex_uniform_used)?;
            let fragment_uniforms =
                snapshot(state.fragment_uniform_buffer, state.fragment_uniform_used)?;
            let header = |handle: u32| self.patchers.program_of(handle).map_or(0, |(h, _)| h);
            let (vertex_program_header, fragment_program_header) =
                (header(state.vertex_program), header(state.fragment_program));
            let vertex_layout = self
                .patchers
                .vertex_layout(state.vertex_program)
                .cloned()
                .unwrap_or_default();
            let indices = read_indices(memory, a2, a3, extra[0]);
            let vertices = indices.iter().max().map_or(0, |m| *m as usize + 1);
            let mut budget = MAX_SCENE_GEOMETRY - self.draws.geometry_bytes;
            let stream_data: Vec<Vec<u8>> = vertex_layout
                .streams
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let address = state.streams.get(i).copied().unwrap_or(0);
                    let len = vertices.saturating_mul(s.stride as usize);
                    if address == 0 || len == 0 || len > MAX_STREAM_SNAPSHOT || len > budget {
                        return Vec::new();
                    }
                    let bytes = memory
                        .read(address, len)
                        .map(<[u8]>::to_vec)
                        .unwrap_or_default();
                    budget -= bytes.len();
                    bytes
                })
                .collect();
            self.draws.total += 1;
            if self.draws.current.len() < MAX_DRAWS {
                self.draws.geometry_bytes = MAX_SCENE_GEOMETRY - budget;
                self.draws.current.push(DrawCall {
                    vertex_layout,
                    indices,
                    stream_data,
                    vertex_program_header,
                    fragment_program_header,
                    vertex_uniforms,
                    fragment_uniforms,
                    primitive: a1,
                    index_format: a2,
                    index_data: a3,
                    index_count: extra[0],
                    state,
                });
            }
            return ret(0);
        }
        if nid == SCE_GXM_SET_VERTEX_STREAM && a1 as usize >= MAX_VERTEX_STREAMS {
            return ret(ERR_INVALID_VALUE);
        }
        // `sceGxmSetFragmentTexture(context, textureIndex, texture)`: the descriptor is copied now.
        let texture = if nid == SCE_GXM_SET_FRAGMENT_TEXTURE {
            if a1 as usize >= MAX_TEXTURE_UNITS {
                return ret(ERR_INVALID_VALUE);
            }
            let mut words = [0u32; 4];
            for (i, w) in words.iter_mut().enumerate() {
                *w = memory
                    .read_u32(
                        a2.checked_add(4 * i as u32)
                            .ok_or(Error::BadArgument { nid })?,
                    )
                    .map_err(Error::Memory)?;
            }
            words
        } else {
            [0; 4]
        };
        let state = self.draws.contexts.entry(a0).or_default();
        let mut result = 0;
        match nid {
            SCE_GXM_SET_VIEWPORT_ENABLE => state.viewport_mode = a1,
            SCE_GXM_SET_VIEWPORT => {
                // The floats travel in `s0..s5` (the console's ABI passes them in VFP registers).
                state.viewport = Some(fp.map(f32::from_bits));
            }
            SCE_GXM_SET_VERTEX_STREAM => state.streams[a1 as usize] = a2,
            SCE_GXM_SET_VERTEX_PROGRAM => state.vertex_program = a1,
            SCE_GXM_SET_FRAGMENT_PROGRAM => state.fragment_program = a1,
            SCE_GXM_SET_FRONT_STENCIL_REF => state.front_stencil.reference = a1,
            SCE_GXM_SET_FRONT_STENCIL_FUNC => {
                let s = &mut state.front_stencil;
                (s.func, s.stencil_fail, s.depth_fail, s.depth_pass) = (a1, a2, a3, extra[0]);
                (s.compare_mask, s.write_mask) = (extra[1] as u8, extra[2] as u8);
            }
            SCE_GXM_SET_FRONT_POLYGON_MODE => state.front_polygon_mode = a1,
            SCE_GXM_SET_BACK_POLYGON_MODE => state.back_polygon_mode = a1,
            SCE_GXM_SET_FRAGMENT_TEXTURE => state.fragment_textures[a1 as usize] = Some(texture),
            SCE_GXM_SET_CULL_MODE => state.cull_mode = a1,
            SCE_GXM_SET_FRONT_DEPTH_FUNC => state.front_depth_func = a1,
            SCE_GXM_SET_FRONT_DEPTH_WRITE_ENABLE => state.front_depth_write = a1,
            _ => result = ERR_INVALID_VALUE,
        }
        ret(result)
    }

    /// `int sceGxmReserve{Vertex,Fragment}DefaultUniformBuffer(context, void **uniformBuffer)`: a buffer of the
    /// context's own in a region mapped on first use; the same buffer every time, since a draw copies what it needs.
    fn reserve_uniform_buffer(
        &mut self,
        nid: u32,
        context: u32,
        out: u32,
        memory: &mut Memory,
    ) -> Result<Option<Res>, Error> {
        let fragment = nid == SCE_GXM_RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER;
        // A context keeps its slot until it is destroyed; a new one takes the lowest free slot.
        let slot = match self.draws.uniform_slots.get(&context) {
            Some(&slot) => slot,
            None => match (0..UNIFORM_SLOTS / 2)
                .find(|s| !self.draws.uniform_slots.values().any(|u| u == s))
            {
                Some(slot) => slot,
                // Every slot belongs to a live context: the game sees the error the library gives when a
                // reservation cannot be made.
                None => return Ok(Some(Res::Ret(ERR_RESERVE_FAILED))),
            },
        };
        let buffer = UNIFORM_REGION + (2 * slot + u32::from(fragment)) * UNIFORM_BUFFER_SIZE;
        let newly_mapped = !self.draws.uniform_mapped;
        if newly_mapped {
            memory
                .map(UNIFORM_REGION, UNIFORM_SLOTS * UNIFORM_BUFFER_SIZE)
                .map_err(Error::Memory)?;
        }
        if let Err(e) = memory.write_u32(out, buffer) {
            if newly_mapped {
                let _ = memory.unmap(UNIFORM_REGION);
            }
            return Err(Error::Memory(e));
        }
        self.draws.uniform_mapped = true;
        self.draws.uniform_slots.insert(context, slot);
        let state = self.draws.contexts.entry(context).or_default();
        // Reserving starts a fresh buffer: what was written before is no longer part of the next draw.
        if fragment {
            state.fragment_uniform_buffer = buffer;
            state.fragment_uniform_used = 0;
        } else {
            state.vertex_uniform_buffer = buffer;
            state.vertex_uniform_used = 0;
        }
        Ok(Some(Res::Ret(0)))
    }
}
