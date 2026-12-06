//! `sceGxmShaderPatcher`: registered programs and the vertex and fragment programs built from them.
//!
//! This is the object model only: a patcher holds registered GXP programs (checked against the `gxp` header
//! reader), and vertex and fragment programs are reference-counted handles that remember which program they were
//! made from. Nothing is compiled or patched yet; that comes with the renderer. Handles are addresses in a small
//! zeroed guest region (so a stray read finds zeros) and are only taken once the guest write that publishes them
//! has succeeded.
use crate::{Error, Kernel, Res, ERR_INVALID_VALUE, ERR_UNINITIALIZED};
use loader::Memory;
use std::collections::HashMap;

pub const SCE_GXM_SHADER_PATCHER_CREATE: u32 = 0x0503_2658;
pub const SCE_GXM_SHADER_PATCHER_DESTROY: u32 = 0xeaa5_b100;
pub const SCE_GXM_SHADER_PATCHER_REGISTER_PROGRAM: u32 = 0x2b52_8462;
pub const SCE_GXM_SHADER_PATCHER_UNREGISTER_PROGRAM: u32 = 0xf103_af8a;
pub const SCE_GXM_SHADER_PATCHER_FORCE_UNREGISTER_PROGRAM: u32 = 0x630d_4b2e;
pub const SCE_GXM_SHADER_PATCHER_GET_PROGRAM_FROM_ID: u32 = 0xa949_a803;
pub const SCE_GXM_SHADER_PATCHER_CREATE_VERTEX_PROGRAM: u32 = 0xb7bb_a6d5;
pub const SCE_GXM_SHADER_PATCHER_CREATE_FRAGMENT_PROGRAM: u32 = 0x4ed2_e49d;
pub const SCE_GXM_SHADER_PATCHER_RELEASE_VERTEX_PROGRAM: u32 = 0xac1f_f2da;
pub const SCE_GXM_SHADER_PATCHER_RELEASE_FRAGMENT_PROGRAM: u32 = 0xbe27_43d1;

const REGION: u32 = 0x6020_0000;
const STRIDE: u32 = 0x40;
const SLOTS: u32 = 0x400;
const REGION_SIZE: u32 = SLOTS * STRIDE;
/// `SceGxmShaderPatcherParams` is 0x44 bytes.
const PARAMS_SIZE: u32 = 0x44;
/// A `SceGxmVertexAttribute` is 8 bytes and a `SceGxmVertexStream` 4.
const ATTRIBUTE_SIZE: u32 = 8;
const STREAM_SIZE: u32 = 4;
/// A `SceGxmBlendInfo` is 4 bytes.
const BLEND_INFO_SIZE: u32 = 4;
const MAX_ATTRIBUTES: u32 = 16;
const MAX_STREAMS: u32 = 4;
/// Bytes of a program header the `gxp` reader needs.
const GXP_HEADER_BYTES: usize = gxp::HEADER_WORDS * 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Vertex,
    Fragment,
}

/// One `SceGxmVertexAttribute` of a vertex program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexAttribute {
    pub stream_index: u16,
    pub offset: u16,
    pub format: u8,
    pub component_count: u8,
    pub reg_index: u16,
}

/// One `SceGxmVertexStream` of a vertex program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexStream {
    pub stride: u16,
    pub index_source: u16,
}

/// How a vertex program reads its vertex streams.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VertexLayout {
    pub attributes: Vec<VertexAttribute>,
    pub streams: Vec<VertexStream>,
}

#[derive(Debug)]
struct Built {
    patcher: u32,
    id: u32,
    kind: Kind,
    refs: u32,
    layout: VertexLayout,
}

#[derive(Debug, Default)]
pub struct Patchers {
    mapped: bool,
    slots_used: u32,
    free_slots: Vec<u32>,
    patchers: Vec<u32>,
    /// Registered program id -> (patcher, header address).
    registered: HashMap<u32, (u32, u32)>,
    built: HashMap<u32, Built>,
}

impl Patchers {
    /// The guest address of the program header behind a built vertex or fragment program handle, with its kind.
    pub fn program_of(&self, built: u32) -> Option<(u32, bool)> {
        let b = self.built.get(&built)?;
        let (_, header) = self.registered.get(&b.id)?;
        Some((*header, b.kind == Kind::Vertex))
    }

    /// The vertex layout a built vertex program was created with.
    pub fn vertex_layout(&self, built: u32) -> Option<&VertexLayout> {
        let b = self.built.get(&built)?;
        (b.kind == Kind::Vertex).then_some(&b.layout)
    }

    /// Patchers, registered programs and built programs alive.
    pub fn live_objects(&self) -> usize {
        self.patchers.len() + self.registered.len() + self.built.len()
    }
}

impl Kernel {
    fn patcher_next_handle(&mut self) -> Option<u32> {
        let slot = match self.patchers.free_slots.last() {
            Some(&slot) => slot,
            None if self.patchers.slots_used < SLOTS => self.patchers.slots_used,
            None => return None,
        };
        Some(REGION + slot * STRIDE)
    }

    /// Publishes the handle `patcher_next_handle` offered at the guest address `out` and takes it. The handle
    /// region is mapped first (an unmappable region fails before anything is written), and a mapping made by
    /// this call is undone if the write fails, so an error leaves nothing behind.
    fn patcher_publish(&mut self, memory: &mut Memory, handle: u32, out: u32) -> Result<(), Error> {
        let newly_mapped = !self.patchers.mapped;
        if newly_mapped {
            memory.map(REGION, REGION_SIZE).map_err(Error::Memory)?;
        }
        if let Err(e) = memory.write_u32(out, handle) {
            if newly_mapped {
                memory.unmap(REGION);
            }
            return Err(Error::Memory(e));
        }
        self.patchers.mapped = true;
        if self.patchers.free_slots.pop().is_none() {
            self.patchers.slots_used += 1;
        }
        Ok(())
    }

    fn patcher_free_handle(&mut self, handle: u32) {
        self.patchers.free_slots.push((handle - REGION) / STRIDE);
    }

    /// A registered program's id must belong to `patcher`.
    fn patcher_owns(&self, patcher: u32, id: u32) -> bool {
        self.patchers
            .registered
            .get(&id)
            .is_some_and(|r| r.0 == patcher)
    }

    /// Frees one registered program's id handle and every program built from it.
    fn patcher_drop_program(&mut self, id: u32) {
        self.patchers.registered.remove(&id);
        let built: Vec<u32> = self
            .patchers
            .built
            .iter()
            .filter(|(_, b)| b.id == id)
            .map(|(&h, _)| h)
            .collect();
        for handle in built {
            self.patchers.built.remove(&handle);
            self.patcher_free_handle(handle);
        }
        self.patcher_free_handle(id);
    }

    /// The `sceGxmShaderPatcher` calls; `None` when `nid` is not one of them.
    pub(crate) fn patcher_call(
        &mut self,
        nid: u32,
        [a0, a1, a2, a3]: [u32; 4],
        stack: u32,
        memory: &mut Memory,
    ) -> Result<Option<Res>, Error> {
        let ret = |v: u32| Ok(Some(Res::Ret(v)));
        let arg = |memory: &Memory, n: u32| -> Result<u32, Error> {
            let at = stack.checked_add(4 * n).ok_or(Error::BadArgument { nid })?;
            memory.read_u32(at).map_err(Error::Memory)
        };
        match nid {
            SCE_GXM_SHADER_PATCHER_CREATE
            | SCE_GXM_SHADER_PATCHER_DESTROY
            | SCE_GXM_SHADER_PATCHER_REGISTER_PROGRAM
            | SCE_GXM_SHADER_PATCHER_UNREGISTER_PROGRAM
            | SCE_GXM_SHADER_PATCHER_FORCE_UNREGISTER_PROGRAM
            | SCE_GXM_SHADER_PATCHER_GET_PROGRAM_FROM_ID
            | SCE_GXM_SHADER_PATCHER_CREATE_VERTEX_PROGRAM
            | SCE_GXM_SHADER_PATCHER_CREATE_FRAGMENT_PROGRAM
            | SCE_GXM_SHADER_PATCHER_RELEASE_VERTEX_PROGRAM
            | SCE_GXM_SHADER_PATCHER_RELEASE_FRAGMENT_PROGRAM => {}
            _ => return Ok(None),
        }
        if !self.gxm.is_initialized() {
            return ret(ERR_UNINITIALIZED);
        }
        match nid {
            // `sceGxmShaderPatcherCreate(const SceGxmShaderPatcherParams *params, SceGxmShaderPatcher **out)`.
            SCE_GXM_SHADER_PATCHER_CREATE => {
                // The whole parameter block must be readable.
                memory
                    .read(a0, PARAMS_SIZE as usize)
                    .map_err(Error::Memory)?;
                let Some(handle) = self.patcher_next_handle() else {
                    return ret(ERR_INVALID_VALUE);
                };
                self.patcher_publish(memory, handle, a1)?;
                self.patchers.patchers.push(handle);
                ret(0)
            }
            // Destroying a patcher takes everything registered with it along.
            SCE_GXM_SHADER_PATCHER_DESTROY => {
                let Some(i) = self.patchers.patchers.iter().position(|&p| p == a0) else {
                    return ret(ERR_INVALID_VALUE);
                };
                self.patchers.patchers.remove(i);
                let ids: Vec<u32> = self
                    .patchers
                    .registered
                    .iter()
                    .filter(|(_, r)| r.0 == a0)
                    .map(|(&id, _)| id)
                    .collect();
                for id in ids {
                    self.patcher_drop_program(id);
                }
                self.patcher_free_handle(a0);
                ret(0)
            }
            // `sceGxmShaderPatcherRegisterProgram(patcher, const SceGxmProgram *header, SceGxmShaderPatcherId *id)`.
            SCE_GXM_SHADER_PATCHER_REGISTER_PROGRAM => {
                if !self.patchers.patchers.contains(&a0) {
                    return ret(ERR_INVALID_VALUE);
                }
                let bytes = memory.read(a1, GXP_HEADER_BYTES).map_err(Error::Memory)?;
                match gxp::Header::parse(bytes) {
                    Ok(h) if h.size as usize >= GXP_HEADER_BYTES => {}
                    _ => return ret(ERR_INVALID_VALUE),
                }
                let Some(handle) = self.patcher_next_handle() else {
                    return ret(ERR_INVALID_VALUE);
                };
                self.patcher_publish(memory, handle, a2)?;
                self.patchers.registered.insert(handle, (a0, a1));
                ret(0)
            }
            // Unregistering is refused while programs built from the id are alive; forcing it ends them.
            SCE_GXM_SHADER_PATCHER_UNREGISTER_PROGRAM
            | SCE_GXM_SHADER_PATCHER_FORCE_UNREGISTER_PROGRAM => {
                if !self.patcher_owns(a0, a1) {
                    return ret(ERR_INVALID_VALUE);
                }
                let in_use = self.patchers.built.values().any(|b| b.id == a1);
                if in_use && nid == SCE_GXM_SHADER_PATCHER_UNREGISTER_PROGRAM {
                    return ret(ERR_INVALID_VALUE);
                }
                self.patcher_drop_program(a1);
                ret(0)
            }
            // `const SceGxmProgram *sceGxmShaderPatcherGetProgramFromId(id)`: null for an unknown id.
            SCE_GXM_SHADER_PATCHER_GET_PROGRAM_FROM_ID => {
                ret(self.patchers.registered.get(&a0).map_or(0, |r| r.1))
            }
            // `sceGxmShaderPatcherCreateVertexProgram(patcher, id, attributes, attributeCount, streams,
            // streamCount, SceGxmVertexProgram **out)`.
            SCE_GXM_SHADER_PATCHER_CREATE_VERTEX_PROGRAM => {
                let streams = arg(memory, 0)?;
                let stream_count = arg(memory, 1)?;
                let out = arg(memory, 2)?;
                if !self.patcher_owns(a0, a1) || a3 > MAX_ATTRIBUTES || stream_count > MAX_STREAMS {
                    return ret(ERR_INVALID_VALUE);
                }
                // The description the program is built from must be readable.
                // An empty array may come with a null pointer (a clear program has no attributes).
                let mut layout = VertexLayout::default();
                for i in 0..a3 {
                    let at = a2
                        .checked_add(i * ATTRIBUTE_SIZE)
                        .ok_or(Error::BadArgument { nid })?;
                    let b = memory
                        .read(at, ATTRIBUTE_SIZE as usize)
                        .map_err(Error::Memory)?;
                    layout.attributes.push(VertexAttribute {
                        stream_index: u16::from_le_bytes([b[0], b[1]]),
                        offset: u16::from_le_bytes([b[2], b[3]]),
                        format: b[4],
                        component_count: b[5],
                        reg_index: u16::from_le_bytes([b[6], b[7]]),
                    });
                }
                for i in 0..stream_count {
                    let at = streams
                        .checked_add(i * STREAM_SIZE)
                        .ok_or(Error::BadArgument { nid })?;
                    let b = memory
                        .read(at, STREAM_SIZE as usize)
                        .map_err(Error::Memory)?;
                    layout.streams.push(VertexStream {
                        stride: u16::from_le_bytes([b[0], b[1]]),
                        index_source: u16::from_le_bytes([b[2], b[3]]),
                    });
                }
                self.patcher_build(memory, a0, a1, Kind::Vertex, layout, out)
            }
            // `sceGxmShaderPatcherCreateFragmentProgram(patcher, id, outputFormat, multisampleMode, blendInfo,
            // vertexProgram, SceGxmFragmentProgram **out)`.
            SCE_GXM_SHADER_PATCHER_CREATE_FRAGMENT_PROGRAM => {
                let blend = arg(memory, 0)?;
                let out = arg(memory, 2)?;
                if !self.patcher_owns(a0, a1) {
                    return ret(ERR_INVALID_VALUE);
                }
                // A null blend description means no blending.
                if blend != 0 {
                    memory
                        .read(blend, BLEND_INFO_SIZE as usize)
                        .map_err(Error::Memory)?;
                }
                self.patcher_build(memory, a0, a1, Kind::Fragment, VertexLayout::default(), out)
            }
            SCE_GXM_SHADER_PATCHER_RELEASE_VERTEX_PROGRAM
            | SCE_GXM_SHADER_PATCHER_RELEASE_FRAGMENT_PROGRAM => {
                let kind = if nid == SCE_GXM_SHADER_PATCHER_RELEASE_VERTEX_PROGRAM {
                    Kind::Vertex
                } else {
                    Kind::Fragment
                };
                let Some(b) = self.patchers.built.get_mut(&a1) else {
                    return ret(ERR_INVALID_VALUE);
                };
                if b.patcher != a0 || b.kind != kind {
                    return ret(ERR_INVALID_VALUE);
                }
                b.refs -= 1;
                if b.refs == 0 {
                    self.patchers.built.remove(&a1);
                    self.patcher_free_handle(a1);
                }
                ret(0)
            }
            _ => Ok(None),
        }
    }

    fn patcher_build(
        &mut self,
        memory: &mut Memory,
        patcher: u32,
        id: u32,
        kind: Kind,
        layout: VertexLayout,
        out: u32,
    ) -> Result<Option<Res>, Error> {
        let Some(handle) = self.patcher_next_handle() else {
            return Ok(Some(Res::Ret(ERR_INVALID_VALUE)));
        };
        self.patcher_publish(memory, handle, out)?;
        self.patchers.built.insert(
            handle,
            Built {
                patcher,
                id,
                kind,
                refs: 1,
                layout,
            },
        );
        Ok(Some(Res::Ret(0)))
    }

    /// `sceGxmTerminate` ends every patcher with the library; the handle region stays mapped.
    pub(crate) fn patchers_reset(&mut self) {
        self.patchers = Patchers {
            mapped: self.patchers.mapped,
            ..Patchers::default()
        };
    }

    /// The shader patchers' state, for tests and diagnostics.
    pub fn patchers(&self) -> &Patchers {
        &self.patchers
    }
}
