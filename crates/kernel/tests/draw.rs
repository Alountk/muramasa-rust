//! The drawing state of a context and the draw calls: what is recorded, what is refused, and what a draw keeps.
use cpu::Cpu;
use kernel::*;
use loader::Memory;

const STACK: u32 = 0x7000_0000;
const SP: u32 = STACK + 0x800;
const P: u32 = STACK + 0x100;
const OUT: u32 = STACK + 0x400;
const DATA: u32 = STACK + 0x1000;

struct Rig {
    kernel: Kernel,
    memory: Memory,
    context: u32,
}

impl Rig {
    /// GXM initialised, a context, and a scene open on it.
    fn new() -> Rig {
        let mut memory = Memory::new();
        memory.map(STACK, 0x2000).unwrap();
        let mut r = Rig {
            kernel: Kernel::new(),
            memory,
            context: 0,
        };
        for (i, w) in [0, 2, 0x8100_0001, 0x10, 0x4_0000].iter().enumerate() {
            r.memory.write_u32(P + 4 * i as u32, *w).unwrap();
        }
        assert_eq!(r.call(SCE_GXM_INITIALIZE, [P, 0, 0, 0], &[], &[]), 0);
        r.memory.write(P, &[0; 0x2c]).unwrap();
        assert_eq!(r.call(SCE_GXM_CREATE_CONTEXT, [P, OUT, 0, 0], &[], &[]), 0);
        r.context = r.memory.read_u32(OUT).unwrap();
        r.memory.write_u32(P, 0).unwrap();
        r.memory.write_u16(P + 4, 960).unwrap();
        r.memory.write_u16(P + 6, 544).unwrap();
        assert_eq!(
            r.call(SCE_GXM_CREATE_RENDER_TARGET, [P, OUT, 0, 0], &[], &[]),
            0
        );
        let target = r.memory.read_u32(OUT).unwrap();
        let context = r.context;
        assert_eq!(
            r.call(
                SCE_GXM_BEGIN_SCENE,
                [context, 0, target, 0],
                &[0, 0, STACK + 0x600, STACK + 0x700],
                &[]
            ),
            0
        );
        r
    }

    /// Calls with integer arguments in `regs` and on the stack, and floating-point ones in `s0..`.
    fn call(&mut self, nid: u32, regs: [u32; 4], stack: &[u32], floats: &[f32]) -> u32 {
        for (i, w) in stack.iter().enumerate() {
            self.memory.write_u32(SP + 4 * i as u32, *w).unwrap();
        }
        let mut cpu = Cpu::new(0);
        cpu.r[..4].copy_from_slice(&regs);
        cpu.r[13] = SP;
        cpu.r[14] = 0x8100_0101;
        for (i, f) in floats.iter().enumerate() {
            cpu.s[i] = f.to_bits();
        }
        self.kernel.call(nid, &mut cpu, &mut self.memory).unwrap();
        cpu.r[0]
    }

    fn state(&self) -> ContextState {
        self.kernel
            .draws()
            .context(self.context)
            .cloned()
            .unwrap_or_default()
    }

    fn draw(&mut self, count: u32) -> u32 {
        let c = self.context;
        self.call(SCE_GXM_DRAW, [c, 4, 0, 0x8200_0000], &[count], &[])
    }
}

#[test]
fn the_viewport_comes_from_the_float_registers() {
    let mut r = Rig::new();
    let c = r.context;
    // The game's own call: offset and scale of a 960 x 544 screen, with the z range unused.
    r.call(
        SCE_GXM_SET_VIEWPORT,
        [c, 0, 0, 0],
        &[],
        &[480.0, 480.0, 272.0, -272.0, 0.0, 1.0],
    );
    r.call(SCE_GXM_SET_VIEWPORT_ENABLE, [c, 0x10000, 0, 0], &[], &[]);
    let s = r.state();
    assert_eq!(s.viewport, Some([480.0, 480.0, 272.0, -272.0, 0.0, 1.0]));
    assert_eq!(s.viewport_mode, 0x10000);
}

#[test]
fn programs_streams_stencil_and_polygon_mode_are_kept_per_context() {
    let mut r = Rig::new();
    let c = r.context;
    r.call(SCE_GXM_SET_VERTEX_PROGRAM, [c, 0x6020_0040, 0, 0], &[], &[]);
    r.call(
        SCE_GXM_SET_FRAGMENT_PROGRAM,
        [c, 0x6020_0080, 0, 0],
        &[],
        &[],
    );
    assert_eq!(
        r.call(SCE_GXM_SET_VERTEX_STREAM, [c, 1, 0x8300_0000, 0], &[], &[]),
        0
    );
    r.call(SCE_GXM_SET_FRONT_STENCIL_REF, [c, 7, 0, 0], &[], &[]);
    r.call(
        SCE_GXM_SET_FRONT_STENCIL_FUNC,
        [c, 5, 1, 2],
        &[3, 0xf0, 0x0f],
        &[],
    );
    r.call(SCE_GXM_SET_FRONT_POLYGON_MODE, [c, 0x8000, 0, 0], &[], &[]);
    r.call(SCE_GXM_SET_BACK_POLYGON_MODE, [c, 0x28000, 0, 0], &[], &[]);
    r.call(SCE_GXM_SET_CULL_MODE, [c, 2, 0, 0], &[], &[]);
    r.call(SCE_GXM_SET_FRONT_DEPTH_FUNC, [c, 6, 0, 0], &[], &[]);
    r.call(SCE_GXM_SET_FRONT_DEPTH_WRITE_ENABLE, [c, 1, 0, 0], &[], &[]);
    let s = r.state();
    assert_eq!(
        (s.cull_mode, s.front_depth_func, s.front_depth_write),
        (2, 6, 1)
    );
    assert_eq!(
        (s.vertex_program, s.fragment_program),
        (0x6020_0040, 0x6020_0080)
    );
    assert_eq!(s.streams[1], 0x8300_0000);
    assert_eq!(
        s.front_stencil,
        Stencil {
            func: 5,
            stencil_fail: 1,
            depth_fail: 2,
            depth_pass: 3,
            compare_mask: 0xf0,
            write_mask: 0x0f,
            reference: 7
        }
    );
    assert_eq!(
        (s.front_polygon_mode, s.back_polygon_mode),
        (0x8000, 0x28000)
    );
    // A stream index past the eighth is refused and changes nothing.
    assert_eq!(
        r.call(SCE_GXM_SET_VERTEX_STREAM, [c, 8, 0x1, 0], &[], &[]),
        0x805b_0003
    );
    assert_eq!(r.state(), s);
}

#[test]
fn a_draw_keeps_the_state_it_ran_with_and_needs_both_programs_and_a_scene() {
    let mut r = Rig::new();
    let c = r.context;
    assert_eq!(r.draw(6), 0x805b_0003, "no programs yet");
    r.call(SCE_GXM_SET_VERTEX_PROGRAM, [c, 0x6020_0040, 0, 0], &[], &[]);
    r.call(
        SCE_GXM_SET_FRAGMENT_PROGRAM,
        [c, 0x6020_0080, 0, 0],
        &[],
        &[],
    );
    r.call(SCE_GXM_SET_VERTEX_STREAM, [c, 0, 0x8300_0000, 0], &[], &[]);
    assert_eq!(r.draw(6), 0);
    // Changing the state afterwards does not change the draw already made.
    r.call(
        SCE_GXM_SET_FRAGMENT_PROGRAM,
        [c, 0x6020_00c0, 0, 0],
        &[],
        &[],
    );
    assert_eq!(r.draw(3), 0);
    let draws = r.kernel.draws().current.clone();
    assert_eq!(draws.len(), 2);
    assert_eq!(
        (
            draws[0].index_count,
            draws[0].primitive,
            draws[0].index_data
        ),
        (6, 4, 0x8200_0000)
    );
    assert_eq!(draws[0].state.fragment_program, 0x6020_0080);
    assert_eq!(draws[1].state.fragment_program, 0x6020_00c0);
    assert_eq!(draws[0].state.streams[0], 0x8300_0000);
    // Ending the scene moves its draws to the last scene; outside a scene a draw is refused.
    assert_eq!(r.call(SCE_GXM_END_SCENE, [c, 0, 0, 0], &[], &[]), 0);
    assert_eq!(r.kernel.draws().last_scene.len(), 2);
    assert!(r.kernel.draws().current.is_empty());
    assert_eq!(r.draw(3), ERR_NOT_WITHIN_SCENE);
    assert_eq!(r.kernel.draws().total, 2);
}

#[test]
fn the_default_uniform_buffer_is_mapped_once_and_takes_float_data() {
    let mut r = Rig::new();
    let c = r.context;
    assert_eq!(
        r.call(
            SCE_GXM_RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER,
            [c, OUT, 0, 0],
            &[],
            &[]
        ),
        0
    );
    let buffer = r.memory.read_u32(OUT).unwrap();
    assert!(
        r.memory.write_u32(buffer, 1).is_ok(),
        "the buffer is real guest memory"
    );
    assert_eq!(r.state().fragment_uniform_buffer, buffer);
    // The vertex stage has a buffer of its own, in the same region.
    assert_eq!(
        r.call(
            SCE_GXM_RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER,
            [c, OUT + 8, 0, 0],
            &[],
            &[]
        ),
        0
    );
    let vertex = r.memory.read_u32(OUT + 8).unwrap();
    assert_ne!(vertex, buffer);
    assert!(r.memory.write_u32(vertex, 1).is_ok());
    assert_eq!(r.state().vertex_uniform_buffer, vertex);
    // The same buffer comes back, without mapping the region a second time.
    assert_eq!(
        r.call(
            SCE_GXM_RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER,
            [c, OUT + 4, 0, 0],
            &[],
            &[]
        ),
        0
    );
    assert_eq!(r.memory.read_u32(OUT + 4).unwrap(), buffer);
    // A parameter entry whose resource index (fourth word) is 2, written with an offset of 1: word 3.
    r.memory.write_u32(DATA + 12, 2).unwrap();
    let floats = [1.5f32, -2.0, 4.25];
    for (i, f) in floats.iter().enumerate() {
        r.memory
            .write_u32(DATA + 0x100 + 4 * i as u32, f.to_bits())
            .unwrap();
    }
    assert_eq!(
        r.call(
            SCE_GXM_SET_UNIFORM_DATA_F,
            [buffer, DATA, 1, 3],
            &[DATA + 0x100],
            &[]
        ),
        0
    );
    let got: Vec<u32> = (0..3)
        .map(|i| r.memory.read_u32(buffer + 12 + 4 * i).unwrap())
        .collect();
    assert_eq!(got, floats.map(f32::to_bits));
    // No floats, or too many, is refused and writes nothing.
    assert_eq!(
        r.call(
            SCE_GXM_SET_UNIFORM_DATA_F,
            [buffer, DATA, 0, 0],
            &[DATA + 0x100],
            &[]
        ),
        0x805b_0003
    );
}

#[test]
fn calls_on_an_unknown_context_are_refused_and_state_dies_with_the_context() {
    let mut r = Rig::new();
    let c = r.context;
    assert_eq!(
        r.call(SCE_GXM_SET_VERTEX_STREAM, [c ^ 0x40, 0, 1, 0], &[], &[]),
        0x805b_0003
    );
    assert_eq!(
        r.call(SCE_GXM_DRAW, [c ^ 0x40, 4, 0, 0], &[3], &[]),
        0x805b_0003
    );
    r.call(SCE_GXM_SET_VERTEX_PROGRAM, [c, 0x6020_0040, 0, 0], &[], &[]);
    assert_eq!(r.call(SCE_GXM_DESTROY_CONTEXT, [c, 0, 0, 0], &[], &[]), 0);
    assert!(r.kernel.draws().context(c).is_none());
}

#[test]
fn a_fragment_texture_is_copied_when_it_is_set() {
    let mut r = Rig::new();
    let c = r.context;
    for (i, w) in [1u32, 2, 3, 4].iter().enumerate() {
        r.memory.write_u32(DATA + 4 * i as u32, *w).unwrap();
    }
    assert_eq!(
        r.call(SCE_GXM_SET_FRAGMENT_TEXTURE, [c, 3, DATA, 0], &[], &[]),
        0
    );
    // Changing the descriptor afterwards does not change what the unit holds.
    r.memory.write_u32(DATA, 99).unwrap();
    let s = r.state();
    assert_eq!(s.fragment_textures[3], Some([1, 2, 3, 4]));
    assert_eq!(s.fragment_textures[2], None);
    // A unit past the sixteenth, or an unreadable descriptor, changes nothing.
    assert_eq!(
        r.call(SCE_GXM_SET_FRAGMENT_TEXTURE, [c, 16, DATA, 0], &[], &[]),
        0x805b_0003
    );
    assert_eq!(r.state(), s);
}

/// Reserves the fragment buffer of `context` and returns its address.
fn reserve(r: &mut Rig, context: u32) -> u32 {
    assert_eq!(
        r.call(
            SCE_GXM_RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER,
            [context, OUT, 0, 0],
            &[],
            &[]
        ),
        0
    );
    r.memory.read_u32(OUT).unwrap()
}

#[test]
fn a_draw_keeps_the_uniform_data_it_ran_with() {
    let mut r = Rig::new();
    let c = r.context;
    r.call(SCE_GXM_SET_VERTEX_PROGRAM, [c, 0x6020_0040, 0, 0], &[], &[]);
    r.call(
        SCE_GXM_SET_FRAGMENT_PROGRAM,
        [c, 0x6020_0080, 0, 0],
        &[],
        &[],
    );
    let buffer = reserve(&mut r, c);
    // A parameter at resource index 0, written with one float, then drawn; then the same buffer is reserved again
    // and written with another value.
    r.memory.write_u32(DATA + 12, 0).unwrap();
    for (value, count) in [(1.0f32, 1), (2.0, 1)] {
        r.memory.write_u32(DATA + 0x100, value.to_bits()).unwrap();
        assert_eq!(
            r.call(
                SCE_GXM_SET_UNIFORM_DATA_F,
                [buffer, DATA, 0, count],
                &[DATA + 0x100],
                &[]
            ),
            0
        );
        assert_eq!(r.draw(3), 0);
        assert_eq!(reserve(&mut r, c), buffer, "the same buffer comes back");
    }
    let draws = r.kernel.draws().current.clone();
    assert_eq!(draws[0].fragment_uniforms, 1.0f32.to_bits().to_le_bytes());
    assert_eq!(draws[1].fragment_uniforms, 2.0f32.to_bits().to_le_bytes());
    assert!(
        draws[0].vertex_uniforms.is_empty(),
        "nothing was written to the vertex buffer"
    );
}

#[test]
fn uniform_buffers_stay_with_their_context_when_others_come_and_go() {
    let mut r = Rig::new();
    let make = |r: &mut Rig| {
        r.memory.write(P, &[0; 0x2c]).unwrap();
        assert_eq!(
            r.call(SCE_GXM_CREATE_CONTEXT, [P, OUT + 0x40, 0, 0], &[], &[]),
            0
        );
        r.memory.read_u32(OUT + 0x40).unwrap()
    };
    let a = r.context;
    let b = make(&mut r);
    let buffer_a = reserve(&mut r, a);
    let buffer_b = reserve(&mut r, b);
    assert_ne!(buffer_a, buffer_b);
    // A goes away and C arrives: C must not get B's buffer.
    assert_eq!(r.call(SCE_GXM_DESTROY_CONTEXT, [a, 0, 0, 0], &[], &[]), 0);
    let c = make(&mut r);
    let buffer_c = reserve(&mut r, c);
    assert_ne!(buffer_c, buffer_b);
    assert_eq!(reserve(&mut r, b), buffer_b, "B keeps its own");
}

#[test]
fn a_ninth_context_cannot_reserve_a_uniform_buffer_and_is_told_so() {
    let mut r = Rig::new();
    let mut contexts = vec![r.context];
    while contexts.len() < 9 {
        r.memory.write(P, &[0; 0x2c]).unwrap();
        assert_eq!(
            r.call(SCE_GXM_CREATE_CONTEXT, [P, OUT + 0x40, 0, 0], &[], &[]),
            0
        );
        contexts.push(r.memory.read_u32(OUT + 0x40).unwrap());
    }
    for &c in &contexts[..8] {
        reserve(&mut r, c);
    }
    r.memory.write_u32(OUT, 0xdead).unwrap();
    assert_eq!(
        r.call(
            SCE_GXM_RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER,
            [contexts[8], OUT, 0, 0],
            &[],
            &[]
        ),
        ERR_RESERVE_FAILED
    );
    assert_eq!(
        r.memory.read_u32(OUT).unwrap(),
        0xdead,
        "nothing is written"
    );
    // Destroying one frees its slot.
    assert_eq!(
        r.call(SCE_GXM_DESTROY_CONTEXT, [contexts[0], 0, 0, 0], &[], &[]),
        0
    );
    reserve(&mut r, contexts[8]);
}

#[test]
fn a_draw_keeps_the_program_headers_even_after_the_programs_are_released() {
    let mut r = Rig::new();
    let c = r.context;
    // A patcher, one registered program (a GXP header in memory) and a vertex and a fragment program built from it.
    const PROGRAM: u32 = DATA + 0x200;
    r.memory.write(PROGRAM, b"GXP\0").unwrap();
    r.memory.write_u32(PROGRAM + 4, 0x0200_0501).unwrap();
    r.memory.write_u32(PROGRAM + 8, 0x100).unwrap();
    r.memory.write(P, &[0; 0x44]).unwrap();
    assert_eq!(
        r.call(SCE_GXM_SHADER_PATCHER_CREATE, [P, OUT, 0, 0], &[], &[]),
        0
    );
    let patcher = r.memory.read_u32(OUT).unwrap();
    assert_eq!(
        r.call(
            SCE_GXM_SHADER_PATCHER_REGISTER_PROGRAM,
            [patcher, PROGRAM, OUT, 0],
            &[],
            &[]
        ),
        0
    );
    let id = r.memory.read_u32(OUT).unwrap();
    let attrs = DATA + 0x400;
    assert_eq!(
        r.call(
            SCE_GXM_SHADER_PATCHER_CREATE_VERTEX_PROGRAM,
            [patcher, id, attrs, 1],
            &[attrs, 1, OUT],
            &[]
        ),
        0
    );
    let vertex = r.memory.read_u32(OUT).unwrap();
    assert_eq!(
        r.call(
            SCE_GXM_SHADER_PATCHER_CREATE_FRAGMENT_PROGRAM,
            [patcher, id, 0, 0],
            &[0, 0, OUT],
            &[]
        ),
        0
    );
    let fragment = r.memory.read_u32(OUT).unwrap();
    r.call(SCE_GXM_SET_VERTEX_PROGRAM, [c, vertex, 0, 0], &[], &[]);
    r.call(SCE_GXM_SET_FRAGMENT_PROGRAM, [c, fragment, 0, 0], &[], &[]);
    assert_eq!(r.draw(3), 0);
    // Both programs are released afterwards; the recorded draw still names the program it ran.
    r.call(
        SCE_GXM_SHADER_PATCHER_RELEASE_VERTEX_PROGRAM,
        [patcher, vertex, 0, 0],
        &[],
        &[],
    );
    r.call(
        SCE_GXM_SHADER_PATCHER_RELEASE_FRAGMENT_PROGRAM,
        [patcher, fragment, 0, 0],
        &[],
        &[],
    );
    let draw = &r.kernel.draws().current[0];
    assert_eq!(
        (draw.vertex_program_header, draw.fragment_program_header),
        (PROGRAM, PROGRAM)
    );
}

#[test]
fn a_draw_keeps_the_vertex_layout_the_indices_and_the_stream_bytes_it_ran_with() {
    let mut r = Rig::new();
    let c = r.context;
    const PROGRAM: u32 = DATA + 0x200;
    r.memory.write(PROGRAM, b"GXP\0").unwrap();
    r.memory.write_u32(PROGRAM + 4, 0x0200_0501).unwrap();
    r.memory.write_u32(PROGRAM + 8, 0x100).unwrap();
    r.memory.write(P, &[0; 0x44]).unwrap();
    assert_eq!(
        r.call(SCE_GXM_SHADER_PATCHER_CREATE, [P, OUT, 0, 0], &[], &[]),
        0
    );
    let patcher = r.memory.read_u32(OUT).unwrap();
    assert_eq!(
        r.call(
            SCE_GXM_SHADER_PATCHER_REGISTER_PROGRAM,
            [patcher, PROGRAM, OUT, 0],
            &[],
            &[]
        ),
        0
    );
    let id = r.memory.read_u32(OUT).unwrap();
    // Two attributes (position: stream 0, offset 0, float x2, register 0; colour: offset 8, u8 x4, register 1)
    // and one stream of stride 12.
    let attrs = DATA + 0x400;
    let streams = DATA + 0x440;
    let mut desc = Vec::new();
    for (offset, format, count, reg) in [(0u16, 0x0au8, 2u8, 0u16), (8, 0x01, 4, 1)] {
        desc.extend(0u16.to_le_bytes());
        desc.extend(offset.to_le_bytes());
        desc.extend([format, count]);
        desc.extend(reg.to_le_bytes());
    }
    r.memory.write(attrs, &desc).unwrap();
    r.memory.write(streams, &[12, 0, 0, 0]).unwrap();
    assert_eq!(
        r.call(
            SCE_GXM_SHADER_PATCHER_CREATE_VERTEX_PROGRAM,
            [patcher, id, attrs, 2],
            &[streams, 1, OUT],
            &[]
        ),
        0
    );
    let vertex = r.memory.read_u32(OUT).unwrap();
    assert_eq!(
        r.call(
            SCE_GXM_SHADER_PATCHER_CREATE_FRAGMENT_PROGRAM,
            [patcher, id, 0, 0],
            &[0, 0, OUT],
            &[]
        ),
        0
    );
    let fragment = r.memory.read_u32(OUT).unwrap();
    r.call(SCE_GXM_SET_VERTEX_PROGRAM, [c, vertex, 0, 0], &[], &[]);
    r.call(SCE_GXM_SET_FRAGMENT_PROGRAM, [c, fragment, 0, 0], &[], &[]);
    // Three vertices of 12 bytes and the indices 2, 0, 1 (U16).
    let (buffer, indices) = (DATA + 0x600, DATA + 0x700);
    let bytes: Vec<u8> = (0..36).collect();
    r.memory.write(buffer, &bytes).unwrap();
    for (i, v) in [2u16, 0, 1].iter().enumerate() {
        r.memory
            .write(indices + 2 * i as u32, &v.to_le_bytes())
            .unwrap();
    }
    r.call(SCE_GXM_SET_VERTEX_STREAM, [c, 0, buffer, 0], &[], &[]);
    assert_eq!(r.call(SCE_GXM_DRAW, [c, 4, 0, indices], &[3], &[]), 0);
    // The game reuses both buffers afterwards.
    r.memory.write(buffer, &[0xff; 36]).unwrap();
    r.memory.write(indices, &[9, 0]).unwrap();
    let d = &r.kernel.draws().current[0];
    assert_eq!(d.indices, [2, 0, 1]);
    assert_eq!(d.vertex_layout.attributes.len(), 2);
    assert_eq!(
        (
            d.vertex_layout.attributes[1].offset,
            d.vertex_layout.attributes[1].format,
            d.vertex_layout.attributes[1].component_count,
            d.vertex_layout.attributes[1].reg_index
        ),
        (8, 1, 4, 1)
    );
    assert_eq!(d.vertex_layout.streams[0].stride, 12);
    assert_eq!(d.stream_data, [bytes]);
}

#[test]
fn a_draw_without_readable_indices_records_none_and_still_succeeds() {
    let mut r = Rig::new();
    let c = r.context;
    r.call(SCE_GXM_SET_VERTEX_PROGRAM, [c, 0x6020_0040, 0, 0], &[], &[]);
    r.call(
        SCE_GXM_SET_FRAGMENT_PROGRAM,
        [c, 0x6020_0080, 0, 0],
        &[],
        &[],
    );
    // The rig's own draw points at memory that is not mapped, and the program handles are not built programs.
    assert_eq!(r.draw(3), 0);
    let d = &r.kernel.draws().current[0];
    assert!(d.indices.is_empty());
    assert!(d.stream_data.is_empty() || d.stream_data.iter().all(Vec::is_empty));
}

#[test]
fn a_scene_keeps_a_bounded_amount_of_stream_data_and_the_next_scene_starts_again() {
    let mut r = Rig::new();
    let c = r.context;
    const PROGRAM: u32 = DATA + 0x200;
    r.memory.write(PROGRAM, b"GXP\0").unwrap();
    r.memory.write_u32(PROGRAM + 4, 0x0200_0501).unwrap();
    r.memory.write_u32(PROGRAM + 8, 0x100).unwrap();
    r.memory.write(P, &[0; 0x44]).unwrap();
    assert_eq!(
        r.call(SCE_GXM_SHADER_PATCHER_CREATE, [P, OUT, 0, 0], &[], &[]),
        0
    );
    let patcher = r.memory.read_u32(OUT).unwrap();
    assert_eq!(
        r.call(
            SCE_GXM_SHADER_PATCHER_REGISTER_PROGRAM,
            [patcher, PROGRAM, OUT, 0],
            &[],
            &[]
        ),
        0
    );
    let id = r.memory.read_u32(OUT).unwrap();
    let (attrs, streams) = (DATA + 0x400, DATA + 0x440);
    // One attribute and one stream of stride 32; the indices 0 and 32767 make every draw read 1 MiB.
    r.memory.write(attrs, &[0, 0, 0, 0, 9, 2, 0, 0]).unwrap();
    r.memory.write(streams, &[32, 0, 0, 0]).unwrap();
    assert_eq!(
        r.call(
            SCE_GXM_SHADER_PATCHER_CREATE_VERTEX_PROGRAM,
            [patcher, id, attrs, 1],
            &[streams, 1, OUT],
            &[]
        ),
        0
    );
    let vertex = r.memory.read_u32(OUT).unwrap();
    assert_eq!(
        r.call(
            SCE_GXM_SHADER_PATCHER_CREATE_FRAGMENT_PROGRAM,
            [patcher, id, 0, 0],
            &[0, 0, OUT],
            &[]
        ),
        0
    );
    let fragment = r.memory.read_u32(OUT).unwrap();
    r.call(SCE_GXM_SET_VERTEX_PROGRAM, [c, vertex, 0, 0], &[], &[]);
    r.call(SCE_GXM_SET_FRAGMENT_PROGRAM, [c, fragment, 0, 0], &[], &[]);
    const BUFFER: u32 = 0x7100_0000;
    r.memory.map(BUFFER, 1 << 20).unwrap();
    r.call(SCE_GXM_SET_VERTEX_STREAM, [c, 0, BUFFER, 0], &[], &[]);
    let indices = DATA + 0x700;
    r.memory.write(indices, &[0, 0, 0xff, 0x7f]).unwrap();
    let kept = |r: &Rig| {
        r.kernel
            .draws()
            .current
            .iter()
            .filter(|d| d.stream_data.iter().any(|s| !s.is_empty()))
            .count()
    };
    for _ in 0..40 {
        assert_eq!(r.call(SCE_GXM_DRAW, [c, 4, 0, indices], &[2], &[]), 0);
    }
    assert_eq!(
        r.kernel.draws().current.len(),
        40,
        "every draw is still recorded"
    );
    assert_eq!(
        kept(&r),
        32,
        "32 MiB of stream data, then layouts and indices only"
    );
    assert_eq!(r.kernel.draws().current[39].indices, [0, 32767]);
}
