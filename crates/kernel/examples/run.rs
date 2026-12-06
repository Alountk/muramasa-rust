//! Runs the user's own game from the modules' start routines to the executable's, stopping at the first thing we
//! do not implement yet: an instruction the interpreter does not model, or an import the kernel lacks. Imports
//! are logged. Usage:
//! `cargo run --release -p kernel --example run -- game/eboot.bin.elf [modules-dir] [max-steps] [max-import-calls]`
use cpu::Cpu;
use kernel::{Event, System, SystemError};
use sce::Module;
use std::collections::HashMap;
use std::path::PathBuf;

/// The modules the executable's own loader brings in, in the order we start them.
const MODULES: [&str; 5] = ["libc", "libfios2", "libult", "libface", "libsmart"];

fn main() {
    let mut args = std::env::args().skip(1);
    let eboot = PathBuf::from(
        args.next()
            .expect("usage: run <eboot.bin.elf> [modules-dir] [max-steps] [max-calls]"),
    );
    let modules_dir = args
        .next()
        .map_or_else(|| eboot.with_file_name("modules"), PathBuf::from);
    let max_steps: u64 = args
        .next()
        .map_or(50_000_000, |s| s.parse().expect("steps"));
    let max_calls: u32 = args.next().map_or(100, |s| s.parse().expect("calls"));
    let names = import_names();

    let mut system = System::new();
    system.lenient = std::env::var_os("MURAMASA_LENIENT").is_some();
    // MURAMASA_TRACE_IO=1 prints every sceIoOpen and sceIoGetstat (path and result) to stderr.
    system.kernel.trace_io = std::env::var_os("MURAMASA_TRACE_IO").is_some();
    // MURAMASA_TRACE_LIBC=1 prints memcpy, strlen and strcasecmp calls with the start of their pointer arguments.
    system.kernel.trace_libc = std::env::var_os("MURAMASA_TRACE_LIBC").is_some();
    // `app0:` is the game's own content: MURAMASA_APP0 lists host directories, a patch before its base.
    if let Some(dirs) = std::env::var_os("MURAMASA_APP0") {
        system
            .kernel
            .mount("app0", std::env::split_paths(&dirs).collect());
    }
    let mut cpu = Cpu::new(0);
    let (stack_base, stack_size) = (0x7000_0000u32, 0x10_0000u32);
    system.memory.map(stack_base, stack_size).expect("stack");
    cpu.r[13] = stack_base + stack_size;

    let mut starts = Vec::new();
    for name in MODULES {
        let path = modules_dir.join(format!("{name}.suprx.elf"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let module = Module::parse(&bytes).expect("parse module");
        let loaded = system.load(&module, true).expect("load module");
        starts.push((name.to_string(), loaded.start | 1));
    }
    let bytes = std::fs::read(&eboot).expect("read eboot");
    let module = Module::parse(&bytes).expect("parse eboot");
    let loaded = system.load(&module, false).expect("load eboot");
    // MURAMASA_WATCH=0xaddr prints every instruction that changes the 8 bytes at that guest address.
    system.set_watch(
        std::env::var("MURAMASA_WATCH")
            .ok()
            .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok()),
    );

    starts.push(("eboot".to_string(), loaded.start | 1));

    let mut total = 0u64;
    let mut tail: std::collections::VecDeque<String> = Default::default();
    let mut calls = 0u32;
    for (name, start) in starts {
        println!("-- {name}: start at {start:#x}");
        let mut stop = None;
        let result = system.run_thread(&mut cpu, start, &[0, 0], max_steps, |cpu, event| {
            total += 1;
            tail.push_back(format!("pc {:#010x} {event:?}", cpu.r[15]));
            if tail.len() > 12 {
                tail.pop_front();
            }
            if let Event::Called { library, nid, args } | Event::Unhandled { library, nid, args } =
                event
            {
                let marker = if matches!(event, Event::Unhandled { .. }) {
                    "UNHANDLED "
                } else {
                    ""
                };
                let label = names.get(nid).map_or("?", String::as_str);
                println!(
                    "{total:>9}: {marker}{library}::{label} ({nid:#x}) r0={:#x} r1={:#x} r2={:#x}",
                    args[0], args[1], args[2]
                );
                calls += 1;
                if calls >= max_calls && stop.is_none() {
                    stop = Some(());
                }
            }
        });
        match result {
            Ok(status) => {
                println!("-- {name}: start ended with status {status:#x}");
                gxm_report(&system);
            }
            Err(e) => {
                report(&e, &cpu, &system);
                println!("last events:");
                for line in &tail {
                    println!("  {line}");
                }
                return;
            }
        }
        if stop.is_some() {
            println!("import call limit");
            gxm_report(&system);
            return;
        }
    }
}

fn gxm_report(system: &System) {
    {
        let gxm = system.kernel.gxm();
        println!(
            "gxm: {} scenes, {} presented, {} draws ({} in the last scene)",
            gxm.finished_scenes.len(),
            gxm.presented,
            system.kernel.draws().total,
            system.kernel.draws().last_scene.len()
        );
    }
    // MURAMASA_DRAWS=1 lists the draws of the last scene that ended.
    if std::env::var_os("MURAMASA_DRAWS").is_some() {
        for (i, d) in system.kernel.draws().last_scene.iter().enumerate() {
            let st = &d.state;
            println!(
                "draw {i}: prim {:#x} idx {} x{} vp {:?} vprog {:#x} fprog {:#x} stream0 {:#x} tex0 {:x?}",
                d.primitive,
                d.index_format,
                d.index_count,
                st.viewport,
                d.vertex_program_header,
                d.fragment_program_header,
                st.streams[0],
                st.fragment_textures[0]
            );
            println!(
                "  layout {:?} indices {:?} stream bytes {:?}",
                d.vertex_layout,
                &d.indices[..d.indices.len().min(8)],
                d.stream_data.iter().map(Vec::len).collect::<Vec<_>>()
            );
            let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
            println!(
                "  vertex uniforms ({}): {}\n  fragment uniforms ({}): {}",
                d.vertex_uniforms.len(),
                hex(&d.vertex_uniforms),
                d.fragment_uniforms.len(),
                hex(&d.fragment_uniforms)
            );
        }
    }
}

fn names_for(_nid: u32) -> &'static str {
    ""
}

fn report(e: &SystemError, cpu: &Cpu, system: &System) {
    let detail = match e {
        SystemError::Cpu(cpu::Error::Unimplemented { opcode, .. }) => {
            let second = system.memory.read_u16(cpu.r[15] + 2).unwrap_or(0);
            format!("not implemented: {opcode:#06x} {second:#06x}")
        }
        other => format!("{other:?}"),
    };
    println!("stopped at pc {:#010x}: {detail}", cpu.r[15]);
    if let Some(i) = system.import_at(cpu.r[15]) {
        let label = names_for(i.nid);
        println!(
            "  (the pc is the stub of {}::{label} {:#x})",
            i.library, i.nid
        );
    }
    for (i, r) in cpu.r.iter().enumerate() {
        print!("r{i}={r:#010x}{}", if i % 4 == 3 { "\n" } else { " " });
    }
    // MURAMASA_DUMP="0xaddr:len,sp:len,r6:len" hexdumps guest memory (a register name stands for its value).
    if let Some(spec) = std::env::var_os("MURAMASA_DUMP") {
        for item in spec.to_string_lossy().split(',') {
            let Some((at, len)) = item.split_once(':') else {
                continue;
            };
            let address = match at.strip_prefix('r').and_then(|n| n.parse::<usize>().ok()) {
                Some(i) if i < 16 => cpu.r[i],
                _ if at == "sp" => cpu.r[13],
                _ => u32::from_str_radix(at.trim_start_matches("0x"), 16).unwrap_or(0),
            };
            let len: usize = len.parse().unwrap_or(0);
            match system.memory.read(address, len) {
                Ok(bytes) => {
                    for (i, chunk) in bytes.chunks(16).enumerate() {
                        let text: String = chunk
                            .iter()
                            .map(|&b| {
                                if (32..127).contains(&b) {
                                    b as char
                                } else {
                                    '.'
                                }
                            })
                            .collect();
                        let hex: Vec<String> = chunk.iter().map(|b| format!("{b:02x}")).collect();
                        println!(
                            "dump {:#010x}: {:<47} {text}",
                            address + 16 * i as u32,
                            hex.join(" ")
                        );
                    }
                }
                Err(e) => println!("dump {address:#010x}: {e:?}"),
            }
        }
    }
    gxm_report(system);
    for v in system.unbound_variables() {
        println!("unbound imported variable {:#010x} ({})", v.nid, v.library);
    }
    println!("threads (virtual time {} us):", system.kernel.now_us());
    for (uid, name, priority, state) in system.kernel.thread_summary() {
        println!("  {uid:#x} {name:?} priority {priority:#x}: {state}");
    }
}

/// NID -> name from docs/imports.md, when it can be found next to the crate.
fn import_names() -> HashMap<u32, String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/imports.md");
    let text = std::fs::read_to_string(path).unwrap_or_default();
    text.lines()
        .filter_map(|line| {
            let cells: Vec<&str> = line.split('|').map(str::trim).collect();
            let nid = cells.get(2)?.trim_matches('`').strip_prefix("0x")?;
            let name = cells.get(3)?.trim_matches('`');
            Some((u32::from_str_radix(nid, 16).ok()?, name.to_string()))
        })
        .collect()
}
