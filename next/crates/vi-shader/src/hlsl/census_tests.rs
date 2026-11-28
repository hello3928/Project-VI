//! A census of the user's shader pack through the HLSL stage and DXC,
//! when `PVI_SHADER_PACK` names it: every distinct native program is
//! translated, compiled and validated on a pool of [`WORKERS`] threads.
//! The test prints counts and timings only: programs that emit HLSL,
//! compile and validate, per stage; refusals by reason; DXC's errors by
//! kind (digits and names stripped); total and median compile time.
//!
//! `PVI_CENSUS_LIMIT` caps the programs, `PVI_CENSUS_APPROX=1` lets split
//! 64-lane waves approximate, `PVI_CENSUS_EMIT_ONLY=1` skips DXC,
//! `PVI_CENSUS_STAGE` keeps the programs whose stage key contains it,
//! `PVI_CENSUS_WORKERS` sets the threads (at most [`MAX_WORKERS`]), and
//! `PVI_CENSUS_DUMP` names a folder outside the repository for a few
//! failing sources, for debugging.

use std::collections::{BTreeMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::{Options, Signatures, Translation, translate};
use crate::container::{NativeProgram, ShaderContainer, SignatureElement};
use crate::dxc::{Dxc, DxcError, Job};
use crate::isa::WaveSize;
use crate::pack_tests::{MARKER, find_all, record};

/// Compile threads, unless `PVI_CENSUS_WORKERS` says otherwise.
const WORKERS: usize = 12;
/// The most threads `PVI_CENSUS_WORKERS` may ask for.
const MAX_WORKERS: usize = 64;
/// Failing sources written per kind when dumping.
const DUMPS_PER_KIND: usize = 3;

struct Item {
    program: NativeProgram,
    inputs: Vec<SignatureElement>,
    outputs: Vec<SignatureElement>,
    prims: Vec<SignatureElement>,
}

#[derive(Default)]
struct Tally {
    total: BTreeMap<String, usize>,
    emitted: BTreeMap<String, usize>,
    compiled: BTreeMap<String, usize>,
    validated: BTreeMap<String, usize>,
    refused: BTreeMap<String, usize>,
    refused_by_stage: BTreeMap<String, BTreeMap<String, usize>>,
    emit_by_stage: BTreeMap<String, Duration>,
    slowest: Vec<(Duration, u64, String)>,
    slow_compiles: Vec<(Duration, u64, String)>,
    done: usize,
    dxc_errors: BTreeMap<String, usize>,
    validator_errors: BTreeMap<String, usize>,
    times: Vec<Duration>,
    validate_time: Duration,
    emit_time: Duration,
    dumped: BTreeMap<String, usize>,
}

fn stage_key(p: &NativeProgram) -> String {
    format!(
        "{:?} wave{}",
        p.stage,
        if p.wave == WaveSize::Wave64 { 64 } else { 32 }
    )
}

fn gather(data: &[u8], limit: usize) -> Vec<Item> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut add = |bytes: &[u8], out: &mut Vec<Item>| {
        let Ok(c) = ShaderContainer::parse(bytes) else {
            return;
        };
        for p in &c.programs {
            let mut h = DefaultHasher::new();
            (&p.code, p.wave == WaveSize::Wave64, p.stage, p.vgprs).hash(&mut h);
            if out.len() < limit && seen.insert(h.finish()) {
                out.push(Item {
                    program: p.clone(),
                    inputs: c.inputs.clone(),
                    outputs: c.outputs.clone(),
                    prims: c.primitive_outputs.clone(),
                });
            }
        }
    };
    for at in find_all(data, MARKER) {
        if let Some(bytes) = record(data, at) {
            add(&bytes, &mut out);
        }
    }
    for at in find_all(data, *b"DXBC") {
        if crate::container::Dxbc::parse(&data[at..]).is_ok() {
            add(&data[at..], &mut out);
        }
    }
    out
}

/// DXC's first error line with digits and quoted names stripped.
fn kind(message: &str) -> String {
    let line = message
        .lines()
        .find(|l| l.contains("error"))
        .unwrap_or_else(|| message.lines().next().unwrap_or(""));
    let line = line.split("error:").nth(1).unwrap_or(line);
    let mut out = String::new();
    let mut quoted = false;
    for ch in line.chars() {
        match ch {
            '\'' | '"' => {
                quoted = !quoted;
                out.push('\'');
            }
            _ if quoted => {}
            '0'..='9' => {}
            _ => out.push(ch),
        }
    }
    out.trim().chars().take(120).collect()
}

fn dump(tally: &mut Tally, key: &str, t: &Translation) {
    let Some(dir) = std::env::var_os("PVI_CENSUS_DUMP") else {
        return;
    };
    let n = tally.dumped.entry(key.to_owned()).or_default();
    if *n >= DUMPS_PER_KIND {
        return;
    }
    *n += 1;
    let name = format!("{:016x}.hlsl", t.interface.source_hash);
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(std::path::Path::new(&dir).join(name), &t.source);
}

#[allow(
    clippy::many_single_char_names,
    reason = "a test tally: t the translation, g the lock"
)]
fn run_one(dxc: &Dxc, item: &Item, options: Options, tally: &Mutex<Tally>) {
    let key = stage_key(&item.program);
    let sigs = Signatures {
        inputs: &item.inputs,
        outputs: &item.outputs,
        primitive_outputs: &item.prims,
    };
    let started = Instant::now();
    let t = translate(&item.program, sigs, &options);
    let emit_time = started.elapsed();
    note_emit(tally, &key, &item.program, emit_time);
    let lock = || {
        tally
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };
    let t = match t {
        Ok(t) => t,
        Err(e) => {
            let mut g = lock();
            *g.total.entry(key.clone()).or_default() += 1;
            *g.refused.entry(e.reason()).or_default() += 1;
            *g.refused_by_stage
                .entry(key.clone())
                .or_default()
                .entry(e.reason())
                .or_default() += 1;
            g.emit_time += emit_time;
            return;
        }
    };
    if emit_only() {
        let mut g = lock();
        g.emit_time += emit_time;
        *g.total.entry(key.clone()).or_default() += 1;
        *g.emitted.entry(key).or_default() += 1;
        return;
    }
    let job = Job {
        source: &t.source,
        entry: t.interface.entry,
        profile: t.interface.profile,
        arguments: Translation::compile_arguments(),
    };
    let started = Instant::now();
    let r = dxc.compile(&job);
    let elapsed = started.elapsed();
    let mut g = lock();
    g.emit_time += emit_time;
    *g.total.entry(key.clone()).or_default() += 1;
    *g.emitted.entry(key.clone()).or_default() += 1;
    count_compile(&mut g, key, r, elapsed, &t);
}

/// `PVI_CENSUS_EMIT_ONLY=1`: translate without compiling.
fn emit_only() -> bool {
    std::env::var("PVI_CENSUS_EMIT_ONLY").is_ok_and(|v| v == "1")
}

/// Slowest emissions kept for the report.
const SLOWEST: usize = 8;

/// Records one emission's time by stage, and the slowest programs.
fn note_emit(tally: &Mutex<Tally>, key: &str, p: &NativeProgram, t: Duration) {
    let mut g = tally
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *g.emit_by_stage.entry(key.to_owned()).or_default() += t;
    let hash = super::program_hash(&p.code);
    g.slowest.push((t, hash, key.to_owned()));
    g.slowest.sort_by_key(|s| std::cmp::Reverse(s.0));
    g.slowest.truncate(SLOWEST);
}

/// Compiles between progress lines.
const PROGRESS_EVERY: usize = 2000;

/// Counts one compile's outcome.
#[allow(
    clippy::many_single_char_names,
    reason = "g the tally, r the result, t the translation"
)]
fn count_compile(
    g: &mut Tally,
    key: String,
    r: Result<crate::dxc::Compiled, DxcError>,
    elapsed: Duration,
    t: &Translation,
) {
    g.slow_compiles
        .push((elapsed, t.interface.source_hash, key.clone()));
    g.slow_compiles.sort_by_key(|s| std::cmp::Reverse(s.0));
    g.slow_compiles.truncate(SLOWEST);
    g.done += 1;
    if g.done.is_multiple_of(PROGRESS_EVERY) {
        eprintln!("hlsl census: progress {} compiled", g.done);
    }
    match r {
        Ok(c) => {
            *g.compiled.entry(key.clone()).or_default() += 1;
            *g.validated.entry(key).or_default() += 1;
            g.times.push(c.compile_time);
            g.validate_time += c.validate_time;
        }
        Err(DxcError::Validate(m)) => {
            *g.compiled.entry(key).or_default() += 1;
            let k = kind(&m);
            *g.validator_errors.entry(k.clone()).or_default() += 1;
            g.times.push(elapsed);
            dump(g, &format!("v{k}"), t);
        }
        Err(e) => {
            let k = match &e {
                DxcError::Compile(m) => kind(m),
                other => format!("{other}"),
            };
            *g.dxc_errors.entry(k.clone()).or_default() += 1;
            g.times.push(elapsed);
            dump(g, &k, t);
        }
    }
}

fn report(t: &mut Tally, wall: Duration, programs: usize) {
    eprintln!(
        "hlsl census: {programs} distinct programs, wall {:.1} s",
        wall.as_secs_f64()
    );
    for (k, n) in &t.total {
        let get = |m: &BTreeMap<String, usize>| m.get(k).copied().unwrap_or(0);
        eprintln!(
            "hlsl census: {k}: {n} programs, {} emit, {} compile, {} validate",
            get(&t.emitted),
            get(&t.compiled),
            get(&t.validated)
        );
    }
    let mut refused: Vec<_> = t.refused.iter().collect();
    refused.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    for (r, n) in refused.iter().take(60) {
        eprintln!("hlsl census: refused {r}: {n}");
    }
    for (k, m) in &t.refused_by_stage {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
        for (r, n) in v.iter().take(12) {
            eprintln!("hlsl census: {k}: refused {r}: {n}");
        }
    }
    for (k, d) in &t.emit_by_stage {
        eprintln!("hlsl census: {k}: emission {:.1} s", d.as_secs_f64());
    }
    for (what, list) in [("emission", &t.slowest), ("compile", &t.slow_compiles)] {
        for (d, h, k) in list {
            eprintln!(
                "hlsl census: slow {what} {h:016x} ({k}): {:.2} s",
                d.as_secs_f64()
            );
        }
    }
    for (m, title) in [
        (&t.dxc_errors, "dxc error"),
        (&t.validator_errors, "validator error"),
    ] {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
        for (k, n) in v.iter().take(25) {
            eprintln!("hlsl census: {title} {k}: {n}");
        }
    }
    t.times.sort_unstable();
    let total: Duration = t.times.iter().sum();
    let median = t.times.get(t.times.len() / 2).copied().unwrap_or_default();
    eprintln!(
        "hlsl census: DXC compile total {:.1} s over {} programs, median {:.1} ms; validation total {:.1} s; HLSL emission total {:.1} s",
        total.as_secs_f64(),
        t.times.len(),
        median.as_secs_f64() * 1e3,
        t.validate_time.as_secs_f64(),
        t.emit_time.as_secs_f64()
    );
}

#[test]
fn the_users_shader_pack_translates_compiles_and_validates() {
    let Some(path) = std::env::var_os("PVI_SHADER_PACK") else {
        eprintln!("PVI_SHADER_PACK is not set; skipped");
        return;
    };
    let dxc = match Dxc::shared() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("no DXC ({e}); skipped");
            return;
        }
    };
    let limit = std::env::var("PVI_CENSUS_LIMIT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);
    let options = Options {
        approximate_halves: std::env::var("PVI_CENSUS_APPROX").is_ok_and(|v| v == "1"),
        ..Options::default()
    };
    let data = std::fs::read(&path).expect("PVI_SHADER_PACK names a readable file");
    let stage = std::env::var("PVI_CENSUS_STAGE").unwrap_or_default();
    let mut items = gather(&data, usize::MAX);
    items.retain(|i| stage_key(&i.program).contains(&stage));
    items.truncate(limit);
    let workers = std::env::var("PVI_CENSUS_WORKERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(WORKERS)
        .clamp(1, MAX_WORKERS);
    let tally = Mutex::new(Tally::default());
    let next = AtomicUsize::new(0);
    let started = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                for _ in 0..items.len() {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(i) else { break };
                    run_one(dxc, item, options, &tally);
                }
            });
        }
    });
    let mut t = tally.into_inner().expect("no worker panicked");
    report(&mut t, started.elapsed(), items.len());
    assert!(!items.is_empty(), "no programs found");
}

/// Debugging aid: `PVI_CENSUS_SHOW=<reason part>` writes the SSA text of
/// programs refused for that reason to `PVI_CENSUS_DUMP` (outside the
/// repository): `PVI_CENSUS_STAGE` keeps those whose stage key contains
/// it, `PVI_CENSUS_SKIP` skips the first ones and `PVI_CENSUS_COUNT`
/// writes that many (`show<n>.txt`, default 1).
#[test]
fn show_a_refused_program() {
    let (Some(path), Ok(want), Some(dir)) = (
        std::env::var_os("PVI_SHADER_PACK"),
        std::env::var("PVI_CENSUS_SHOW"),
        std::env::var_os("PVI_CENSUS_DUMP"),
    ) else {
        return;
    };
    let data = std::fs::read(&path).expect("readable pack");
    let number = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default)
    };
    let skip = number("PVI_CENSUS_SKIP", 0);
    let count = number("PVI_CENSUS_COUNT", 1);
    let stage = std::env::var("PVI_CENSUS_STAGE").unwrap_or_default();
    let mut found = 0;
    for item in gather(&data, usize::MAX) {
        if !stage_key(&item.program).contains(&stage) {
            continue;
        }
        let sigs = Signatures {
            inputs: &item.inputs,
            outputs: &item.outputs,
            primitive_outputs: &item.prims,
        };
        let Err(e) = translate(&item.program, sigs, &Options::default()) else {
            continue;
        };
        if !e.reason().contains(&want) {
            continue;
        }
        found += 1;
        if found <= skip {
            continue;
        }
        let code = item.program.patched_code();
        let p = crate::isa::Program::decode(&code, item.program.wave).expect("decodes");
        let cfg = crate::cfg::Cfg::build(&p).expect("graph");
        let ir = crate::ir::Ir::build(
            &p,
            &cfg,
            crate::ir::IrOptions {
                vgprs: item.program.vgprs.max(1),
            },
        )
        .expect("ir");
        let _ = std::fs::create_dir_all(&dir);
        let text = format!("{e:?}\n{:?}\n{}", item.program.io, ir.text(&p));
        let name = format!("show{}.txt", found - skip);
        let _ = std::fs::write(std::path::Path::new(&dir).join(name), text);
        eprintln!("written: {e:?}");
        if found - skip >= count {
            return;
        }
    }
}

/// The GPU side's hash of a container's bytes (`vi_gpu::shader_hash`),
/// which its logs name pipelines' shaders by.
fn container_hash(bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = 0xcbf2_9ce4_8422_2325 ^ bytes.len() as u64;
    let (words, rest) = bytes.as_chunks::<8>();
    for w in words {
        hash = (hash ^ u64::from_le_bytes(*w)).wrapping_mul(PRIME);
    }
    for &b in rest {
        hash = (hash ^ u64::from(b)).wrapping_mul(PRIME);
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^ hash >> 33
}

/// The first program of the pack's container whose GPU-side hash is
/// `want`.
fn container_item(data: &[u8], want: &str) -> Option<Item> {
    for at in find_all(data, MARKER) {
        let Some(bytes) = record(data, at) else {
            continue;
        };
        if format!("{:016x}", container_hash(&bytes)) != want {
            continue;
        }
        let c = ShaderContainer::parse(&bytes).ok()?;
        return c.programs.first().map(|p| Item {
            program: p.clone(),
            inputs: c.inputs.clone(),
            outputs: c.outputs.clone(),
            prims: c.primitive_outputs.clone(),
        });
    }
    None
}

/// Debugging aid: `PVI_CENSUS_HASH=<program hash>` prints how long each
/// stage of the translation takes for that program (a hash of its code,
/// or the GPU side's hash of its container), and with `PVI_CENSUS_DUMP`
/// writes its HLSL there and compiles it.
#[test]
fn time_one_program() {
    let (Some(path), Ok(want)) = (
        std::env::var_os("PVI_SHADER_PACK"),
        std::env::var("PVI_CENSUS_HASH"),
    ) else {
        return;
    };
    let data = std::fs::read(&path).expect("readable pack");
    let Some(item) = find_item(&data, &want) else {
        eprintln!("no program of that hash");
        return;
    };
    let p = &item.program;
    let mut t = Instant::now();
    let mut lap = |what: &str| {
        eprintln!("{what}: {:.3} s", t.elapsed().as_secs_f64());
        t = Instant::now();
    };
    let code = p.patched_code();
    let decoded = crate::isa::Program::decode(&code, p.wave).expect("decodes");
    let cfg = crate::cfg::Cfg::build(&decoded).expect("graph");
    let options = crate::ir::IrOptions {
        vgprs: p.vgprs.max(1),
    };
    let ir = crate::ir::Ir::build(&decoded, &cfg, options).expect("ir");
    lap("decode, graph and SSA");
    if let Some(dir) = std::env::var_os("PVI_CENSUS_DUMP") {
        let _ = std::fs::create_dir_all(&dir);
        let path = std::path::Path::new(&dir).join(format!("{want}.ir.txt"));
        let _ = std::fs::write(path, ir.text(&decoded));
    }
    let st = crate::structure::Structured::build(&decoded, &cfg, &ir);
    lap("structure");
    let r = crate::resource::trace(&decoded, &ir, p.stage, &p.user_data);
    lap("resources");
    let sigs = Signatures {
        inputs: &item.inputs,
        outputs: &item.outputs,
        primitive_outputs: &item.prims,
    };
    let full = translate(p, sigs, &Options::default());
    lap("whole translation");
    eprintln!(
        "{} instructions, {} blocks, structure {:?}, resources ok {}, result {:?}",
        decoded.instructions().len(),
        cfg.blocks().len(),
        st.as_ref().map(|s| (s.bools().len(), s.rounds())),
        r.is_ok(),
        full.as_ref()
            .map(|t| t.source.len())
            .map_err(super::Refusal::reason)
    );
    if let Ok(t) = full {
        dump_and_compile(&want, &t);
    }
}

/// The program `want` names: in a container saved outside the
/// repository (`PVI_CENSUS_CONTAINER`, as the title passed it; its compute
/// program), by the GPU side's container hash, or by its code's hash.
fn find_item(data: &[u8], want: &str) -> Option<Item> {
    let saved = std::env::var_os("PVI_CENSUS_CONTAINER")
        .and_then(|f| std::fs::read(f).ok())
        .and_then(|b| ShaderContainer::parse(&b).ok())
        .and_then(|c| {
            let p = c
                .programs
                .iter()
                .find(|p| p.stage == crate::container::HwStage::Cs)?;
            Some(Item {
                program: p.clone(),
                inputs: c.inputs.clone(),
                outputs: c.outputs.clone(),
                prims: c.primitive_outputs.clone(),
            })
        });
    saved.or_else(|| container_item(data, want)).or_else(|| {
        gather(data, usize::MAX).into_iter().find(|i| {
            // As stored, or as translated (`Interface::source_hash`).
            let stored = super::program_hash(&i.program.code);
            let patched = super::program_hash(&i.program.patched_code());
            [stored, patched]
                .iter()
                .any(|h| format!("{h:016x}") == want)
        })
    })
}

/// Writes `t`'s HLSL to `PVI_CENSUS_DUMP` (outside the repository) and
/// compiles it, printing the time.
fn dump_and_compile(want: &str, t: &Translation) {
    let (Some(dir), Ok(dxc)) = (std::env::var_os("PVI_CENSUS_DUMP"), Dxc::shared()) else {
        return;
    };
    let _ = std::fs::create_dir_all(&dir);
    let name = format!("{want}.{}.hlsl", t.interface.profile);
    let _ = std::fs::write(std::path::Path::new(&dir).join(name), &t.source);
    let job = Job {
        source: &t.source,
        entry: t.interface.entry,
        profile: t.interface.profile,
        arguments: Translation::compile_arguments(),
    };
    let started = Instant::now();
    let r = dxc.compile(&job);
    eprintln!(
        "compile {:.3} s: {:?}",
        started.elapsed().as_secs_f64(),
        r.map(|c| c.dxil.len())
    );
}
