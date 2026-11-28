//! A census of the user's shader pack through the middle stages, when
//! `PVI_SHADER_PACK` names it: every native program is decoded, given its
//! graph, its SSA form, its structured form and its resource list. The
//! test prints counts only (programs passing each stage, refusals by
//! reason, what the stages found), never contents. The old translator's
//! IR and structuring run on the same programs as an oracle, unless
//! `PVI_SHADER_NO_ORACLE` is set.

use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::cfg::Cfg;
use crate::container::{NativeProgram, ShaderContainer};
use crate::ir::{Ir, IrError, IrOptions};
use crate::isa::{Program, WaveSize};
use crate::pack_tests::{MARKER, find_all, record};
use crate::resource::{self, Resources};
use crate::structure::{BranchKind, LaneExit, StructureError, Structured};

/// What one program gave, by stage.
#[derive(Clone, Default)]
struct Outcome {
    /// The first stage that failed and why; `None` if all passed.
    failed: Option<(&'static str, String)>,
    counts: BTreeMap<String, usize>,
    old_structured: Option<bool>,
}

fn ir_reason(e: &IrError) -> String {
    match e {
        IrError::Unsupported { what, .. } => format!("Unsupported {what}"),
        other => variant(&format!("{other:?}")),
    }
}

fn variant(debug: &str) -> String {
    debug.split([' ', '{', '(']).next().unwrap_or("").to_owned()
}

fn structure_reason(e: &StructureError) -> String {
    let file = |r: crate::ir::Reg| {
        let name = r.to_string();
        name.trim_end_matches(|c: char| c.is_numeric()).to_owned()
    };
    match e {
        StructureError::DivergentScalarJoin { reg, read, .. }
        | StructureError::TemporalDivergence { reg, read, .. } => {
            format!(
                "{} {} read by {read:?}",
                variant(&format!("{e:?}")),
                file(*reg)
            )
        }
        StructureError::DivergentMaskJoin { read, .. } => {
            format!("{} read by {read:?}", variant(&format!("{e:?}")))
        }
        _ => variant(&format!("{e:?}")),
    }
}

fn count(o: &mut Outcome, key: impl Into<String>, n: usize) {
    *o.counts.entry(key.into()).or_default() += n;
}

fn structured_counts(o: &mut Outcome, s: &Structured) {
    for b in s.blocks() {
        if let LaneExit::Branch { kind, .. } = b.exit {
            let k = match kind {
                BranchKind::Uniform => "branch uniform",
                BranchKind::Lane => "branch lane",
                BranchKind::WaveAny { .. } => "branch wave-any",
            };
            count(o, k, 1);
        }
        count(
            o,
            "guarded ops",
            b.guards.iter().filter(|g| g.is_some()).count(),
        );
    }
    for l in s.lane_ops() {
        count(o, format!("lane op {:?}", l.kind), 1);
    }
    count(o, "loops", s.loops().len());
    count(
        o,
        "loops divergent",
        s.loops().iter().filter(|l| l.divergent_exit).count(),
    );
    count(o, "waterfalls", s.waterfalls().len());
    count(o, format!("rounds {}", s.rounds()), 1);
}

fn resource_counts(o: &mut Outcome, r: &Resources) {
    for u in r.uses() {
        count(o, format!("resource {:?} {}", u.role, u.source.kind()), 1);
    }
    for a in r.scalar_loads() {
        count(o, format!("scalar address {}", a.base.kind()), 1);
    }
}

fn old_structured(code: &[u32], wave: WaveSize, vgprs: u16) -> bool {
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    pvi_shader::ir::build(&bytes, wave == WaveSize::Wave64, vgprs)
        .is_ok_and(|p| pvi_shader::structure::structure(&p).is_ok())
}

fn run(p: &NativeProgram) -> Outcome {
    let mut o = Outcome::default();
    let code = p.patched_code();
    if std::env::var_os("PVI_SHADER_NO_ORACLE").is_none() {
        o.old_structured = Some(old_structured(&code, p.wave, p.vgprs));
    }
    let Ok(program) = Program::decode(&code, p.wave) else {
        o.failed = Some(("decode", String::new()));
        return o;
    };
    let Ok(cfg) = Cfg::build(&program) else {
        o.failed = Some(("cfg", String::new()));
        return o;
    };
    let ir = match Ir::build(
        &program,
        &cfg,
        IrOptions {
            vgprs: p.vgprs.max(1),
        },
    ) {
        Ok(ir) => ir,
        Err(e) => {
            o.failed = Some(("ir", ir_reason(&e)));
            return o;
        }
    };
    match Structured::build(&program, &cfg, &ir) {
        Ok(s) => structured_counts(&mut o, &s),
        Err(e) => {
            o.failed = Some(("structure", structure_reason(&e)));
            return o;
        }
    }
    match resource::trace(&program, &ir, p.stage, &p.user_data) {
        Ok(r) => resource_counts(&mut o, &r),
        Err(e) => o.failed = Some(("resource", variant(&format!("{e:?}")))),
    }
    o
}

#[derive(Default)]
struct Census {
    programs: usize,
    cache: HashMap<u64, Outcome>,
    passed: BTreeMap<&'static str, usize>,
    refused: BTreeMap<(&'static str, String), usize>,
    found: BTreeMap<String, usize>,
    oracle: BTreeMap<(bool, bool), usize>,
}

const STAGES: [&str; 5] = ["decode", "cfg", "ir", "structure", "resource"];

fn key(p: &NativeProgram) -> u64 {
    let mut h = DefaultHasher::new();
    (&p.code, p.wave == WaveSize::Wave64, p.vgprs, p.stage).hash(&mut h);
    h.finish()
}

/// Runs each distinct program once, on every core.
fn run_all(programs: &[NativeProgram]) -> HashMap<u64, Outcome> {
    let mut distinct: HashMap<u64, &NativeProgram> = HashMap::new();
    for p in programs {
        distinct.entry(key(p)).or_insert(p);
    }
    let list: Vec<(u64, &NativeProgram)> = distinct.into_iter().collect();
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let chunk = list.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let workers: Vec<_> = list
            .chunks(chunk)
            .map(|part| s.spawn(move || part.iter().map(|&(k, p)| (k, run(p))).collect::<Vec<_>>()))
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("a census worker finishes"))
            .collect()
    })
}

impl Census {
    fn program(&mut self, p: &NativeProgram) {
        self.programs += 1;
        let o = self.cache.get(&key(p)).cloned().unwrap_or_default();
        let reached = o
            .failed
            .as_ref()
            .and_then(|(s, _)| STAGES.iter().position(|x| x == s))
            .unwrap_or(STAGES.len());
        for s in &STAGES[..reached] {
            *self.passed.entry(s).or_default() += 1;
        }
        if let Some((stage, reason)) = o.failed {
            *self.refused.entry((stage, reason)).or_default() += 1;
        }
        for (k, n) in o.counts {
            *self.found.entry(k).or_default() += n;
        }
        let new_ok = reached > 3;
        if let Some(old) = o.old_structured {
            *self.oracle.entry((old, new_ok)).or_default() += 1;
        }
    }

    fn run(&mut self, programs: &[NativeProgram]) {
        self.cache = run_all(programs);
        for p in programs {
            self.program(p);
        }
    }

    fn report(&self) {
        eprintln!(
            "stages: {} programs ({} distinct)",
            self.programs,
            self.cache.len()
        );
        for s in STAGES {
            eprintln!(
                "stages: {s} passed {}",
                self.passed.get(s).copied().unwrap_or(0)
            );
        }
        for ((stage, reason), n) in &self.refused {
            eprintln!("stages: refused at {stage}: {reason} x{n}");
        }
        for (k, n) in &self.found {
            eprintln!("stages: found {k}: {n}");
        }
        for ((old, new), n) in &self.oracle {
            eprintln!("stages oracle: old structured {old}, new structured {new}: {n}");
        }
    }
}

#[test]
fn the_users_shader_pack_goes_through_the_middle_stages() {
    let Some(path) = std::env::var_os("PVI_SHADER_PACK") else {
        eprintln!("PVI_SHADER_PACK is not set; skipped");
        return;
    };
    let data = std::fs::read(&path).expect("PVI_SHADER_PACK names a readable file");
    let mut programs = Vec::new();
    let mut add = |bytes: &[u8]| {
        if let Ok(c) = ShaderContainer::parse(bytes) {
            programs.extend(c.programs);
        }
    };
    for at in find_all(&data, MARKER) {
        if let Some(bytes) = record(&data, at) {
            add(&bytes);
        }
    }
    for at in find_all(&data, *b"DXBC") {
        if crate::container::Dxbc::parse(&data[at..]).is_ok() {
            add(&data[at..]);
        }
    }
    let mut census = Census::default();
    census.run(&programs);
    census.report();
    assert!(census.programs > 0, "no programs found");
}
