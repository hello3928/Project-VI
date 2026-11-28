//! A census of the user's shader pack, when `PVI_SHADER_PACK` names it:
//! every container in the file is parsed, every native program decoded and
//! its control-flow graph built. The test prints counts only and asserts
//! properties, never contents.
//!
//! Containers are found as the old tools find them: shader database
//! records (a `u32` size, the marker `0x000DDCE7`, the size again, the
//! unpacked size, then raw DEFLATE), and containers stored as they are,
//! by their `DXBC` magic.

use std::collections::{BTreeMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

use pvi_shader as old_shader;
use pvi_shader::gfx10 as old;

use crate::cfg::Cfg;
use crate::container::{ShaderContainer, inflate_raw};
use crate::isa::{DecodeError, Program};
use crate::oracle_tests::{Verdict, judge};

pub(crate) const MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
/// The largest container a record may unpack to.
const MAX_UNPACKED: usize = 64 << 20;

fn u32_at(data: &[u8], at: usize) -> Option<usize> {
    let bytes = data.get(at..at.checked_add(4)?)?;
    usize::try_from(u32::from_le_bytes(bytes.try_into().ok()?)).ok()
}

/// Every offset of `needle` in `data`.
pub(crate) fn find_all(data: &[u8], needle: [u8; 4]) -> Vec<usize> {
    data.windows(4)
        .enumerate()
        .filter_map(|(i, w)| (w == needle).then_some(i))
        .collect()
}

/// The container a database record at the marker `at` unpacks to.
pub(crate) fn record(data: &[u8], at: usize) -> Option<Vec<u8>> {
    let n = u32_at(data, at.checked_sub(4)?)?;
    let unpacked = u32_at(data, at + 8)?;
    if u32_at(data, at + 4)? != n || n < 12 || unpacked > MAX_UNPACKED {
        return None;
    }
    let packed = data.get(at + 12..at + n)?;
    inflate_raw(packed, unpacked)
        .ok()
        .filter(|out| out.len() == unpacked)
}

#[derive(Default)]
struct Census {
    records: usize,
    not_records: usize,
    raw_containers: usize,
    container_errors: BTreeMap<String, usize>,
    programs: usize,
    unique_programs: HashSet<u64>,
    decoded: usize,
    instructions: usize,
    unknown: BTreeMap<String, usize>,
    decode_errors: BTreeMap<String, usize>,
    blocks: usize,
    cfg_errors: BTreeMap<String, usize>,
    old_failed: BTreeMap<&'static str, usize>,
    oracle_programs_differ: usize,
    oracle_agree: usize,
    oracle_known: BTreeMap<String, usize>,
    oracle_unexpected: BTreeMap<&'static str, usize>,
}

impl Census {
    fn container(&mut self, bytes: &[u8]) {
        let container = match ShaderContainer::parse(bytes) {
            Ok(c) => c,
            Err(e) => return *self.container_errors.entry(e.to_string()).or_default() += 1,
        };
        for p in &container.programs {
            self.programs += 1;
            let mut h = DefaultHasher::new();
            p.code.hash(&mut h);
            self.unique_programs.insert(h.finish());
            self.program(&p.patched_code(), p.wave);
        }
    }

    fn program(&mut self, code: &[u32], wave: crate::isa::WaveSize) {
        let program = match Program::decode(code, wave) {
            Ok(p) => p,
            Err(DecodeError::UnknownOpcode {
                encoding, opcode, ..
            }) => {
                let key = format!("{encoding:?} {opcode:#x}");
                return *self.unknown.entry(key).or_default() += 1;
            }
            Err(e) => {
                let kind = format!("{e:?}");
                let kind = kind.split([' ', '{']).next().unwrap_or("").to_owned();
                return *self.decode_errors.entry(kind).or_default() += 1;
            }
        };
        self.decoded += 1;
        self.instructions += program.instructions().len();
        match Cfg::build(&program) {
            Ok(cfg) => self.blocks += cfg.blocks().len(),
            Err(e) => *self.cfg_errors.entry(e.to_string()).or_default() += 1,
        }
        self.oracle(&program, code, wave);
    }

    /// Compares the program with the old decoder's reading of it.
    fn oracle(&mut self, program: &Program, code: &[u32], wave: crate::isa::WaveSize) {
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let theirs = match old::decode(&bytes) {
            Ok(t) => t,
            Err(e) => {
                let reason = match e {
                    old_shader::ShaderError::Isa { reason, .. } => reason,
                    old_shader::ShaderError::Unsupported { what, .. } => what,
                    _ => "other",
                };
                return *self.old_failed.entry(reason).or_default() += 1;
            }
        };
        let mine = program.instructions();
        let same = mine.len() == theirs.len()
            && mine
                .iter()
                .zip(&theirs)
                .all(|(m, t)| usize::try_from(m.offset).ok() == Some(t.offset));
        if !same {
            self.oracle_programs_differ += 1;
            return;
        }
        for (m, t) in mine.iter().zip(&theirs) {
            match judge(m, t, wave) {
                Verdict::Agree => self.oracle_agree += 1,
                Verdict::Known(d) => *self.oracle_known.entry(format!("{d:?}")).or_default() += 1,
                Verdict::Unexpected(_) => {
                    // Opcode names only: the operands are the title's code.
                    *self.oracle_unexpected.entry(m.name()).or_default() += 1;
                }
            }
        }
    }

    fn report(&self) {
        eprintln!(
            "pack: {} database records ({} marker hits that are no record), {} raw containers",
            self.records, self.not_records, self.raw_containers
        );
        eprintln!("pack: containers not parsed {:?}", self.container_errors);
        eprintln!(
            "pack: {} native programs ({} distinct), {} decoded, {} instructions, {} blocks",
            self.programs,
            self.unique_programs.len(),
            self.decoded,
            self.instructions,
            self.blocks
        );
        eprintln!("pack: unknown opcodes {:?}", self.unknown);
        eprintln!("pack: other decode errors {:?}", self.decode_errors);
        eprintln!("pack: graph errors {:?}", self.cfg_errors);
        eprintln!(
            "pack oracle: old decoder failed {:?}, programs with other instruction offsets {}",
            self.old_failed, self.oracle_programs_differ
        );
        eprintln!(
            "pack oracle: instructions agreeing {}, known divergences {:?}, unexpected by opcode {:?}",
            self.oracle_agree, self.oracle_known, self.oracle_unexpected
        );
    }
}

#[test]
fn the_users_shader_pack_decodes() {
    let Some(path) = std::env::var_os("PVI_SHADER_PACK") else {
        eprintln!("PVI_SHADER_PACK is not set; skipped");
        return;
    };
    let data = std::fs::read(&path).expect("PVI_SHADER_PACK names a readable file");
    let mut census = Census::default();
    for at in find_all(&data, MARKER) {
        match record(&data, at) {
            Some(bytes) => {
                census.records += 1;
                census.container(&bytes);
            }
            None => census.not_records += 1,
        }
    }
    for at in find_all(&data, *b"DXBC") {
        if crate::container::Dxbc::parse(&data[at..]).is_ok() {
            census.raw_containers += 1;
            census.container(&data[at..]);
        }
    }
    census.report();
    assert!(
        census.records + census.raw_containers > 0,
        "no shader containers found"
    );
    assert!(census.decoded > 0);
}
