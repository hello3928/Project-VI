//! The emission driver: the context every lowering works in ([`Cx`]),
//! one op at a time ([`OpOut`] and how a guard wraps it), and the whole
//! source put together from the prelude, the stage's declarations, the
//! value declarations and the body.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use super::text::{Text, hex};
use super::{
    Halves, HostWave, Interface, Options, Refusal, Signatures, Stage, Translation, barrier, bools,
    flow, image, lanes, memory, prelude, salu, stage, valu,
};
use crate::cfg::{BlockId, Cfg};
use crate::container::{HwStage, NativeProgram, StageIo};
use crate::ir::{Def, Ir, Op, OpClass, OpRef, Reg, RegFile, ValueId};
use crate::isa::{Encoding, Instruction, Operand, Program, SpecialSource, WaveSize};
use crate::resource::Resources;
use crate::structure::{Atom, Bool, Bools, LaneOpKind, Structured};

/// Everything the front end made of one program.
pub(super) struct Parts<'a> {
    pub native: &'a NativeProgram,
    pub code: &'a [u32],
    pub program: &'a Program,
    pub cfg: &'a Cfg,
    pub ir: &'a Ir,
    pub structured: &'a Structured,
    pub resources: &'a Resources,
    pub signatures: Signatures<'a>,
    pub options: Options,
    /// Fixed samplers go to the fixed-sampler table, not host constants.
    pub samplers_in_table: bool,
    /// Ballots taken before their reads, where lanes of the mask are not
    /// running ([`super::outside`]).
    pub early: &'a [super::outside::Early],
}

/// Who reads a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Reader {
    Op(OpRef),
    Phi(ValueId),
    Branch(BlockId),
}

/// What one op lowers to: statements every reaching lane runs (`pure`),
/// side effects only its guarded lanes run (`effects`), and the values it
/// defines with their expressions.
#[derive(Debug, Default)]
pub(super) struct OpOut {
    pub pure: Vec<String>,
    pub effects: Vec<String>,
    pub defs: Vec<(ValueId, String)>,
    /// Values the effects assign themselves (an atomic's return).
    pub effect_defs: Vec<ValueId>,
    /// A further condition for writing VGPRs (DPP's row and bank masks,
    /// out-of-range source lanes).
    pub enable: Option<String>,
    /// The op ignores EXEC: no guard applies.
    pub unguarded: bool,
}

impl OpOut {
    pub fn def(&mut self, v: ValueId, e: impl Into<String>) {
        self.defs.push((v, e.into()));
    }
}

/// The emission context.
pub(super) struct Cx<'a> {
    pub p: &'a Parts<'a>,
    pub bools: Bools,
    /// Derived masks by either dword: (low, high, lane bit).
    pub masks: HashMap<ValueId, (ValueId, ValueId, Bool)>,
    pub lane_ops: HashMap<OpRef, Vec<LaneOpKind>>,
    pub waterfall_reads: HashSet<OpRef>,
    pub discards: HashMap<OpRef, Bool>,
    pub readers: HashMap<ValueId, Vec<Reader>>,
    pub uniform: Vec<bool>,
    /// Values the same in every thread of the group (the same as
    /// `uniform` for a group of one wave).
    pub group_uniform: Vec<bool>,
    pub halves: Halves,
    pub stage: Stage,
    pub wave64: bool,
    pub iface: Interface,
    pub out: Text,
    /// Declarations at file scope (stage I/O, group-shared memory, code).
    pub globals: Vec<String>,
    pub assigned: Vec<bool>,
    pub read: Vec<bool>,
    /// Atoms kept as `bool` variables, by atom index.
    pub stored: Vec<bool>,
    pub atom_index: HashMap<Atom, usize>,
    pub st: stage::StageState,
    /// Block of the op being lowered, and its reach.
    pub block: BlockId,
    /// The op being lowered and its guard.
    pub cur: OpRef,
    pub guard: Option<Bool>,
    pub lds_used: bool,
    /// Wave-wide values pass through group-shared memory (`vi_share`).
    pub wave_share: bool,
    /// The blocks of the exchanges (`vi_share`).
    pub share_blocks: Vec<BlockId>,
    /// Descriptor loads from tables, with the table's user-data dword.
    pub desc_loads: HashMap<OpRef, u8>,
    /// Descriptor loads whose dwords are also read as data.
    pub desc_data: HashSet<OpRef>,
    /// Descriptor address variables (`d<n>`).
    pub addr_vars: Vec<u32>,
    /// Samplers a path takes from one of several table entries
    /// ([`super::image::find_sampler_phis`]).
    pub sampler_phis: super::image::SamplerPhis,
    /// Ops with no effect whose results only dead ops read ([`find_dead`]).
    pub dead: HashSet<OpRef>,
    /// Branch conditions held in variables (`c<n>`, [`flow`]).
    pub arm_vars: u32,
    /// The flags of hoisted blocks, by block (`j<n>`, [`flow`]).
    pub flag_vars: std::collections::BTreeSet<u32>,
    /// Exchanges that close arms around them (`vi_sv`, `vi_sg`,
    /// [`lanes`]).
    pub split_shares: u32,
    /// How the barriers are lowered ([`barrier::plan`]).
    pub barriers: barrier::Plan,
    /// Ballots taken before their reads ([`super::outside`]).
    pub outside: super::outside::State,
}

/// Steps [`Cx::constant_of`] may take.
const MAX_FOLD_STEPS: usize = 64;

/// Scalar ops on constants that [`Cx::constant_of`] evaluates.
fn fold(name: &str, v: &[u32]) -> Option<u32> {
    let a = *v.first()?;
    let b = v.get(1).copied().unwrap_or(0);
    Some(match name {
        "s_mov_b32" | "v_mov_b32" | "s_movk_i32" => a,
        "s_brev_b32" => a.reverse_bits(),
        "s_not_b32" => !a,
        "s_and_b32" => a & b,
        "s_or_b32" => a | b,
        "s_xor_b32" => a ^ b,
        "s_andn2_b32" => a & !b,
        "s_lshl_b32" => a << (b & 31),
        "s_lshr_b32" => a >> (b & 31),
        "s_add_u32" | "s_add_i32" => a.wrapping_add(b),
        "s_sub_u32" | "s_sub_i32" => a.wrapping_sub(b),
        "s_mul_i32" => a.wrapping_mul(b),
        "s_bfm_b32" => ((1u32 << (a & 31)).wrapping_sub(1)) << (b & 31),
        _ => return None,
    })
}

/// The register holding dword `dword` of a register operand.
pub(super) fn op_reg(o: Operand, dword: u8) -> Option<Reg> {
    match o {
        Operand::Vgpr(r) => r.first.checked_add(dword).map(Reg::vgpr),
        Operand::Sgpr(_) | Operand::Ttmp(_) | Operand::Named { .. } => {
            let first = o.code().and_then(Reg::scalar_code)?;
            Reg::from_index(first.index() + usize::from(dword)).filter(|r| r.file() != RegFile::Scc)
        }
        _ => None,
    }
}

/// Writes the program of `parts`; `bools` are the structuring stage's
/// diagrams, which every [`Bool`] of `parts` is a node of. Ballots a
/// writing again would take earlier go to `wanted` ([`super::outside`]).
pub(super) fn emit(
    parts: &Parts<'_>,
    bools: Bools,
    wanted: &mut Vec<super::outside::Early>,
) -> Result<Translation, Refusal> {
    let mut cx = Cx::new(parts, bools)?;
    let source = write(&mut cx);
    wanted.extend(cx.outside.wanted());
    Ok(Translation {
        source: source?,
        interface: cx.iface,
    })
}

/// The source of the program, from the context made for it.
fn write(cx: &mut Cx<'_>) -> Result<String, Refusal> {
    barrier::plan(cx)?;
    stage::prepare(cx)?;
    memory::check_descriptor_values(cx)?;
    image::find_sampler_phis(cx)?;
    bools::plan_atoms(cx);
    find_dead(cx)?;
    stage::entry_values(cx)?;
    flow::emit_body(cx)?;
    super::outside::check(cx)?;
    barrier::check(cx)?;
    cx.check_forms()?;
    cx.check_group_shared()?;
    if writes_typed_views(&cx.iface) {
        for v in &mut cx.iface.views {
            v.writes |= v.kind == super::ViewKind::Typed;
        }
        cx.iface.note_slot_tables();
    }
    if cx.iface.page_table {
        // The page table is indexed from the base the host passes.
        cx.iface.host_constant(super::HostConstant::PageBaseLow);
        cx.iface.host_constant(super::HostConstant::PageBaseHigh);
    }
    cx.assemble()
}

/// Whether the program writes a typed buffer view: it then reads every
/// typed view as an unordered access view.
pub(super) fn writes_typed_views(iface: &Interface) -> bool {
    iface
        .views
        .iter()
        .any(|v| v.kind == super::ViewKind::Typed && v.writes)
}

fn hw_stage(native: &NativeProgram) -> Result<Stage, Refusal> {
    match (native.stage, &native.io) {
        (HwStage::Vs, _) => Ok(Stage::Vertex),
        (HwStage::Ps, _) => Ok(Stage::Pixel),
        (HwStage::Cs, _) => Ok(Stage::Compute),
        (HwStage::Ms, StageIo::Ms(_)) => Ok(Stage::Mesh),
        (s, _) => Err(Refusal::Stage(s)),
    }
}

/// How the console wave maps onto host waves. A mesh program cannot
/// choose its wave size (shader model 6.6), so it is written for the
/// narrowest host: a 64-lane wave of more than 32 threads as two halves
/// on any host, which a 64-lane host runs as well.
fn halves(parts: &Parts<'_>, stage: Stage) -> Halves {
    let wave64 = parts.native.wave == WaveSize::Wave64;
    let host_known = stage != Stage::Mesh;
    if !wave64 || (host_known && parts.options.host_wave == HostWave::Lanes64) {
        return Halves::Whole;
    }
    let threads: u32 = match &parts.native.io {
        StageIo::Cs(c) => c.threads.iter().product(),
        StageIo::Ms(m) => m.threads,
        _ => 0,
    };
    match stage {
        Stage::Vertex | Stage::Pixel => Halves::Single,
        _ if threads <= 32 => Halves::Single,
        _ => Halves::Split,
    }
}

/// The structuring stage's masks, by either dword, and its lane ops, by op.
#[allow(
    clippy::type_complexity,
    reason = "the two maps are spelled as the fields they fill"
)]
fn lane_maps(
    st: &crate::structure::Structured,
) -> (
    HashMap<ValueId, (ValueId, ValueId, Bool)>,
    HashMap<OpRef, Vec<LaneOpKind>>,
) {
    let masks = st
        .masks()
        .iter()
        .flat_map(|&(lo, hi, bits)| [(lo, (lo, hi, bits)), (hi, (lo, hi, bits))])
        .collect();
    let mut lane_ops: HashMap<OpRef, Vec<LaneOpKind>> = HashMap::new();
    for l in st.lane_ops() {
        lane_ops.entry(l.at).or_default().push(l.kind);
    }
    (masks, lane_ops)
}

impl<'a> Cx<'a> {
    fn new(p: &'a Parts<'a>, bools: Bools) -> Result<Cx<'a>, Refusal> {
        let stage = hw_stage(p.native)?;
        let st = p.structured;
        let (masks, lane_ops) = lane_maps(st);
        let waterfall_reads = st
            .waterfalls()
            .iter()
            .flat_map(|w| w.reads.iter().copied())
            .collect();
        let discards = st.discards().iter().map(|d| (d.at, d.lanes)).collect();
        let n = p.ir.values().len();
        let hash = super::program_hash(p.code);
        let mut cx = Cx {
            p,
            bools,
            masks,
            lane_ops,
            waterfall_reads,
            discards,
            readers: HashMap::new(),
            uniform: vec![true; n],
            group_uniform: Vec::new(),
            halves: halves(p, stage),
            stage,
            wave64: p.native.wave == WaveSize::Wave64,
            iface: Interface::new(stage, hash),
            out: Text::default(),
            globals: Vec::new(),
            assigned: vec![false; n],
            read: vec![false; n],
            stored: Vec::new(),
            atom_index: HashMap::new(),
            st: stage::StageState::default(),
            block: BlockId(0),
            cur: OpRef {
                block: BlockId(0),
                op: 0,
            },
            guard: None,
            lds_used: false,
            wave_share: false,
            share_blocks: Vec::new(),
            desc_loads: HashMap::new(),
            desc_data: HashSet::new(),
            addr_vars: Vec::new(),
            sampler_phis: super::image::SamplerPhis::default(),
            dead: HashSet::new(),
            arm_vars: 0,
            flag_vars: std::collections::BTreeSet::new(),
            split_shares: 0,
            barriers: barrier::Plan::default(),
            outside: super::outside::State::default(),
        };
        cx.find_readers();
        bools::more_masks(&mut cx)?;
        lanes::find_uniform(&mut cx)?;
        Ok(cx)
    }

    fn find_readers(&mut self) {
        let ir = self.p.ir;
        for (b, block) in ir.blocks().iter().enumerate() {
            let id = BlockId(u32::try_from(b).unwrap_or(u32::MAX));
            for phi in &block.phis {
                for a in ir.args(phi) {
                    self.readers
                        .entry(a.value)
                        .or_default()
                        .push(Reader::Phi(phi.value));
                }
            }
            for (i, op) in block.ops.iter().enumerate() {
                let at = OpRef {
                    block: id,
                    op: u32::try_from(i).unwrap_or(u32::MAX),
                };
                for u in ir.reads(op).iter().chain(ir.keeps(op)) {
                    self.readers
                        .entry(u.value)
                        .or_default()
                        .push(Reader::Op(at));
                }
            }
            if let crate::ir::Terminator::Branch { cond, .. } = block.terminator {
                for v in cond {
                    self.readers.entry(v).or_default().push(Reader::Branch(id));
                }
            }
        }
    }

    /// The instruction of `op`.
    pub fn inst(&self, op: &Op) -> Result<&'a Instruction, Refusal> {
        let program: &'a Program = self.p.program;
        usize::try_from(op.inst)
            .ok()
            .and_then(|i| program.instructions().get(i))
            .ok_or(Refusal::Inconsistent("op without instruction"))
    }

    /// The op at `at`.
    pub fn op_at(&self, at: OpRef) -> Result<&'a Op, Refusal> {
        let ir: &'a Ir = self.p.ir;
        ir.op(at).ok_or(Refusal::Inconsistent("missing op"))
    }

    /// The register of value `v`.
    pub fn reg(&self, v: ValueId) -> Result<Reg, Refusal> {
        self.p
            .ir
            .value(v)
            .map(|i| i.reg)
            .ok_or(Refusal::Inconsistent("unknown value"))
    }

    /// Whether `v` is a derived lane mask (no data form).
    pub fn is_mask(&self, v: ValueId) -> bool {
        self.masks.contains_key(&v)
    }

    /// The name of value `v` as data; records the read.
    pub fn val(&mut self, v: ValueId) -> Result<String, Refusal> {
        if self.is_mask(v) {
            return Err(Refusal::Form {
                op: self.cur_name(),
                what: "reads a lane mask as a value",
            });
        }
        let slot = self
            .read
            .get_mut(v.index())
            .ok_or(Refusal::Inconsistent("unknown value"))?;
        *slot = true;
        Ok(format!("x{}", v.0))
    }

    /// The opcode of the op being lowered.
    pub fn cur_name(&self) -> &'static str {
        self.p
            .ir
            .op(self.cur)
            .and_then(|op| {
                self.p
                    .program
                    .instructions()
                    .get(usize::try_from(op.inst).ok()?)
            })
            .map_or("an op", Instruction::name)
    }

    /// Records that `v` is assigned, and returns its name.
    pub fn name_def(&mut self, v: ValueId) -> Result<String, Refusal> {
        let slot = self
            .assigned
            .get_mut(v.index())
            .ok_or(Refusal::Inconsistent("unknown value"))?;
        *slot = true;
        Ok(format!("x{}", v.0))
    }

    /// Dword `dword` of operand `o` of `op` as a `uint` expression; a
    /// derived mask reads as a ballot where the op is a lane op that may.
    pub fn operand(&mut self, op: &Op, o: Operand, dword: u8) -> Result<String, Refusal> {
        if let Some(reg) = op_reg(o, dword) {
            let v = self.p.ir.read(op, reg).ok_or(Refusal::Form {
                op: self.cur_name(),
                what: "an operand the op does not read",
            })?;
            if self.is_mask(v) {
                return lanes::ballot(self, v);
            }
            return self.val(v);
        }
        Ok(match o {
            Operand::Named { .. } | Operand::Float(_) | Operand::Literal(_)
                if dword != 0 || matches!(o, Operand::Named { .. }) =>
            {
                "0u".into()
            }
            Operand::Int(n) => {
                let w = i32::from(n).cast_unsigned();
                if dword == 0 {
                    hex(w)
                } else {
                    hex(if n < 0 { u32::MAX } else { 0 })
                }
            }
            Operand::Float(f) => hex(f.value().to_bits()),
            Operand::Literal(l) => hex(l),
            Operand::Special(SpecialSource::Scc) => match self.p.ir.read(op, Reg::SCC) {
                Some(v) => self.val(v)?,
                None => "0u".into(),
            },
            _ => {
                return Err(Refusal::Form {
                    op: "an operand",
                    what: "a special source",
                });
            }
        })
    }

    /// The value `op` writes to dword `dword` of operand `o`.
    pub fn dst(&self, op: &Op, o: Operand, dword: u8) -> Result<Option<ValueId>, Refusal> {
        match op_reg(o, dword) {
            Some(r) => Ok(self.p.ir.write(op, r)),
            None if matches!(o, Operand::Named { .. }) => Ok(None),
            None => Err(Refusal::Form {
                op: self.cur_name(),
                what: "a destination that is not a register",
            }),
        }
    }

    /// The constant a value holds, where a move of a constant defines it.
    pub fn constant_of(&self, v: ValueId) -> Option<u32> {
        let mut known: HashMap<ValueId, u32> = HashMap::new();
        let mut stack = vec![v];
        for _ in 0..MAX_FOLD_STEPS {
            let Some(&top) = stack.last() else {
                break;
            };
            if known.contains_key(&top) {
                stack.pop();
                continue;
            }
            let (name, inputs) = self.fold_inputs(top)?;
            let missing: Vec<ValueId> = inputs
                .iter()
                .filter_map(|i| match i {
                    Err(v) if !known.contains_key(v) => Some(*v),
                    _ => None,
                })
                .collect();
            if missing.is_empty() {
                let vals: Vec<u32> = inputs
                    .iter()
                    .map(|i| match i {
                        Ok(c) => *c,
                        Err(v) => known.get(v).copied().unwrap_or(0),
                    })
                    .collect();
                known.insert(top, fold(name, &vals)?);
                stack.pop();
            } else {
                stack.extend(missing);
            }
        }
        known.get(&v).copied()
    }

    /// The op defining `v`, if it is one [`fold`] evaluates, and its
    /// sources: constants, or values to evaluate first.
    fn fold_inputs(&self, v: ValueId) -> Option<(&'static str, Vec<Result<u32, ValueId>>)> {
        let ir = self.p.ir;
        let Some(Def::Op(at)) = ir.value(v).map(|i| i.def) else {
            return None;
        };
        let op = ir.op(at)?;
        let inst = self
            .p
            .program
            .instructions()
            .get(usize::try_from(op.inst).ok()?)?;
        let name = inst.name();
        let srcs: Vec<Operand> = match inst.fields {
            crate::isa::Fields::Sopk(k) if name == "s_movk_i32" => {
                return Some((
                    name,
                    vec![Ok(i32::from(k.imm.cast_signed()).cast_unsigned())],
                ));
            }
            crate::isa::Fields::Valu(x) if x.ext.is_none() && name == "v_mov_b32" => {
                x.src.iter().flatten().copied().collect()
            }
            crate::isa::Fields::Salu(x) => x.src.iter().flatten().copied().collect(),
            _ => return None,
        };
        let inputs = srcs
            .iter()
            .map(|o| match *o {
                Operand::Literal(l) => Some(Ok(l)),
                Operand::Int(n) => Some(Ok(i32::from(n).cast_unsigned())),
                Operand::Float(f) => Some(Ok(f.value().to_bits())),
                o => op_reg(o, 0).and_then(|r| ir.read(op, r)).map(Err),
            })
            .collect::<Option<Vec<_>>>()?;
        Some((name, inputs))
    }

    /// The readers of `v`.
    pub fn readers_of(&self, v: ValueId) -> &[Reader] {
        self.readers.get(&v).map_or(&[], Vec::as_slice)
    }

    /// Whether some op that is lowered, a phi or a branch reads `v`.
    pub fn is_read(&self, v: ValueId) -> bool {
        self.readers_of(v)
            .iter()
            .any(|r| !matches!(r, Reader::Op(at) if self.dead.contains(at)))
    }

    /// The reach of the block being lowered.
    pub fn reach(&self) -> Bool {
        self.p
            .structured
            .blocks()
            .get(self.block.index())
            .map_or(Bool::FALSE, |b| b.reach)
    }

    /// Every value read as data has a form; else the program is refused.
    fn check_forms(&self) -> Result<(), Refusal> {
        for (i, (&r, &a)) in self.read.iter().zip(&self.assigned).enumerate() {
            if r && !a {
                let v = ValueId(u32::try_from(i).unwrap_or(u32::MAX));
                return Err(match self.p.ir.value(v).map(|x| (x.reg, x.def)) {
                    Some((reg, Def::Entry)) => Refusal::Entry(reg),
                    _ => Refusal::Inconsistent("a value read before it has a form"),
                });
            }
        }
        Ok(())
    }

    /// The group-shared memory the program declares fits the host's
    /// 32 KiB: the console's LDS and the wave exchange together.
    fn check_group_shared(&self) -> Result<(), Refusal> {
        const HOST_BYTES: u32 = 32 << 10;
        let lds = if self.lds_used {
            self.st.lds_dwords.max(1)
        } else {
            0
        };
        let share = if self.wave_share {
            66 * lanes::console_waves(self)
        } else {
            0
        };
        let bars = barrier::shared_dwords(self);
        if (lds + share + bars).saturating_mul(4) > HOST_BYTES {
            return Err(Refusal::Form {
                op: "group-shared memory",
                what: "more than the host's 32 KiB with the wave exchange",
            });
        }
        Ok(())
    }

    fn declarations(&self) -> Vec<String> {
        let mut lines = Vec::new();
        let mut line = String::new();
        for (i, &a) in self.assigned.iter().enumerate() {
            if !a {
                continue;
            }
            if line.is_empty() {
                line.push_str("uint ");
            } else {
                line.push_str(", ");
            }
            let _ = write!(line, "x{i} = 0u");
            if line.len() > 100 {
                line.push(';');
                lines.push(std::mem::take(&mut line));
            }
        }
        if !line.is_empty() {
            line.push(';');
            lines.push(line);
        }
        let mut addr_vars = self.addr_vars.clone();
        addr_vars.sort_unstable();
        addr_vars.dedup();
        for d in &addr_vars {
            lines.push(format!("uint d{d} = 0u;"));
        }
        for (i, &s) in self.stored.iter().enumerate() {
            if s {
                lines.push(format!("bool a{i} = false;"));
            }
        }
        for i in 0..self.arm_vars {
            lines.push(format!("bool c{i} = false;"));
        }
        for b in &self.flag_vars {
            lines.push(format!("bool j{b} = false;"));
        }
        if self.split_shares > 0 {
            lines.push("uint vi_sv = 0u;".into());
            lines.push("bool vi_sg = false;".into());
        }
        lines
    }

    fn assemble(&mut self) -> Result<String, Refusal> {
        let open = stage::entry_open(self)?;
        let mut t = Text::default();
        for l in prelude::lines(self) {
            t.line(&l)?;
        }
        for g in &self.globals {
            t.line(g)?;
        }
        t.line("")?;
        for l in &open {
            t.line(l)?;
        }
        t.open("")?;
        for l in stage::entry_init(self) {
            t.line(&l)?;
        }
        for d in self.declarations() {
            t.line(&d)?;
        }
        let body = self.out.take();
        for l in body.lines() {
            t.line(l)?;
        }
        t.close("}")?;
        Ok(t.take())
    }
}

/// Lowers one op of the current block.
pub(super) fn emit_op(cx: &mut Cx<'_>, at: OpRef, guard: Option<Bool>) -> Result<(), Refusal> {
    let op = cx.op_at(at)?;
    let inst = cx.inst(op)?;
    if cx.dead.contains(&at) {
        return Ok(());
    }
    cx.cur = at;
    cx.guard = guard;
    let out = dispatch(cx, at, op, inst)?;
    for s in &out.pure {
        cx.out.line(s)?;
    }
    let guard = if out.unguarded {
        None
    } else {
        guard.filter(|&g| g != Bool::TRUE)
    };
    let cond = match (guard, &out.enable) {
        (Some(g), Some(e)) => Some(format!("({}) && ({e})", bools::expr(cx, g)?)),
        (Some(g), None) => Some(bools::expr(cx, g)?),
        (None, Some(e)) => Some(e.clone()),
        (None, None) => None,
    };
    let (vector, scalar): (Vec<_>, Vec<_>) = out
        .defs
        .iter()
        .partition(|(v, _)| cx.reg(*v).is_ok_and(|r| r.file() == RegFile::Vector));
    match cond {
        Some(cond) if !(out.effects.is_empty() && vector.is_empty()) => {
            cx.out.open(&format!("if ({cond}) {{"))?;
            write_effects(cx, &out.effects, &vector)?;
            cx.out.reopen("} else {")?;
            keep(
                cx,
                op,
                vector
                    .iter()
                    .map(|(v, _)| *v)
                    .chain(out.effect_defs.iter().copied()),
            )?;
            cx.out.close("}")?;
        }
        _ => write_effects(cx, &out.effects, &vector)?,
    }
    for v in &out.effect_defs {
        cx.name_def(*v)?;
    }
    for (v, e) in scalar {
        let name = cx.name_def(*v)?;
        cx.out.line(&format!("{name} = {e};"))?;
    }
    Ok(())
}

/// The ops with no effect whose results nothing reads but such ops: a
/// mask copied into a register that only a dead EXEC write reads has no
/// lowering to find. A result an atom names (a compare's lane, an
/// `s_wqm`'s quads, a value a lane condition tests) keeps its op. A
/// worklist from the ops nothing reads, back through what each reads;
/// each op enters it at most once.
fn find_dead(cx: &mut Cx<'_>) -> Result<(), Refusal> {
    let named = atom_values(cx);
    let ir = cx.p.ir;
    let mut dead = HashSet::new();
    let mut work: Vec<OpRef> = Vec::new();
    for (b, block) in ir.blocks().iter().enumerate() {
        for i in 0..block.ops.len() {
            let at = OpRef {
                block: BlockId(u32::try_from(b).map_err(|_| Refusal::TooLarge)?),
                op: u32::try_from(i).map_err(|_| Refusal::TooLarge)?,
            };
            if unread(cx, &named, &dead, at) {
                work.push(at);
            }
        }
    }
    let bound = work.len() + ir.values().len() + 1;
    for _ in 0..bound {
        let Some(at) = work.pop() else {
            break;
        };
        if !dead.insert(at) {
            continue;
        }
        let op = cx.op_at(at)?;
        for u in ir.reads(op).iter().chain(ir.keeps(op)) {
            if let Some(Def::Op(d)) = ir.value(u.value).map(|i| i.def)
                && !dead.contains(&d)
                && unread(cx, &named, &dead, d)
            {
                work.push(d);
            }
        }
    }
    cx.dead = dead;
    Ok(())
}

/// Whether the op at `at` has no effect, no result an atom names, and no
/// reader but the ops in `dead`.
fn unread(cx: &Cx<'_>, named: &HashSet<ValueId>, dead: &HashSet<OpRef>, at: OpRef) -> bool {
    let Ok(op) = cx.op_at(at) else {
        return false;
    };
    let pure = matches!(
        op.class,
        OpClass::Scalar | OpClass::Vector | OpClass::ScalarMemory
    );
    pure && cx.p.ir.writes(op).iter().all(|w| {
        !named.contains(&w.value)
            && bools::capture_lane(cx, w.value, "").is_none()
            && bools::helper_atom(cx, w.value).is_none()
            && cx
                .readers_of(w.value)
                .iter()
                .all(|r| matches!(r, Reader::Op(r) if dead.contains(r)))
    })
}

/// The values the atoms of the lane conditions read as data.
fn atom_values(cx: &Cx<'_>) -> HashSet<ValueId> {
    cx.bools
        .atoms()
        .iter()
        .filter_map(|a| match *a {
            Atom::Scc(v) | Atom::Zero(v) | Atom::Opaque(v) | Atom::Helper(v) => Some(v),
            Atom::Equal { value, .. } => Some(value),
            _ => None,
        })
        .collect()
}

fn write_effects(
    cx: &mut Cx<'_>,
    effects: &[String],
    defs: &[&(ValueId, String)],
) -> Result<(), Refusal> {
    for e in effects {
        cx.out.line(e)?;
    }
    for (v, e) in defs {
        let name = cx.name_def(*v)?;
        cx.out.line(&format!("{name} = {e};"))?;
    }
    Ok(())
}

/// Lanes outside the guard keep each written VGPR's previous value.
fn keep(cx: &mut Cx<'_>, op: &Op, values: impl Iterator<Item = ValueId>) -> Result<(), Refusal> {
    let keeps = cx.p.ir.keeps(op);
    for v in values {
        let reg = cx.reg(v)?;
        let old = keeps
            .iter()
            .find(|u| u.reg == reg)
            .map(|u| u.value)
            .ok_or(Refusal::Inconsistent("a guarded write keeps nothing"))?;
        let old = cx.val(old)?;
        let name = cx.name_def(v)?;
        cx.out.line(&format!("{name} = {old};"))?;
    }
    Ok(())
}

fn dispatch(cx: &mut Cx<'_>, at: OpRef, op: &Op, inst: &Instruction) -> Result<OpOut, Refusal> {
    match op.class {
        OpClass::Scalar => salu::lower(cx, at, op, inst),
        OpClass::ScalarMemory => memory::smem(cx, at, op, inst),
        OpClass::Vector => valu::lower(cx, at, op, inst),
        OpClass::VectorMemory => match inst.encoding {
            Encoding::Mimg => image::lower(cx, at, op, inst),
            Encoding::Mubuf | Encoding::Mtbuf => memory::buffer(cx, at, op, inst),
            _ => memory::flat(cx, at, op, inst),
        },
        OpClass::Lds => match inst.name() {
            "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32" => {
                lanes::ds_lanes(cx, at, op, inst)
            }
            _ => memory::lds(cx, at, op, inst),
        },
        OpClass::Interp => stage::interp(cx, op, inst),
        OpClass::Export => stage::export(cx, op, inst),
        OpClass::IndirectJump => Err(Refusal::Opcode(inst.name())),
        OpClass::FetchCall | OpClass::State => Ok(OpOut::default()),
        OpClass::Barrier => barrier::lower(cx),
        OpClass::Message => stage::message(cx, op, inst),
    }
}
