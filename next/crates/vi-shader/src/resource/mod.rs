//! Resource tracing: where each descriptor and each scalar memory address
//! comes from, in terms of the root signature.
//!
//! Root parameters arrive in user SGPRs ([`RootParam`]): root constants as
//! themselves, a root descriptor as a 64-bit address, a descriptor table
//! as the 32-bit address of its range, the dynamic-resource heaps as their
//! base addresses. The code loads table and heap descriptors with
//! `s_load_dword*` at a constant offset (a table) or at an index it
//! computes (a heap), builds a buffer descriptor around a root
//! descriptor's address itself, and reads constant tables after its own
//! code through `s_getpc_b64`.
//!
//! Every scalar dword a descriptor operand or address names is traced back
//! through the SSA values to an [`Origin`]: copies, additions of constants
//! and descriptor patching (`s_and_b32` with a constant) are followed,
//! scalar ops of constants only are folded (as compilers build a fixed
//! sampler's words: `s_movk_i32`, `s_bfm_b32`, shifts and masks), phis
//! whose arguments agree are looked through, and anything else ends the
//! trace. The walk uses an explicit stack and one memo entry per value.
//! The result is a typed list: each access's [`Role`] and [`Source`], and
//! each scalar load's [`Base`] and [`Offset`].

#[cfg(test)]
mod tests;

use std::collections::HashMap;

use crate::container::{HwStage, RootKind, RootParam};
use crate::ir::{Def, Ir, Op, OpRef, Reg, RegFile, ValueId};
use crate::isa::shape::{BufferKind, Shape};
use crate::isa::{Fields, Instruction, Operand, Program};

/// Steps one trace may take: a few per value.
const STEPS_PER_VALUE: usize = 4;
/// Links of an address chain followed before it is called [`Base::Other`].
const MAX_CHAIN: usize = 64;

/// An origin's index in [`Resources::origins`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OriginId(pub u32);

impl OriginId {
    fn index(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// The root parameter holding a user-data dword.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamRef {
    /// The parameter's index in the root signature.
    pub slot: u8,
    /// What it is.
    pub kind: RootKind,
    /// The dword within the parameter.
    pub dword: u32,
}

/// Where one scalar dword comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// A user SGPR on entry, and the root parameter it holds, if known.
    UserData {
        /// The SGPR.
        sgpr: u8,
        /// Its root parameter.
        param: Option<ParamRef>,
    },
    /// Another register's value on entry (a system SGPR, a VGPR).
    Entry(Reg),
    /// A constant in the code.
    Constant(u32),
    /// The program's own address (`s_getpc_b64`), low or high dword.
    ProgramCounter {
        /// The high dword.
        high: bool,
    },
    /// `base` plus a constant, modulo 2^32.
    Offset {
        /// What is added to.
        base: OriginId,
        /// The constant.
        add: u32,
    },
    /// The sum of two computed values (an address and an index).
    Sum {
        /// One term.
        a: OriginId,
        /// The other.
        b: OriginId,
    },
    /// `base` with bits set or cleared by a constant (descriptor patching).
    Patched {
        /// The value patched.
        base: OriginId,
        /// The patching op.
        at: OpRef,
    },
    /// Dword `dword` of what the scalar load `load` reads.
    Loaded {
        /// The load.
        load: OpRef,
        /// The dword.
        dword: u8,
    },
    /// One lane's value of a vector register (`v_readfirstlane_b32`,
    /// `v_readlane_b32`): different lanes may need different values.
    FromLane {
        /// The read.
        at: OpRef,
    },
    /// Merged by a phi from different origins.
    Joined {
        /// The phi.
        value: ValueId,
    },
    /// Computed some other way.
    Computed {
        /// The op.
        at: OpRef,
    },
}

/// What a descriptor operand is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Role {
    /// The resource of a buffer access.
    Buffer,
    /// The resource of an image access.
    Image,
    /// The sampler of an image access.
    Sampler,
    /// The buffer of `s_buffer_load_*` and friends.
    ScalarBuffer,
    /// The 64-bit base address of a global access (`saddr`).
    GlobalBase,
}

/// Where a descriptor's dwords come from, summed up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// Consecutive dwords of one scalar load from `first`: a descriptor in
    /// memory (a table or heap entry); `patched` if the code changes bits.
    Loaded {
        /// The load.
        load: OpRef,
        /// Its first dword used.
        first: u8,
        /// Some dword is patched.
        patched: bool,
    },
    /// In consecutive user SGPRs from `sgpr`.
    UserData {
        /// The first SGPR.
        sgpr: u8,
        /// Its root parameter.
        param: Option<ParamRef>,
    },
    /// Constants in the code (an immediate sampler).
    Constant,
    /// Built by the code around an address (a root descriptor's): the
    /// first dword's origin, the rest constants or patches.
    Built {
        /// The address's low dword.
        address: OriginId,
    },
    /// Read from one lane: lanes may need different descriptors.
    PerLane,
    /// Dwords of different origins.
    Mixed,
}

impl Source {
    /// A short name of the kind, for counts.
    #[must_use]
    pub fn kind(&self) -> String {
        match self {
            Source::Loaded { patched: false, .. } => "loaded".into(),
            Source::Loaded { patched: true, .. } => "loaded patched".into(),
            Source::UserData { param, .. } => match param {
                Some(p) => format!("user data {:?}", p.kind),
                None => "user data".into(),
            },
            Source::Constant => "constant".into(),
            Source::Built { .. } => "built".into(),
            Source::PerLane => "per lane".into(),
            Source::Mixed => "mixed".into(),
        }
    }
}

/// A descriptor operand of an access.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceUse {
    /// The access.
    pub at: OpRef,
    /// What the operand is for.
    pub role: Role,
    /// Each dword's origin.
    pub words: Vec<OriginId>,
    /// Their sum.
    pub source: Source,
}

/// What a scalar load's address is relative to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Base {
    /// An address (or buffer) in user data: a root parameter's.
    UserData {
        /// The SGPR of the low dword.
        sgpr: u8,
        /// Its root parameter.
        param: Option<ParamRef>,
    },
    /// The program's own code: a constant table after it.
    Code,
    /// An address or buffer descriptor another scalar load read.
    Loaded {
        /// That load.
        load: OpRef,
    },
    /// Something else.
    Other,
}

impl Base {
    /// A short name of the kind, for counts.
    #[must_use]
    pub fn kind(&self) -> String {
        match self {
            Base::UserData { param: Some(p), .. } => format!("user data {:?}", p.kind),
            Base::UserData { param: None, .. } => "user data".into(),
            Base::Code => "code".into(),
            Base::Loaded { .. } => "loaded".into(),
            Base::Other => "other".into(),
        }
    }
}

/// The byte offset of a scalar load from its base.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Offset {
    /// A constant: a table entry, a constant buffer field.
    Constant(i64),
    /// A constant plus a value the program computes: a heap index.
    Dynamic {
        /// The constant part.
        constant: i64,
        /// The computed part.
        index: OriginId,
    },
}

/// A scalar memory read (`s_load_*`, `s_buffer_load_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScalarLoad {
    /// The load.
    pub at: OpRef,
    /// What its address is relative to.
    pub base: Base,
    /// The offset from it.
    pub offset: Offset,
    /// Dwords read.
    pub dwords: u8,
}

/// Why resources cannot be traced.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResourceError {
    /// A trace took more steps than its bound.
    #[error("resource tracing exceeded its bound")]
    TooLarge,
    /// The IR and the program disagree; a bug.
    #[error("the IR does not match the program")]
    Inconsistent,
}

/// Every descriptor operand and scalar load of a program, traced.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Resources {
    origins: Vec<Origin>,
    uses: Vec<ResourceUse>,
    loads: Vec<ScalarLoad>,
}

impl Resources {
    /// The origins [`OriginId`]s name.
    #[must_use]
    pub fn origins(&self) -> &[Origin] {
        &self.origins
    }

    /// The origin `id`.
    #[must_use]
    pub fn origin(&self, id: OriginId) -> Option<Origin> {
        self.origins.get(id.index()).copied()
    }

    /// Descriptor operands, in op order.
    #[must_use]
    pub fn uses(&self) -> &[ResourceUse] {
        &self.uses
    }

    /// Scalar loads, in op order.
    #[must_use]
    pub fn scalar_loads(&self) -> &[ScalarLoad] {
        &self.loads
    }
}

/// Traces every descriptor operand and scalar load of `ir`, the SSA form
/// of `program`, which runs as `stage` with root parameters `params`.
///
/// # Errors
///
/// [`ResourceError`] if a trace exceeds its bound.
pub fn trace(
    program: &Program,
    ir: &Ir,
    stage: HwStage,
    params: &[RootParam],
) -> Result<Resources, ResourceError> {
    let mut t = Tracer {
        program,
        ir,
        stage,
        params,
        memo: HashMap::new(),
        out: Resources::default(),
    };
    for (b, block) in ir.blocks().iter().enumerate() {
        for (i, op) in block.ops.iter().enumerate() {
            let at = OpRef {
                block: crate::cfg::BlockId(u32::try_from(b).map_err(|_| ResourceError::TooLarge)?),
                op: u32::try_from(i).map_err(|_| ResourceError::TooLarge)?,
            };
            t.op(at, op)?;
        }
    }
    Ok(t.out)
}

struct Tracer<'a> {
    program: &'a Program,
    ir: &'a Ir,
    stage: HwStage,
    params: &'a [RootParam],
    memo: HashMap<ValueId, OriginId>,
    out: Resources,
}

enum Step {
    Done(Origin),
    Need(Vec<ValueId>),
}

impl<'a> Tracer<'a> {
    fn inst(&self, op: &Op) -> Result<&'a Instruction, ResourceError> {
        let program: &'a Program = self.program;
        usize::try_from(op.inst)
            .ok()
            .and_then(|i| program.instructions().get(i))
            .ok_or(ResourceError::Inconsistent)
    }

    fn op(&mut self, at: OpRef, op: &Op) -> Result<(), ResourceError> {
        let inst = self.inst(op)?;
        match inst.fields {
            Fields::Image(i) => {
                self.descriptor(at, op, Role::Image, Some(i.rsrc))?;
                self.descriptor(at, op, Role::Sampler, i.sampler)?;
            }
            Fields::Buffer(b) => {
                if !matches!(inst.op.shape, Shape::Buffer(s) if s.kind == BufferKind::Invalidate) {
                    self.descriptor(at, op, Role::Buffer, Some(b.rsrc))?;
                }
            }
            Fields::Flat(f) => self.descriptor(at, op, Role::GlobalBase, f.saddr)?,
            Fields::Smem(s) => {
                let buffer = s.base.is_some_and(|b| b.count() == 4);
                if buffer {
                    self.descriptor(at, op, Role::ScalarBuffer, s.base)?;
                }
                if let (Some(base), Some(data)) = (s.base, s.data)
                    && inst.name().contains("_load_")
                {
                    self.scalar_load(at, op, base, s.offset, s.soffset, data.count())?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// The values `op` reads in the registers `operand` names.
    fn values(&self, op: &Op, operand: Operand) -> Vec<ValueId> {
        let Some(first) = operand.code().and_then(Reg::scalar_code) else {
            return Vec::new();
        };
        (0..operand.count())
            .filter_map(|i| Reg::from_index(first.index() + usize::from(i)))
            .filter_map(|r| self.ir.read(op, r))
            .collect()
    }

    fn descriptor(
        &mut self,
        at: OpRef,
        op: &Op,
        role: Role,
        operand: Option<Operand>,
    ) -> Result<(), ResourceError> {
        let Some(operand) = operand else {
            return Ok(());
        };
        let mut words = Vec::new();
        for v in self.values(op, operand) {
            words.push(self.origin_of(v)?);
        }
        if words.is_empty() {
            return Ok(());
        }
        let source = self.summary(&words);
        self.out.uses.push(ResourceUse {
            at,
            role,
            words,
            source,
        });
        Ok(())
    }

    fn scalar_load(
        &mut self,
        at: OpRef,
        op: &Op,
        base: Operand,
        offset: i32,
        soffset: Option<Operand>,
        dwords: u8,
    ) -> Result<(), ResourceError> {
        let Some(&lo) = self.values(op, base).first() else {
            return Ok(());
        };
        let lo = self.origin_of(lo)?;
        let (base, mut constant, mut index) = self.resolve(lo);
        constant += i64::from(offset);
        match soffset {
            Some(Operand::Int(n)) => constant += i64::from(n),
            Some(Operand::Literal(n)) => constant += i64::from(n),
            Some(o) => {
                if let Some(&v) = self.values(op, o).first() {
                    let s = self.origin_of(v)?;
                    match self.origin(s) {
                        Some(Origin::Constant(c)) => constant += i64::from(c),
                        _ => index = index.or(Some(s)),
                    }
                }
            }
            None => {}
        }
        let offset = match index {
            Some(index) => Offset::Dynamic { constant, index },
            None => Offset::Constant(constant),
        };
        self.out.loads.push(ScalarLoad {
            at,
            base,
            offset,
            dwords,
        });
        Ok(())
    }

    fn origin(&self, id: OriginId) -> Option<Origin> {
        self.out.origins.get(id.index()).copied()
    }

    /// An address's base, constant offset and computed index.
    fn resolve(&self, mut at: OriginId) -> (Base, i64, Option<OriginId>) {
        let mut constant = 0i64;
        let mut index = None;
        for _ in 0..MAX_CHAIN {
            match self.origin(at) {
                Some(Origin::Offset { base, add }) => {
                    constant += i64::from(i32::from_ne_bytes(add.to_ne_bytes()));
                    at = base;
                }
                Some(Origin::Patched { base, .. }) => at = base,
                Some(Origin::Sum { a, b }) => {
                    let (base_a, ..) = self.resolve_shallow(a);
                    let (next, other) = if base_a == Base::Other {
                        (b, a)
                    } else {
                        (a, b)
                    };
                    index = index.or(Some(other));
                    at = next;
                }
                Some(Origin::UserData { sgpr, param }) => {
                    return (Base::UserData { sgpr, param }, constant, index);
                }
                Some(Origin::ProgramCounter { .. }) => return (Base::Code, constant, index),
                Some(Origin::Loaded { load, .. }) => {
                    return (Base::Loaded { load }, constant, index);
                }
                _ => return (Base::Other, constant, index),
            }
        }
        (Base::Other, constant, index)
    }

    /// The base an origin ends at through offsets and patches only.
    fn resolve_shallow(&self, mut at: OriginId) -> (Base, ()) {
        for _ in 0..MAX_CHAIN {
            match self.origin(at) {
                Some(Origin::Offset { base, .. } | Origin::Patched { base, .. }) => at = base,
                Some(Origin::UserData { sgpr, param }) => {
                    return (Base::UserData { sgpr, param }, ());
                }
                Some(Origin::ProgramCounter { .. }) => return (Base::Code, ()),
                Some(Origin::Loaded { load, .. }) => return (Base::Loaded { load }, ()),
                _ => break,
            }
        }
        (Base::Other, ())
    }

    fn summary(&self, words: &[OriginId]) -> Source {
        let o: Vec<Option<Origin>> = words.iter().map(|&w| self.origin(w)).collect();
        let unpatched = |x: Option<Origin>| match x {
            Some(Origin::Patched { base, .. }) => self.origin(base),
            other => other,
        };
        if let Some(Some(Origin::Loaded { load, dword })) = o.first().map(|&x| unpatched(x)) {
            let consecutive = o.iter().enumerate().all(|(i, &x)| {
                matches!(unpatched(x), Some(Origin::Loaded { load: l, dword: d })
                    if l == load && usize::from(d) == usize::from(dword) + i)
            });
            if consecutive {
                let patched = o.iter().any(|x| matches!(x, Some(Origin::Patched { .. })));
                return Source::Loaded {
                    load,
                    first: dword,
                    patched,
                };
            }
        }
        if let Some(Some(Origin::UserData { sgpr, param })) = o.first() {
            let consecutive = o.iter().enumerate().all(|(i, x)| {
                matches!(x, Some(Origin::UserData { sgpr: s, .. })
                    if usize::from(*s) == usize::from(*sgpr) + i)
            });
            if consecutive {
                return Source::UserData {
                    sgpr: *sgpr,
                    param: *param,
                };
            }
        }
        if o.iter().all(|x| matches!(x, Some(Origin::Constant(_)))) {
            return Source::Constant;
        }
        if o.iter().any(|x| matches!(x, Some(Origin::FromLane { .. }))) {
            return Source::PerLane;
        }
        let rest_fixed = o
            .iter()
            .skip(2)
            .all(|x| matches!(x, Some(Origin::Constant(_) | Origin::Patched { .. })));
        if rest_fixed && let Some(&first) = words.first() {
            let (base, ..) = self.resolve_shallow(first);
            if base != Base::Other {
                return Source::Built { address: first };
            }
        }
        Source::Mixed
    }

    fn push(&mut self, o: Origin) -> Result<OriginId, ResourceError> {
        let id =
            OriginId(u32::try_from(self.out.origins.len()).map_err(|_| ResourceError::TooLarge)?);
        self.out.origins.push(o);
        Ok(id)
    }

    /// The origin of value `v`, by an explicit stack over its definition.
    fn origin_of(&mut self, v: ValueId) -> Result<OriginId, ResourceError> {
        if let Some(&o) = self.memo.get(&v) {
            return Ok(o);
        }
        let mut stack = vec![v];
        let bound = STEPS_PER_VALUE * self.ir.values().len() + 16;
        for _ in 0..bound {
            let Some(&top) = stack.last() else {
                break;
            };
            if self.memo.contains_key(&top) {
                stack.pop();
                continue;
            }
            match self.step(top)? {
                Step::Done(o) => {
                    let id = self.push(o)?;
                    self.memo.insert(top, id);
                    stack.pop();
                }
                Step::Need(list) => {
                    for x in list {
                        if stack.contains(&x) {
                            // A cycle through a loop's phi.
                            let id = self.push(Origin::Joined { value: x })?;
                            self.memo.insert(x, id);
                        } else {
                            stack.push(x);
                        }
                    }
                }
            }
        }
        self.memo.get(&v).copied().ok_or(ResourceError::TooLarge)
    }

    fn param_of(&self, sgpr: u8) -> Option<ParamRef> {
        self.params.iter().find_map(|p| {
            let first = u32::from(self.stage.user_sgpr(p.user_data));
            let n = u32::from(sgpr);
            (first <= n && n < first.saturating_add(p.sgprs)).then(|| ParamRef {
                slot: p.slot,
                kind: p.kind,
                dword: n - first,
            })
        })
    }

    fn step(&self, v: ValueId) -> Result<Step, ResourceError> {
        let info = self.ir.value(v).ok_or(ResourceError::Inconsistent)?;
        match info.def {
            Def::Entry => Ok(Step::Done(match info.reg.sgpr_number() {
                Some(sgpr) => match self.param_of(sgpr) {
                    Some(param) => Origin::UserData {
                        sgpr,
                        param: Some(param),
                    },
                    None => Origin::Entry(info.reg),
                },
                None => Origin::Entry(info.reg),
            })),
            Def::Phi { block, index } => {
                let phi = self
                    .ir
                    .block(block)
                    .and_then(|b| b.phis.get(usize::try_from(index).unwrap_or(usize::MAX)))
                    .ok_or(ResourceError::Inconsistent)?;
                let args: Vec<ValueId> = self.ir.args(phi).iter().map(|u| u.value).collect();
                let need: Vec<ValueId> = args
                    .iter()
                    .copied()
                    .filter(|a| !self.memo.contains_key(a))
                    .collect();
                if !need.is_empty() {
                    return Ok(Step::Need(need));
                }
                let origins: Vec<Option<Origin>> = args
                    .iter()
                    .map(|a| self.memo.get(a).and_then(|&o| self.origin(o)))
                    .collect();
                Ok(Step::Done(match origins.first() {
                    Some(&Some(first)) if origins.iter().all(|&o| o == Some(first)) => first,
                    _ => Origin::Joined { value: v },
                }))
            }
            Def::Op(at) => self.op_step(at, info.reg),
        }
    }

    fn op_step(&self, at: OpRef, reg: Reg) -> Result<Step, ResourceError> {
        let op = self.ir.op(at).ok_or(ResourceError::Inconsistent)?;
        let inst = self.inst(op)?;
        let name = inst.name();
        let dword = |dst: Option<Operand>| -> u8 {
            let first = dst.and_then(|d| d.code()).unwrap_or(0);
            let n = u16::try_from(reg.index())
                .unwrap_or(0)
                .saturating_sub(first);
            u8::try_from(n).unwrap_or(0)
        };
        match inst.fields {
            Fields::Smem(s) if name.contains("_load_") => Ok(Step::Done(Origin::Loaded {
                load: at,
                dword: dword(s.data),
            })),
            Fields::Valu(_) if matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") => {
                Ok(Step::Done(Origin::FromLane { at }))
            }
            Fields::Salu(s) if reg.file() == RegFile::Scalar && s.dst.is_some() => {
                Ok(self.salu_step(at, op, name, s.src, dword(s.dst)))
            }
            Fields::Sopk(k) if name == "s_movk_i32" => {
                let wide = i32::from(i16::from_ne_bytes(k.imm.to_ne_bytes()));
                Ok(Step::Done(Origin::Constant(u32::from_ne_bytes(
                    wide.to_ne_bytes(),
                ))))
            }
            _ => Ok(Step::Done(Origin::Computed { at })),
        }
    }

    /// The source `src` as an origin input: a constant, or a value.
    fn input(&self, op: &Op, src: Option<Operand>, dword: u8) -> Input {
        match src {
            Some(Operand::Int(n)) => {
                let lo = u32::from_ne_bytes(i32::from(n).to_ne_bytes());
                let hi = if n < 0 { u32::MAX } else { 0 };
                Input::Const(if dword == 0 { lo } else { hi })
            }
            Some(Operand::Literal(n)) => Input::Const(if dword == 0 { n } else { 0 }),
            Some(o @ (Operand::Sgpr(_) | Operand::Named { .. } | Operand::Ttmp(_))) => self
                .values(op, o)
                .get(usize::from(dword))
                .copied()
                .map_or(Input::Unknown, Input::Value),
            _ => Input::Unknown,
        }
    }

    fn salu_step(
        &self,
        at: OpRef,
        op: &Op,
        name: &str,
        src: [Option<Operand>; 2],
        dword: u8,
    ) -> Step {
        let a = self.input(op, src[0], 0);
        let b = self.input(op, src[1], 0);
        if let Some(c) = fold(name, a, b) {
            return Step::Done(Origin::Constant(c));
        }
        let kind = match name {
            "s_mov_b32" | "s_mov_b64" => SaluKind::Copy,
            "s_getpc_b64" => return Step::Done(Origin::ProgramCounter { high: dword == 1 }),
            "s_add_u32" | "s_add_i32" => SaluKind::Add,
            "s_sub_u32" | "s_sub_i32" => SaluKind::Sub,
            "s_addc_u32" => SaluKind::AddCarry,
            "s_and_b32" | "s_or_b32" | "s_andn2_b32" | "s_bfe_u32" => SaluKind::Patch,
            _ => return Step::Done(Origin::Computed { at }),
        };
        let a = self.input(op, src[0], if kind == SaluKind::Copy { dword } else { 0 });
        let b = self.input(op, src[1], 0);
        let need: Vec<ValueId> = [a, b]
            .iter()
            .filter_map(|i| match i {
                Input::Value(v) if !self.memo.contains_key(v) => Some(*v),
                _ => None,
            })
            .collect();
        if !need.is_empty() {
            return Step::Need(need);
        }
        Step::Done(self.combine(at, kind, a, b))
    }

    /// The origin of a scalar op of `kind` from its inputs, all traced.
    fn combine(&self, at: OpRef, kind: SaluKind, a: Input, b: Input) -> Origin {
        let id = |i: Input| match i {
            Input::Value(v) => self.memo.get(&v).copied(),
            _ => None,
        };
        let same = |i: Input| id(i).and_then(|o| self.origin(o));
        let computed = Origin::Computed { at };
        match (kind, a, b) {
            (SaluKind::Copy, Input::Const(c), _) => Origin::Constant(c),
            (SaluKind::Copy, Input::Value(_), _) | (SaluKind::AddCarry, _, Input::Const(0)) => {
                same(a).unwrap_or(computed)
            }
            (SaluKind::Add, Input::Value(_), Input::Const(c)) => {
                id(a).map_or(computed, |base| Origin::Offset { base, add: c })
            }
            (SaluKind::Add, Input::Const(c), Input::Value(_)) => {
                id(b).map_or(computed, |base| Origin::Offset { base, add: c })
            }
            (SaluKind::Add, Input::Const(x), Input::Const(y)) => {
                Origin::Constant(x.wrapping_add(y))
            }
            (SaluKind::Add, Input::Value(_), Input::Value(_)) => match (id(a), id(b)) {
                (Some(a), Some(b)) => Origin::Sum { a, b },
                _ => computed,
            },
            (SaluKind::Sub, Input::Value(_), Input::Const(c)) => {
                id(a).map_or(computed, |base| Origin::Offset {
                    base,
                    add: c.wrapping_neg(),
                })
            }
            (SaluKind::Patch, Input::Value(_), Input::Const(_)) => {
                id(a).map_or(computed, |base| Origin::Patched { base, at })
            }
            _ => computed,
        }
    }
}

/// The value of the 32-bit scalar op `name` of constants `a` and `b`
/// (`b` unused by one-source ops); `None` for other ops or inputs.
fn fold(name: &str, a: Input, b: Input) -> Option<u32> {
    let Input::Const(x) = a else {
        return None;
    };
    let y = match b {
        Input::Const(y) => Some(y),
        _ => None,
    };
    match name {
        "s_not_b32" => Some(!x),
        "s_brev_b32" => Some(x.reverse_bits()),
        "s_bfm_b32" => {
            let y = y?;
            Some(1u32.checked_shl(x & 31).map_or(u32::MAX, |m| m - 1) << (y & 31))
        }
        "s_lshl_b32" => Some(x << (y? & 31)),
        "s_lshr_b32" => Some(x >> (y? & 31)),
        "s_or_b32" => Some(x | y?),
        "s_and_b32" => Some(x & y?),
        "s_xor_b32" => Some(x ^ y?),
        "s_andn2_b32" => Some(x & !y?),
        "s_mul_i32" => Some(x.wrapping_mul(y?)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SaluKind {
    Copy,
    Add,
    Sub,
    AddCarry,
    Patch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Input {
    Const(u32),
    Value(ValueId),
    Unknown,
}
