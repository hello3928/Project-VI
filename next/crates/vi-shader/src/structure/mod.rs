//! Control-flow structuring: the program as one lane runs it, with EXEC
//! made explicit.
//!
//! Lane masks (EXEC, compare and carry results, the SGPRs they are saved
//! in) become per-lane booleans ([`Bool`], over [`Atom`]s): each mask
//! operation is bitwise, so every lane computes its own bit. A branch on a
//! wave-wide test of a mask (`s_cbranch_execz`, `vccz`, SCC of a mask
//! operation) becomes a branch on the lane's own bit where that is exact:
//! for EXEC tests, and where every active lane would decide alike. Where
//! it is not, the branch stays wave-wide ([`BranchKind::WaveAny`]), which
//! depends on the wave's lanes. A mask that can hold lanes not running
//! (outside EXEC, or elsewhere) decides a wave-wide test the host cannot
//! make: such a branch goes by the lane's own bit only where the path the
//! wave takes drops the running lanes whose bit is clear from EXEC first,
//! and is refused otherwise. A vector op keeps a guard (its EXEC) only
//! where a lane can reach it with its EXEC bit clear ([`LaneBlock::guards`]).
//!
//! Masks merged at a loop header are taken to be what enters the loop,
//! and checked on every back edge; one that changes becomes an atom of its
//! own ([`Atom::LoopPhi`]), and the analysis runs again, unless no derived
//! mask enters or comes back (a loop counter that starts at 0), which is
//! data. A phi that merges a derived mask with data is a mask of lane
//! bits until a refusal needs it as the register the wave holds; the
//! analysis then runs again with it as data, as for a mask joined where
//! lanes from different paths meet (below). Waterfall loops
//! (`v_readfirstlane_b32` and a compare with each lane's own value) are
//! recognised ([`Waterfall`]). Operations whose result depends on how lanes
//! are laid out in a wave (ballots, lane reads, DPP and permutes, LDS) are
//! listed ([`LaneOp`]) so the HLSL stage can pick a lowering for 32-lane
//! hosts.
//!
//! Where lanes that took different paths meet, the wave holds what the
//! path it ran last left in its scalars, which a lane that came another
//! way may see differently; after a loop that lanes leave at different
//! iterations, the wave holds its last iteration's. Such stale values are
//! followed to their reads, and refused ([`StructureError`], naming the
//! [`StaleRead`]) only where a lane would read a value its wave does not
//! hold. A loop's scalar that is the same in every iteration is exact;
//! any other is handed on as the copy of a lane that ran its block when
//! the wave last did ([`LoopExit`]): one that left last, where the block
//! runs in every iteration a lane leaves from, else one with the latest
//! record of when it ran the block. A scalar merged where lanes
//! meet and read where a lane's copy differs becomes, in every lane, the
//! wave's: the copy of a lane that came by the last path the wave ran
//! ([`JoinCopy`]); so does a mask other than EXEC joined there, taken as
//! data (each path's value a ballot where it is a lane mask), with the
//! analysis run again. Irreducible control flow is refused too.
//!
//! A pixel's discard (the live mask narrowed, then an exit when no lane is
//! left) keeps its lanes running, to be discarded by the host at that
//! point ([`Discard`]), since on the console they stay in the wave as
//! helpers.
//!
//! The analysis assumes what compiled code does: a region skipped when no
//! lane is active does not turn on lanes that were off when it was
//! entered.

mod analysis;
mod bools;
mod compare;
mod discard;
mod lanes;
mod loops;
mod masks;
mod stale;

#[cfg(test)]
mod tests;

pub use bools::{Atom, Bool, Bools, MAX_NODES, Node, Order, TooComplex};

use crate::cfg::{BlockId, Cfg};
use crate::ir::{Ir, OpRef, Reg, ValueId};
use crate::isa::Program;

/// Rounds of the analysis before loop masks must have settled.
pub const MAX_ROUNDS: usize = 64;

/// How a lane decides a branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchKind {
    /// On a value that is the same in every lane.
    Uniform,
    /// On the lane's own bit: lanes may go different ways.
    Lane,
    /// On whether some lane of the wave has its bit set in `mask`: the
    /// condition (an [`Atom::WaveAny`]) is the same in every lane but needs
    /// the wave's other lanes, so it depends on the host's wave size.
    WaveAny {
        /// The mask tested.
        mask: Bool,
    },
}

/// How a lane leaves a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneExit {
    /// To one block.
    Goto(BlockId),
    /// To `taken` where `when` holds, else to `not_taken`.
    Branch {
        /// The lane's condition.
        when: Bool,
        /// How it is decided.
        kind: BranchKind,
        /// The target.
        taken: BlockId,
        /// The fall-through.
        not_taken: BlockId,
    },
    /// The program ends.
    Stop,
}

/// A block as one lane runs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneBlock {
    /// What holds in every lane that enters the block (over forward edges:
    /// a loop header's is what holds when lanes enter the loop). The
    /// entry's is what every lane knows: a value equals at most one of the
    /// constants it is compared with.
    pub reach: Bool,
    /// How a lane leaves it.
    pub exit: LaneExit,
    /// Per op: the condition, beyond reaching the block, under which a
    /// lane runs a vector op (its EXEC); `None` when reaching it is enough.
    /// Always `None` for scalar ops.
    pub guards: Vec<Option<Bool>>,
}

/// What makes an op depend on how lanes are laid out in a wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LaneOpKind {
    /// Reads a lane mask as data (`v_mov_b32 v0, s0` of a mask,
    /// `s_bcnt1_i32_b64`...): every lane's bit at its position.
    Ballot,
    /// Reads whether a mask is zero as data (SCC of a mask operation, a
    /// compare of a mask with 0).
    WaveTest,
    /// `v_readfirstlane_b32`: the first active lane's value.
    ReadFirstLane,
    /// `v_readlane_b32`: a given lane's value.
    ReadLane,
    /// `v_writelane_b32`: writes one lane.
    WriteLane,
    /// DPP: reads other lanes of a row or group.
    Dpp,
    /// `v_permlane16`, `ds_swizzle`, `ds_(b)permute`: lanes exchange values.
    Permute,
    /// `v_mbcnt`: the lane's index, or bits below it.
    LaneIndex,
    /// `s_wqm`, `s_quadmask`: lanes grouped by quads.
    Quad,
    /// LDS: memory shared by the wave (or the workgroup).
    Lds,
}

/// An op whose result depends on the lane layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneOp {
    /// The op.
    pub at: OpRef,
    /// Why.
    pub kind: LaneOpKind,
}

/// A natural loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopInfo {
    /// Its header.
    pub header: BlockId,
    /// Its blocks, sorted, the header included.
    pub blocks: Vec<BlockId>,
    /// Lanes may leave it at different iterations.
    pub divergent_exit: bool,
}

/// A waterfall loop: each pass reads the first active lane's value with
/// `v_readfirstlane_b32`, compares it with every lane's own (`v_cmp_eq`)
/// and runs the body for the lanes that match. The compares hold in every
/// lane that reads its own value, so the HLSL stage can run one pass with
/// a per-lane (non-uniform) value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Waterfall {
    /// The loop's header.
    pub header: BlockId,
    /// The `v_readfirstlane_b32` ops.
    pub reads: Vec<OpRef>,
    /// The compares of their results with the values they read.
    pub compares: Vec<OpRef>,
}

/// A scalar that a loop lanes leave at different iterations hands on:
/// code after the loop (ops, branches, and phis on edges that leave it)
/// reads what the wave computed the last time it ran the value's block,
/// which is the copy of `value` of a lane that ran it then, of the lanes
/// that entered the loop together. Like [`BranchKind::WaveAny`], it
/// depends on the wave's lanes. Inside the loop each lane reads its own
/// copy.
///
/// Where the block runs in every iteration a lane leaves from, directly
/// in the loop, that is a lane that left last (`at` is `None`). Otherwise
/// each lane records when it runs the block (`at`): its iteration of each
/// loop from this one in to the block, a waterfall loop's counted by the
/// first lane of the lanes it runs with ([`Waterfall`], whose single pass
/// on the host runs every group at once), and the copy is of a lane with
/// the latest record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopExit {
    /// The loop's header.
    pub header: BlockId,
    /// The value.
    pub value: ValueId,
    /// The value's block, where the lanes record when they run it.
    pub at: Option<BlockId>,
}

/// A scalar merged where lanes that took different paths meet, which a
/// read sees differently from the wave in some lane: there every lane
/// takes the wave's value, which is the copy of a lane that came by the
/// last of the edges the wave ran (the latest in reverse post-order that
/// some lane takes). Like [`LoopExit`], it depends on the wave's lanes:
/// the lanes that meet at the block read it together, on entry.
///
/// Where some edges into the join leave a loop (`leaves`, every edge out
/// of which enters the join), the wave runs them when it ends the loop:
/// after the edges from before the loop and before those from after it,
/// and among its own in the order of the iteration they are taken in,
/// then of reverse post-order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JoinCopy {
    /// The join.
    pub block: BlockId,
    /// The phi's value.
    pub value: ValueId,
    /// The header of the loop some edges into the join leave.
    pub leaves: Option<BlockId>,
}

/// A pixel's discard: the lanes the op takes out of the live mask, which
/// here run on (as helpers of their quad, on the host) and are discarded
/// at this op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Discard {
    /// The `s_andn2` that updates the live mask.
    pub at: OpRef,
    /// The lanes discarded there.
    pub lanes: Bool,
}

/// What reads a value the wave holds differently from some lane (one
/// merged where lanes from different paths meet, or left by a loop at
/// different iterations), in a lane where it differs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StaleRead {
    /// A vector op, in a lane that runs it.
    Vector,
    /// A vector op, as its EXEC.
    Exec,
    /// A branch, in a lane that decides it.
    Branch,
    /// A discard, a scalar memory write, a message or a state change.
    Effect,
    /// Code after a loop, which reads the copy of a lane that left last:
    /// that copy can itself differ from the wave's.
    Exit,
    /// A join that takes the wave's copy, which can itself differ.
    Copy,
}

impl std::fmt::Display for StaleRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            StaleRead::Vector => "a vector op reads it where it differs",
            StaleRead::Exec => "a vector op runs under it where it differs",
            StaleRead::Branch => "a branch decides on it where it differs",
            StaleRead::Effect => "an op with an effect reads it where it differs",
            StaleRead::Exit => "the copy code after the loop reads can differ",
            StaleRead::Copy => "the wave's copy a join takes can differ",
        })
    }
}

/// Why a program cannot be structured.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StructureError {
    /// A loop has more than one entry.
    #[error("irreducible control flow into block {0:?}")]
    Irreducible(BlockId),
    /// The per-lane booleans grew past their limits.
    #[error("lane masks too complex")]
    TooComplex,
    /// Loop masks did not settle within [`MAX_ROUNDS`] rounds.
    #[error("loop masks did not settle")]
    NoConvergence,
    /// A mask merged where lanes that took different paths meet, which a
    /// lane sees differently from its wave, is read where that matters.
    #[error("a mask joined at block {block:?} differs between the paths lanes take; {read}")]
    DivergentMaskJoin {
        /// The join.
        block: BlockId,
        /// What reads it.
        read: StaleRead,
    },
    /// A scalar value merged where lanes that took different paths meet,
    /// read where the paths' values differ.
    #[error("scalar {reg} joined at block {block:?} differs between the paths lanes take; {read}")]
    DivergentScalarJoin {
        /// The join.
        block: BlockId,
        /// The register.
        reg: Reg,
        /// What reads it.
        read: StaleRead,
    },
    /// A scalar value that can differ between a loop's iterations, read
    /// after lanes leave the loop at different iterations.
    #[error("scalar {reg} from the loop at {header:?} is used after lanes leave it; {read}")]
    TemporalDivergence {
        /// The loop's header.
        header: BlockId,
        /// The register.
        reg: Reg,
        /// What reads it.
        read: StaleRead,
    },
    /// A branch on whether a mask has a lane set, where lanes not running
    /// can hold its lanes, and the path the wave then takes keeps running
    /// lanes whose own bit is clear in EXEC.
    #[error("a mask test at block {0:?} counts lanes not running, and its path keeps others")]
    MaskTestOutside(BlockId),
    /// The IR and its graph disagree; a bug.
    #[error("the IR does not match its graph")]
    Inconsistent,
}

impl From<TooComplex> for StructureError {
    fn from(_: TooComplex) -> Self {
        StructureError::TooComplex
    }
}

/// A program as one lane runs it.
#[derive(Debug, Clone)]
pub struct Structured {
    bools: Bools,
    blocks: Vec<LaneBlock>,
    /// Lane masks by their low dword: (low, high, bits), sorted.
    masks: Vec<(ValueId, ValueId, Bool)>,
    lane_ops: Vec<LaneOp>,
    loops: Vec<LoopInfo>,
    waterfalls: Vec<Waterfall>,
    discards: Vec<Discard>,
    loop_exits: Vec<LoopExit>,
    join_copies: Vec<JoinCopy>,
    rounds: usize,
}

impl Structured {
    /// Structures `ir`, the SSA form of `program` over `cfg`: with the
    /// diagrams' newest atoms nearest the root, and again with the oldest
    /// where that grows past the limits ([`Order`]).
    ///
    /// # Errors
    ///
    /// [`StructureError`] for what cannot be structured.
    pub fn build(program: &Program, cfg: &Cfg, ir: &Ir) -> Result<Structured, StructureError> {
        match analysis::run(program, cfg, ir, Order::NewestFirst) {
            Err(StructureError::TooComplex) => analysis::run(program, cfg, ir, Order::OldestFirst),
            r => r,
        }
    }

    /// The per-lane booleans every [`Bool`] here is a node of.
    #[must_use]
    pub fn bools(&self) -> &Bools {
        &self.bools
    }

    /// Moves the per-lane booleans out (for a stage that extends them),
    /// leaving only the constants: [`Structured::bools`] is then empty.
    pub fn take_bools(&mut self) -> Bools {
        std::mem::take(&mut self.bools)
    }

    /// The blocks, indexed like the IR's; unreachable blocks are `Stop`.
    #[must_use]
    pub fn blocks(&self) -> &[LaneBlock] {
        &self.blocks
    }

    /// The lane's bit of the mask whose low dword is `lo`, if the program
    /// uses that value as a mask derived from EXEC or a compare.
    #[must_use]
    pub fn mask(&self, lo: ValueId) -> Option<Bool> {
        let i = self.masks.partition_point(|m| m.0 < lo);
        self.masks.get(i).filter(|m| m.0 == lo).map(|m| m.2)
    }

    /// Every lane mask: low dword, high dword, the lane's bit.
    #[must_use]
    pub fn masks(&self) -> &[(ValueId, ValueId, Bool)] {
        &self.masks
    }

    /// Ops that depend on the lane layout, in block and op order.
    #[must_use]
    pub fn lane_ops(&self) -> &[LaneOp] {
        &self.lane_ops
    }

    /// The natural loops, by header.
    #[must_use]
    pub fn loops(&self) -> &[LoopInfo] {
        &self.loops
    }

    /// The waterfall loops.
    #[must_use]
    pub fn waterfalls(&self) -> &[Waterfall] {
        &self.waterfalls
    }

    /// The discards, in op order.
    #[must_use]
    pub fn discards(&self) -> &[Discard] {
        &self.discards
    }

    /// The scalars loops hand on from the wave's last iteration, by
    /// header and value.
    #[must_use]
    pub fn loop_exits(&self) -> &[LoopExit] {
        &self.loop_exits
    }

    /// The scalars every lane takes from the wave where lanes meet, by
    /// block and value.
    #[must_use]
    pub fn join_copies(&self) -> &[JoinCopy] {
        &self.join_copies
    }

    /// Rounds the analysis took (one more for each loop mask that changes).
    #[must_use]
    pub fn rounds(&self) -> usize {
        self.rounds
    }
}
