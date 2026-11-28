//! The control-flow graph of a decoded program: basic blocks, their edges,
//! reverse post-order and immediate dominators.
//!
//! A block starts at offset 0, at every branch target and after every
//! instruction that does not simply fall through; it ends at a branch, a
//! jump, the end of the program, or before the next block's start. Indirect
//! jumps that are not resolvable far jumps end their block with no
//! successor. Walks use explicit stacks, and the dominator iteration has a
//! bound, since the program is untrusted input.

use crate::isa::{Flow, Program};

/// The most blocks a program may have.
pub const MAX_BLOCKS: usize = 1 << 16;

/// A block's index in [`Cfg::blocks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

impl BlockId {
    /// The index as a `usize`.
    #[must_use]
    pub fn index(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// How a block ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    /// It falls through into the next block.
    Fall,
    /// An unconditional jump (or a resolved far jump).
    Jump,
    /// A conditional branch: successor 0 is taken, 1 falls through.
    Branch,
    /// The program ends here, or jumps somewhere unknown.
    Stop,
}

/// A basic block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// The first instruction's index in [`Program::instructions`].
    pub start: usize,
    /// One past the last instruction's index.
    pub end: usize,
    /// How the block ends.
    pub exit: Exit,
    /// Successors: for [`Exit::Branch`], the taken target first.
    pub succs: Vec<BlockId>,
    /// Predecessors, in block order.
    pub preds: Vec<BlockId>,
}

/// Why a graph cannot be built.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CfgError {
    /// The program has more than [`MAX_BLOCKS`] blocks.
    #[error("{blocks} blocks, more than the limit of {MAX_BLOCKS}")]
    TooManyBlocks {
        /// Blocks found.
        blocks: usize,
    },
    /// A branch targets an offset where no instruction starts.
    #[error("a branch targets {target:#x}, where no instruction starts")]
    NoInstructionAt {
        /// The target byte offset.
        target: u32,
    },
    /// The program has no instructions.
    #[error("the program is empty")]
    Empty,
    /// The dominator iteration did not settle within its bound.
    #[error("dominators did not converge")]
    NoConvergence,
}

/// A program's control-flow graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cfg {
    blocks: Vec<Block>,
    rpo: Vec<BlockId>,
    /// Immediate dominator by block; the entry's is itself.
    idom: Vec<BlockId>,
}

impl Cfg {
    /// Builds the graph of `program`.
    ///
    /// # Errors
    ///
    /// [`CfgError`] if a target has no instruction, or the program has too
    /// many blocks.
    pub fn build(program: &Program) -> Result<Cfg, CfgError> {
        let count = program.instructions().len();
        if count == 0 {
            return Err(CfgError::Empty);
        }
        let leaders = leaders(program)?;
        let mut blocks = split(program, &leaders)?;
        link(program, &leaders, &mut blocks)?;
        let rpo = reverse_post_order(&blocks);
        let idom = dominators(&blocks, &rpo)?;
        Ok(Cfg { blocks, rpo, idom })
    }

    /// The blocks, in address order; block 0 is the entry.
    #[must_use]
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// The block `id`.
    #[must_use]
    pub fn block(&self, id: BlockId) -> Option<&Block> {
        self.blocks.get(id.index())
    }

    /// Reverse post-order of the blocks reachable from the entry.
    #[must_use]
    pub fn reverse_post_order(&self) -> &[BlockId] {
        &self.rpo
    }

    /// The immediate dominator of `id`; the entry's is the entry.
    #[must_use]
    pub fn idom(&self, id: BlockId) -> Option<BlockId> {
        self.idom.get(id.index()).copied()
    }

    /// Whether `a` dominates `b` (every block dominates itself).
    #[must_use]
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let mut at = b;
        // The dominator chain is at most one step per block.
        for _ in 0..=self.blocks.len() {
            if at == a {
                return true;
            }
            match self.idom(at) {
                Some(up) if up != at => at = up,
                _ => return false,
            }
        }
        false
    }
}

/// Per instruction: whether a block starts there.
fn leaders(program: &Program) -> Result<Vec<bool>, CfgError> {
    let count = program.instructions().len();
    let mut lead = vec![false; count];
    lead[0] = true;
    for i in 0..count {
        let target = match program.flow(i) {
            Flow::Next => continue,
            Flow::Stop => None,
            Flow::Jump(t) | Flow::Branch(t) => Some(t),
        };
        if let Some(next) = lead.get_mut(i + 1) {
            *next = true;
        }
        if let Some(t) = target {
            let at = program
                .index_of(t)
                .ok_or(CfgError::NoInstructionAt { target: t })?;
            lead[at] = true;
        }
    }
    Ok(lead)
}

/// The blocks, without edges.
fn split(program: &Program, leaders: &[bool]) -> Result<Vec<Block>, CfgError> {
    let blocks = leaders.iter().filter(|&&l| l).count();
    if blocks > MAX_BLOCKS {
        return Err(CfgError::TooManyBlocks { blocks });
    }
    let mut out: Vec<Block> = Vec::with_capacity(blocks);
    for (i, _) in leaders.iter().enumerate().filter(|(_, l)| **l) {
        if let Some(last) = out.last_mut() {
            last.end = i;
        }
        out.push(Block {
            start: i,
            end: program.instructions().len(),
            exit: Exit::Fall,
            succs: Vec::new(),
            preds: Vec::new(),
        });
    }
    Ok(out)
}

/// Fills in exits, successors and predecessors.
fn link(program: &Program, leaders: &[bool], blocks: &mut [Block]) -> Result<(), CfgError> {
    // Block number of every leader instruction.
    let mut block_of = vec![u32::MAX; leaders.len()];
    for (b, block) in blocks.iter().enumerate() {
        block_of[block.start] = u32::try_from(b).unwrap_or(u32::MAX);
    }
    let id_at = |offset: u32| -> Result<BlockId, CfgError> {
        let at = program
            .index_of(offset)
            .ok_or(CfgError::NoInstructionAt { target: offset })?;
        Ok(BlockId(block_of[at]))
    };
    let count = blocks.len();
    for (b, block) in blocks.iter_mut().enumerate() {
        let last = block.end - 1;
        // Blocks are contiguous: the next block starts where this one ends.
        let fall = (b + 1 < count).then(|| BlockId(u32::try_from(b + 1).unwrap_or(u32::MAX)));
        let (exit, succs) = match program.flow(last) {
            Flow::Next => (Exit::Fall, fall.into_iter().collect()),
            Flow::Stop => (Exit::Stop, Vec::new()),
            Flow::Jump(t) => (Exit::Jump, vec![id_at(t)?]),
            Flow::Branch(t) => (
                Exit::Branch,
                [Some(id_at(t)?), fall].into_iter().flatten().collect(),
            ),
        };
        block.exit = exit;
        block.succs = succs;
    }
    let edges: Vec<(BlockId, BlockId)> = blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            let from = BlockId(u32::try_from(b).unwrap_or(u32::MAX));
            block.succs.iter().map(move |&to| (from, to))
        })
        .collect();
    for (from, to) in edges {
        if let Some(target) = blocks.get_mut(to.index())
            && !target.preds.contains(&from)
        {
            target.preds.push(from);
        }
    }
    Ok(())
}

/// Reverse post-order from the entry, by an explicit depth-first stack.
fn reverse_post_order(blocks: &[Block]) -> Vec<BlockId> {
    let mut seen = vec![false; blocks.len()];
    let mut post = Vec::with_capacity(blocks.len());
    // (block, next successor to visit); at most one entry per block.
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(blocks.len());
    seen[0] = true;
    stack.push((0, 0));
    while let Some(top) = stack.last_mut() {
        let (b, next) = *top;
        if let Some(s) = blocks[b].succs.get(next) {
            top.1 += 1;
            let s = s.index();
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(BlockId(u32::try_from(b).unwrap_or(u32::MAX)));
            stack.pop();
        }
    }
    post.reverse();
    post
}

/// Immediate dominators by the iterative algorithm of Cooper, Harvey and
/// Kennedy ("A Simple, Fast Dominance Algorithm"). Unreachable blocks get
/// the entry.
fn dominators(blocks: &[Block], rpo: &[BlockId]) -> Result<Vec<BlockId>, CfgError> {
    const UNDEFINED: usize = usize::MAX;
    let mut order = vec![UNDEFINED; blocks.len()];
    for (i, b) in rpo.iter().enumerate() {
        order[b.index()] = i;
    }
    let mut idom = vec![UNDEFINED; blocks.len()];
    idom[0] = 0;
    // Each pass settles at least one more block in reverse post-order.
    let max_passes = blocks.len() + 2;
    for _ in 0..max_passes {
        let mut changed = false;
        for b in rpo.iter().skip(1).map(|b| b.index()) {
            let mut new = UNDEFINED;
            for p in blocks[b].preds.iter().map(|p| p.index()) {
                if idom[p] == UNDEFINED {
                    continue;
                }
                new = if new == UNDEFINED {
                    p
                } else {
                    intersect(&idom, &order, p, new)?
                };
            }
            if new != UNDEFINED && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
        if !changed {
            let to_id =
                |d: usize| BlockId(u32::try_from(if d == UNDEFINED { 0 } else { d }).unwrap_or(0));
            return Ok(idom.into_iter().map(to_id).collect());
        }
    }
    Err(CfgError::NoConvergence)
}

/// The nearest common dominator of `a` and `b`.
fn intersect(
    idom: &[usize],
    order: &[usize],
    mut a: usize,
    mut b: usize,
) -> Result<usize, CfgError> {
    // Each step moves one finger up the tree; the tree has at most
    // `idom.len()` levels, so two fingers need at most twice that.
    for _ in 0..2 * idom.len() + 2 {
        if a == b {
            return Ok(a);
        }
        if order[a] > order[b] {
            a = idom[a];
        } else {
            b = idom[b];
        }
    }
    Err(CfgError::NoConvergence)
}

#[cfg(test)]
mod tests;
