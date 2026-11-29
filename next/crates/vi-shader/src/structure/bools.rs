//! Per-lane booleans as reduced ordered binary decision diagrams: equal
//! functions are equal nodes, so implication is a test for `FALSE`.
//!
//! Variables are [`Atom`]s, ordered by when they are first named
//! ([`Order`]). The analysis names a compare's atom when it reaches the
//! compare, so a lane condition mostly grows by atoms newer than any it
//! tests: with the newest atom nearest the root, adding one to a path's
//! condition is one node, where at the bottom it rebuilds the whole
//! diagram above it (a program of a few thousand blocks then fills the
//! node table with conditions the analysis no longer holds). Code that
//! tests old values late (a dispatch on values compared at entry) does
//! better the other way round, so the analysis runs again with the oldest
//! atom nearest the root where the first order reaches the ceiling. Every
//! operation walks the diagrams with an explicit task stack and a step
//! bound; the node table has a ceiling, past which operations fail with
//! [`TooComplex`] rather than grow. The operation caches evict by clearing
//! when they reach their ceiling.

use std::collections::HashMap;

use crate::cfg::BlockId;
use crate::ir::ValueId;

/// The most nodes one program's diagrams may have.
pub const MAX_NODES: usize = 1 << 22;
/// The most steps one operation may take.
const MAX_STEPS: usize = 1 << 22;
/// Cache entries kept before a cache is cleared.
const MAX_CACHE: usize = 1 << 20;

/// A per-lane boolean: a node of [`Bools`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Bool(u32);

impl Bool {
    /// False in every lane.
    pub const FALSE: Bool = Bool(0);
    /// True in every lane.
    pub const TRUE: Bool = Bool(1);

    fn index(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// What a variable stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    /// The lane's own result of the vector compare (or carry) that writes
    /// the mask whose low dword is this value, before EXEC masks it.
    Lane(ValueId),
    /// The same for a compare of uniform operands: equal in every lane.
    UniformLane(ValueId),
    /// An SCC value from scalar arithmetic or a scalar compare.
    Scc(ValueId),
    /// Whether the mask whose low dword is this value is zero, where the
    /// mask is not derived from EXEC or a compare (a wave-wide value).
    Zero(ValueId),
    /// Some lane of the wave has its bit set in the mask tested by the
    /// branch ending this block.
    WaveAny(BlockId),
    /// The lane's bit of a mask the pass does not see into (loaded,
    /// computed with arithmetic, a constant other than all or none).
    Opaque(ValueId),
    /// A mask merged at a loop header that the loop changes.
    LoopPhi(ValueId),
    /// A mask merged at a loop header, in a lane that does not enter the
    /// loop: what the wave's later iterations leave in its bit is not
    /// followed.
    Unseen(ValueId),
    /// `s_wqm`: the lane is a helper, outside the mask but in a quad with
    /// a lane inside it.
    Helper(ValueId),
    /// `value == constant`, from an equality compare; uniform when the
    /// value is scalar.
    Equal {
        /// The value compared.
        value: ValueId,
        /// The constant.
        constant: u32,
        /// The value is the same in every lane.
        uniform: bool,
    },
}

impl Atom {
    /// Whether the atom is the same in every lane of a wave.
    #[must_use]
    pub fn is_uniform(self) -> bool {
        matches!(
            self,
            Atom::UniformLane(_)
                | Atom::Scc(_)
                | Atom::Zero(_)
                | Atom::WaveAny(_)
                | Atom::Equal { uniform: true, .. }
        )
    }
}

/// A node: `if atom then hi else lo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Node {
    /// The variable's index in [`Bools::atoms`].
    pub var: u32,
    /// The function where the atom is false.
    pub lo: Bool,
    /// The function where the atom is true.
    pub hi: Bool,
}

/// The diagrams grew past [`MAX_NODES`] or an operation past its steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TooComplex;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BinOp {
    And,
    Or,
    Xor,
}

/// A multiply-rotate hash of the small integer keys of the node table
/// and the caches: they are node and variable numbers, never chosen by a
/// party that could make them collide on purpose, and hashing them with
/// the standard library's keyed hash is most of the cost of an operation.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WordHasher(u64);

impl WordHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(Self::K);
    }
}

impl std::hash::Hasher for WordHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.add(u64::from(b));
        }
    }

    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }

    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }

    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    fn write_isize(&mut self, i: isize) {
        self.add(i.cast_unsigned() as u64);
    }
}

/// A map keyed by node and variable numbers.
pub(crate) type WordMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<WordHasher>>;

/// Which atoms lie nearest the root of the diagrams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Order {
    /// The atom named last (the usual order: see the module comment).
    #[default]
    NewestFirst,
    /// The atom named first.
    OldestFirst,
}

/// The diagrams of one program.
#[derive(Debug, Clone)]
pub struct Bools {
    order: Order,
    /// Nodes 0 and 1 are the constants (their `var` is `u32::MAX`).
    nodes: Vec<Node>,
    unique: WordMap<(u32, Bool, Bool), Bool>,
    cache: WordMap<(BinOp, Bool, Bool), Bool>,
    exists: WordMap<Bool, Bool>,
    atoms: Vec<Atom>,
    ids: HashMap<Atom, u32>,
    /// The task and result stacks [`Bools::apply`] reuses.
    tasks: Vec<Task>,
    results: Vec<Bool>,
}

impl Default for Bools {
    fn default() -> Self {
        Self::new()
    }
}

const TERMINAL: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
enum Task {
    Visit(Bool, Bool),
    Make(u32, Bool, Bool),
}

impl Bools {
    /// Empty diagrams: only the constants, in the usual order.
    #[must_use]
    pub fn new() -> Self {
        Self::with_order(Order::NewestFirst)
    }

    /// Empty diagrams in `order`.
    #[must_use]
    pub fn with_order(order: Order) -> Self {
        let terminal = |b| Node {
            var: TERMINAL,
            lo: b,
            hi: b,
        };
        Bools {
            order,
            nodes: vec![terminal(Bool::FALSE), terminal(Bool::TRUE)],
            unique: WordMap::default(),
            cache: WordMap::default(),
            exists: WordMap::default(),
            atoms: Vec::new(),
            ids: HashMap::new(),
            tasks: Vec::new(),
            results: Vec::new(),
        }
    }

    /// The order of the variables.
    #[must_use]
    pub fn order(&self) -> Order {
        self.order
    }

    /// Nodes in use, including the constants.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether only the constants exist.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.len() <= 2
    }

    /// The atoms, by variable index.
    #[must_use]
    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    /// The node of `b`; `None` for the constants.
    #[must_use]
    pub fn node(&self, b: Bool) -> Option<Node> {
        self.nodes
            .get(b.index())
            .copied()
            .filter(|n| n.var != TERMINAL)
    }

    /// The function that is `atom`.
    ///
    /// # Errors
    ///
    /// [`TooComplex`] at the node ceiling.
    pub fn atom(&mut self, atom: Atom) -> Result<Bool, TooComplex> {
        let var = if let Some(&v) = self.ids.get(&atom) {
            v
        } else {
            let v = u32::try_from(self.atoms.len()).map_err(|_| TooComplex)?;
            self.atoms.push(atom);
            self.ids.insert(atom, v);
            v
        };
        self.make(var, Bool::FALSE, Bool::TRUE)
    }

    fn var(&self, b: Bool) -> u32 {
        self.nodes.get(b.index()).map_or(TERMINAL, |n| n.var)
    }

    fn make(&mut self, var: u32, lo: Bool, hi: Bool) -> Result<Bool, TooComplex> {
        if lo == hi {
            return Ok(lo);
        }
        if let Some(&b) = self.unique.get(&(var, lo, hi)) {
            return Ok(b);
        }
        if self.nodes.len() >= MAX_NODES {
            return Err(TooComplex);
        }
        let b = Bool(u32::try_from(self.nodes.len()).map_err(|_| TooComplex)?);
        self.nodes.push(Node { var, lo, hi });
        self.unique.insert((var, lo, hi), b);
        Ok(b)
    }

    /// Of two variables (or [`TERMINAL`]), the one nearer the root.
    fn top(&self, x: u32, y: u32) -> u32 {
        match (x, y, self.order) {
            (TERMINAL, v, _) | (v, TERMINAL, _) => v,
            (_, _, Order::NewestFirst) => x.max(y),
            (_, _, Order::OldestFirst) => x.min(y),
        }
    }

    /// The cofactors of `b` for variable `var` (both `b` if it does not
    /// test `var` at its root).
    fn cofactors(&self, b: Bool, var: u32) -> (Bool, Bool) {
        match self.nodes.get(b.index()) {
            Some(n) if n.var == var => (n.lo, n.hi),
            _ => (b, b),
        }
    }

    /// `a op b` when one side decides it.
    fn shortcut(op: BinOp, a: Bool, b: Bool) -> Option<Bool> {
        let (t, f) = (Bool::TRUE, Bool::FALSE);
        match op {
            BinOp::And if a == f || b == f => Some(f),
            BinOp::And if a == t => Some(b),
            BinOp::And if b == t || a == b => Some(a),
            BinOp::Or if a == t || b == t => Some(t),
            BinOp::Or if a == f => Some(b),
            BinOp::Or if b == f || a == b => Some(a),
            BinOp::Xor if a == b => Some(f),
            BinOp::Xor if a == f => Some(b),
            BinOp::Xor if b == f => Some(a),
            _ => None,
        }
    }

    fn apply(&mut self, op: BinOp, a: Bool, b: Bool) -> Result<Bool, TooComplex> {
        if let Some(r) = Self::shortcut(op, a.min(b), a.max(b)) {
            return Ok(r);
        }
        if self.cache.len() >= MAX_CACHE {
            self.cache.clear();
        }
        let mut tasks = std::mem::take(&mut self.tasks);
        let mut results = std::mem::take(&mut self.results);
        tasks.clear();
        results.clear();
        tasks.push(Task::Visit(a, b));
        let r = self.apply_with(op, &mut tasks, &mut results);
        self.tasks = tasks;
        self.results = results;
        r
    }

    fn apply_with(
        &mut self,
        op: BinOp,
        tasks: &mut Vec<Task>,
        results: &mut Vec<Bool>,
    ) -> Result<Bool, TooComplex> {
        for _ in 0..MAX_STEPS {
            let Some(task) = tasks.pop() else {
                return results.pop().ok_or(TooComplex);
            };
            match task {
                Task::Visit(a, b) => {
                    let (a, b) = if a <= b { (a, b) } else { (b, a) };
                    if let Some(r) = Self::shortcut(op, a, b) {
                        results.push(r);
                    } else if let Some(&r) = self.cache.get(&(op, a, b)) {
                        results.push(r);
                    } else {
                        let var = self.top(self.var(a), self.var(b));
                        let (a0, a1) = self.cofactors(a, var);
                        let (b0, b1) = self.cofactors(b, var);
                        tasks.push(Task::Make(var, a, b));
                        tasks.push(Task::Visit(a1, b1));
                        tasks.push(Task::Visit(a0, b0));
                    }
                }
                Task::Make(var, a, b) => {
                    let hi = results.pop().ok_or(TooComplex)?;
                    let lo = results.pop().ok_or(TooComplex)?;
                    let r = self.make(var, lo, hi)?;
                    self.cache.insert((op, a, b), r);
                    results.push(r);
                }
            }
        }
        Err(TooComplex)
    }

    /// `a ∧ b`.
    ///
    /// # Errors
    ///
    /// [`TooComplex`] at the node ceiling or the step bound.
    pub fn and(&mut self, a: Bool, b: Bool) -> Result<Bool, TooComplex> {
        self.apply(BinOp::And, a, b)
    }

    /// `a ∨ b`.
    ///
    /// # Errors
    ///
    /// As [`Bools::and`].
    pub fn or(&mut self, a: Bool, b: Bool) -> Result<Bool, TooComplex> {
        self.apply(BinOp::Or, a, b)
    }

    /// `a ⊕ b`.
    ///
    /// # Errors
    ///
    /// As [`Bools::and`].
    pub fn xor(&mut self, a: Bool, b: Bool) -> Result<Bool, TooComplex> {
        self.apply(BinOp::Xor, a, b)
    }

    /// `¬a`.
    ///
    /// # Errors
    ///
    /// As [`Bools::and`].
    pub fn not(&mut self, a: Bool) -> Result<Bool, TooComplex> {
        self.apply(BinOp::Xor, a, Bool::TRUE)
    }

    /// `a ⟺ b`.
    ///
    /// # Errors
    ///
    /// As [`Bools::and`].
    pub fn iff(&mut self, a: Bool, b: Bool) -> Result<Bool, TooComplex> {
        let x = self.xor(a, b)?;
        self.not(x)
    }

    /// `if c then a else b`.
    ///
    /// # Errors
    ///
    /// As [`Bools::and`].
    pub fn select(&mut self, c: Bool, a: Bool, b: Bool) -> Result<Bool, TooComplex> {
        let then = self.and(c, a)?;
        let nc = self.not(c)?;
        let other = self.and(nc, b)?;
        self.or(then, other)
    }

    /// Whether `a` implies `b` in every lane.
    ///
    /// # Errors
    ///
    /// As [`Bools::and`].
    pub fn implies(&mut self, a: Bool, b: Bool) -> Result<bool, TooComplex> {
        let nb = self.not(b)?;
        Ok(self.and(a, nb)? == Bool::FALSE)
    }

    /// `a` with every atom that differs between lanes quantified away
    /// (`∃`): what the lane-independent atoms must be for some lane to
    /// satisfy `a`.
    ///
    /// # Errors
    ///
    /// As [`Bools::and`].
    pub fn exists_lane(&mut self, a: Bool) -> Result<Bool, TooComplex> {
        if self.exists.len() >= MAX_CACHE {
            self.exists.clear();
        }
        let mut tasks: Vec<(Bool, bool)> = vec![(a, false)];
        let mut results: Vec<Bool> = Vec::new();
        for _ in 0..MAX_STEPS {
            let Some((b, made)) = tasks.pop() else {
                return results.pop().ok_or(TooComplex);
            };
            let Some(n) = self.node(b) else {
                results.push(b);
                continue;
            };
            if !made {
                if let Some(&r) = self.exists.get(&b) {
                    results.push(r);
                    continue;
                }
                tasks.push((b, true));
                tasks.push((n.hi, false));
                tasks.push((n.lo, false));
                continue;
            }
            let hi = results.pop().ok_or(TooComplex)?;
            let lo = results.pop().ok_or(TooComplex)?;
            let uniform = self
                .atoms
                .get(usize::try_from(n.var).unwrap_or(usize::MAX))
                .is_some_and(|a| a.is_uniform());
            let r = if uniform {
                self.make(n.var, lo, hi)?
            } else {
                self.or(lo, hi)?
            };
            self.exists.insert(b, r);
            results.push(r);
        }
        Err(TooComplex)
    }

    /// `a` with every atom `quantified` picks quantified away (`∃`).
    ///
    /// # Errors
    ///
    /// As [`Bools::and`].
    pub fn exists_atoms(
        &mut self,
        a: Bool,
        quantified: &dyn Fn(&Atom) -> bool,
    ) -> Result<Bool, TooComplex> {
        let mut done: HashMap<Bool, Bool> = HashMap::new();
        let mut tasks: Vec<(Bool, bool)> = vec![(a, false)];
        let mut results: Vec<Bool> = Vec::new();
        for _ in 0..MAX_STEPS {
            let Some((b, made)) = tasks.pop() else {
                return results.pop().ok_or(TooComplex);
            };
            let Some(n) = self.node(b) else {
                results.push(b);
                continue;
            };
            if !made {
                if let Some(&r) = done.get(&b) {
                    results.push(r);
                    continue;
                }
                tasks.push((b, true));
                tasks.push((n.hi, false));
                tasks.push((n.lo, false));
                continue;
            }
            let hi = results.pop().ok_or(TooComplex)?;
            let lo = results.pop().ok_or(TooComplex)?;
            let gone = self
                .atoms
                .get(usize::try_from(n.var).unwrap_or(usize::MAX))
                .is_some_and(quantified);
            let r = if gone {
                self.or(lo, hi)?
            } else {
                self.make(n.var, lo, hi)?
            };
            done.insert(b, r);
            results.push(r);
        }
        Err(TooComplex)
    }

    /// Whether `a` tests only atoms that are the same in every lane.
    #[must_use]
    pub fn is_uniform(&self, a: Bool) -> bool {
        let mut stack = vec![a];
        let mut seen: std::collections::HashSet<Bool> = std::collections::HashSet::new();
        // Each node is visited once; there are at most `nodes.len()`.
        for _ in 0..=self.nodes.len() {
            let Some(b) = stack.pop() else {
                return true;
            };
            let Some(n) = self.node(b) else {
                continue;
            };
            if !seen.insert(b) {
                continue;
            }
            let atom = self.atoms.get(usize::try_from(n.var).unwrap_or(usize::MAX));
            if !atom.is_some_and(|x| x.is_uniform()) {
                return false;
            }
            stack.push(n.lo);
            stack.push(n.hi);
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atoms(b: &mut Bools) -> (Bool, Bool, Bool) {
        (
            b.atom(Atom::Lane(ValueId(1))).unwrap(),
            b.atom(Atom::Lane(ValueId(2))).unwrap(),
            b.atom(Atom::Scc(ValueId(3))).unwrap(),
        )
    }

    #[test]
    fn equal_functions_are_equal_nodes() {
        let mut b = Bools::new();
        let (x, y, _) = atoms(&mut b);
        let xy = b.and(x, y).unwrap();
        let yx = b.and(y, x).unwrap();
        assert_eq!(xy, yx);
        // De Morgan.
        let nx = b.not(x).unwrap();
        let ny = b.not(y).unwrap();
        let or = b.or(nx, ny).unwrap();
        assert_eq!(b.not(xy).unwrap(), or);
        // x ⊕ (x ∧ y) = x ∧ ¬y.
        let left = b.xor(x, xy).unwrap();
        assert_eq!(left, b.and(x, ny).unwrap());
        assert_eq!(b.and(x, nx).unwrap(), Bool::FALSE);
        assert_eq!(b.or(x, nx).unwrap(), Bool::TRUE);
    }

    #[test]
    fn implication_and_selection() {
        let mut b = Bools::new();
        let (x, y, u) = atoms(&mut b);
        let xy = b.and(x, y).unwrap();
        assert!(b.implies(xy, x).unwrap());
        assert!(!b.implies(x, xy).unwrap());
        let picked = b.select(u, x, y).unwrap();
        let ux = b.and(u, x).unwrap();
        assert!(b.implies(ux, picked).unwrap());
    }

    #[test]
    fn quantifying_lanes_keeps_only_uniform_atoms() {
        let mut b = Bools::new();
        let (x, _, u) = atoms(&mut b);
        let xu = b.and(x, u).unwrap();
        assert_eq!(b.exists_lane(xu).unwrap(), u);
        let nu = b.not(u).unwrap();
        let x_nu = b.and(x, nu).unwrap();
        let e1 = b.exists_lane(xu).unwrap();
        let e2 = b.exists_lane(x_nu).unwrap();
        assert_eq!(b.and(e1, e2).unwrap(), Bool::FALSE);
        assert!(b.is_uniform(u) && !b.is_uniform(xu));
        assert!(b.is_uniform(Bool::TRUE));
    }

    #[test]
    fn quantifying_chosen_atoms_keeps_the_others() {
        let mut bs = Bools::new();
        let (first, second, scc) = atoms(&mut bs);
        let both = bs.and(first, second).unwrap();
        let either = bs.or(both, scc).unwrap();
        let only_first = |a: &Atom| *a == Atom::Lane(ValueId(1));
        // ∃first (first·second + scc) = second + scc.
        let want = bs.or(second, scc).unwrap();
        assert_eq!(bs.exists_atoms(either, &only_first).unwrap(), want);
        let not_first = bs.not(first).unwrap();
        let contradiction = bs.and(first, not_first).unwrap();
        assert_eq!(
            bs.exists_atoms(contradiction, &only_first).unwrap(),
            Bool::FALSE
        );
        assert_eq!(bs.exists_atoms(either, &|_| false).unwrap(), either);
    }

    /// A path's condition as a chain of `n` compares, each conjoined as
    /// it is named.
    fn chain(order: Order, n: u32) -> Bools {
        let mut b = Bools::with_order(order);
        let mut path = Bool::TRUE;
        for i in 0..n {
            let a = b.atom(Atom::Lane(ValueId(i))).unwrap();
            path = b.and(path, a).unwrap();
        }
        b
    }

    #[test]
    fn a_condition_grown_by_new_atoms_takes_a_node_per_atom() {
        let n = 1000;
        let newest = chain(Order::NewestFirst, n);
        assert!(newest.len() < 2 * n as usize + 2, "{}", newest.len());
        // With the oldest atom at the root each step rebuilds the chain.
        let oldest = chain(Order::OldestFirst, n);
        assert!(oldest.len() > 100 * n as usize, "{}", oldest.len());
    }

    #[test]
    fn both_orders_give_the_same_functions() {
        for order in [Order::NewestFirst, Order::OldestFirst] {
            let mut bs = Bools::with_order(order);
            assert_eq!(bs.order(), order);
            let (x, y, u) = atoms(&mut bs);
            let xy = bs.and(x, y).unwrap();
            assert_eq!(xy, bs.and(y, x).unwrap());
            let nx = bs.not(x).unwrap();
            let ny = bs.not(y).unwrap();
            let or = bs.or(nx, ny).unwrap();
            assert_eq!(bs.not(xy).unwrap(), or);
            assert!(bs.implies(xy, x).unwrap() && !bs.implies(x, xy).unwrap());
            let xu = bs.and(x, u).unwrap();
            assert_eq!(bs.exists_lane(xu).unwrap(), u);
            let either = bs.or(xy, u).unwrap();
            let first = |a: &Atom| *a == Atom::Lane(ValueId(1));
            let want = bs.or(y, u).unwrap();
            assert_eq!(bs.exists_atoms(either, &first).unwrap(), want);
            // Every node tests a variable nearer the root than its children.
            for i in 2..bs.len() {
                let node = bs.node(Bool(u32::try_from(i).unwrap())).unwrap();
                for child in [node.lo, node.hi].into_iter().filter_map(|c| bs.node(c)) {
                    assert_ne!(node.var, child.var);
                    assert_eq!(bs.top(node.var, child.var), node.var, "{order:?}");
                }
            }
        }
    }
}
