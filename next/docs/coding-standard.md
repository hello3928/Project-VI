# Project VI `next`: coding standard

`next` follows the spirit of NASA/JPL's *Power of Ten* rules for safety-critical code, adapted to Rust: code simple enough to check by reading, with no surprises at run time. These rules are binding for every line in `next/`, human or agent. Where a rule can be checked by the compiler or clippy, it is, and CI fails on it (`next/Cargo.toml`, `next/clippy.toml`).

The repository's own rules still apply on top: rule #1 (nothing from the game enters the repository), the commit format in [CONTRIBUTING.md](../../CONTRIBUTING.md), and the agent guidelines in [AGENTS.md](../../AGENTS.md).

## The ten rules

1. **Simple control flow.** No recursion: every call graph is acyclic, so stack use has a bound. Tree and graph walks use an explicit stack with a capacity. No `goto`-like tricks: no labelled `break` out of more than one loop.
2. **Every loop has a bound.** A loop over title data, a retry or a wait has a maximum count or deadline, written as a named constant, and says what happens when it is reached. `loop {}` without one is allowed only for a thread's main loop that ends on a shutdown signal.
3. **No allocation on hot paths.** Memory for per-frame and per-draw work is taken once, at start-up or when a resource is created, from pools with a fixed ceiling. Nothing on the submission path, a fault path or a per-draw path allocates. Every pool reports its size and its ceiling.
4. **Short functions.** At most 60 lines (`too_many_lines`), and one job each. A function that needs a comment to separate its parts is several functions.
5. **Assertions state the invariants.** Each function checks what it assumes about its inputs and its state: `assert!` where violating it would corrupt memory or the GPU, `debug_assert!` where it only costs time. An assertion has no side effects. Title data is input, never an invariant: a bad value from the title is an `Err`, not an assert.
6. **Smallest scope.** Data lives in the narrowest scope that works: no `static mut`, globals only for true process-wide singletons (one per crate at most, documented), fields private unless another crate needs them.
7. **Check every result.** No `unwrap`, `expect` or `panic!` outside tests, except an `expect` that documents an invariant the code above has just established (and says so). Every fallible call returns `Result`, and every `Result` is used (`unused_must_use` denied). Errors are typed (`thiserror`), not strings.
8. **Little macro magic.** `macro_rules!` only to remove plain repetition (a table of opcodes, say), never to hide control flow or create items a reader cannot find with search. No proc macros of our own.
9. **Bounded `unsafe`.** `unsafe` only where the platform needs it (Win32, D3D12, raw title memory), in small functions that wrap one operation behind a safe interface. Every `unsafe` block has a `// SAFETY:` comment saying why it is sound. Crates that need none say `#![forbid(unsafe_code)]`. Raw pointers do not cross module boundaries; a module exposes a type that owns or borrows the memory.
10. **Zero warnings.** rustfmt, clippy (`all` and `pedantic`, plus the restrictions in `next/Cargo.toml`) with `-D warnings`, and tests, on every commit. A lint is allowed only on the one item that needs it, with a comment saying why.

## Memory: nothing leaks

A leak in `next` is a bug of the same rank as a crash.

- **Ownership is RAII.** Every resource (memory, handles, views, D3D12 objects, threads) is owned by exactly one value whose `Drop` releases it. Releasing is never a separate call someone must remember.
- **Banned:** `Box::leak`, `mem::forget`, `ManuallyDrop` outside a wrapper type that documents its release, `Rc`/`Arc` cycles (a back reference is a `Weak` or an index), and statics that grow.
- **Every collection that can grow has a ceiling**, as a named constant, and says what happens at the ceiling (evict, refuse, report). A cache evicts; a queue refuses.
- **Counters prove it.** Each pool and cache counts what it holds. Tests that create and destroy a resource check that the counts return to zero, and the diagnostics line shows them in the game.
- **Handles held by title-visible tables are released when the title releases the object**, not when a table slot is next overwritten.

## Efficiency

- Work per frame is proportional to what changed, never to how much memory or how many objects exist.
- Prefer flat arrays indexed by small integers over maps; prefer a sorted `Vec` over a `BTreeMap` for data built once.
- No locks held across a system call, an allocation or a GPU wait. Data many threads read is copied on write or split per thread.
- Speed claims need numbers: GPU, driver, scene, medians of at least 3 runs, before and after.

## Style

- Names say what a thing is, in the domain's words (`TitleAddress`, `HostSlot`), not how it is stored. Newtypes for every kind of address, index and size that could be mixed up: a title address and a host address are different types.
- Integer conversions are explicit and checked (`try_from`), never `as` for narrowing (`cast_possible_truncation` denied); arithmetic on title-supplied values is checked or saturating.
- Every module starts with a `//!` comment: what it does, what it relies on, what it does not do. Every public item has a `///` comment.
- Comments state what is true and why, in the present tense. They do not narrate history or the conversation that produced the code.
- A file stays under about 1,500 lines. When it grows past that, it is split along its natural seams.

## Tests

- Every public function has tests, written with the code. Inputs are synthetic and built by our own code.
- A test names the behaviour it checks (`a_section_mapped_twice_shows_one_write_at_both_addresses`).
- Tests of `unsafe` and platform code run on the real platform (Windows, the real GPU), with WARP as the fallback where a GPU is needed.
- Tests that need the user's files read their paths from environment variables and skip when unset.
