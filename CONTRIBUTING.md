# Contributing to Project VI

Thanks for helping. Read [AGENTS.md](AGENTS.md) for how to build, test and stay inside the [asset policy](docs/asset-policy.md); those rules apply to people too. This file covers commits, branches and pull requests.

## Commit messages

```
<Area>: <what is true after this commit>

<Why it was needed and what changed, in plain sentences. Wrap at 72.>

<What was tested and on what: GPU, driver, OS, commit, numbers.>

Refs: Marvisak/VIctory#3344
Co-Authored-By: <name> <email>
```

### Subject line

- **Start with an area**, then a colon:

  | Area | For |
  |---|---|
  | `GPU` | `victory-gpu`: D3D12 objects, heaps, memory, pipelines |
  | `Shaders` | `victory-shader`: translation, lowering, DXIL |
  | `HLE` | `victory-hle`: console APIs (narrower is fine: `XAsync`, `xmem`, `Audio`) |
  | `Loader` | `victory-loader`, `victory-pe` |
  | `Formats` | `victory-formats`: textures, BCPack, codecs |
  | `Game` | `victory-game` |
  | `CLI` | `apps/victory` |
  | `xtask` | the `xtask` crate |
  | `Build`, `CI` | Cargo profiles, toolchain, workflows |
  | `Docs`, `README` | documentation |
  | `<Area> tests` | a change that only touches tests, e.g. `GPU tests:` |

- **Say what is true after the change**, in the present tense, starting lowercase. This is upstream's style, and it reads like a changelog:
  - ✅ `GPU: a capped host's view heap is made at its cap`
  - ✅ `Shaders: v_cvt_f32_f64 lowers to a double-to-float conversion`
  - ❌ `fixed heap stuff`
  - ❌ `GPU: Fix bug where heap was too big.`
- **At most 72 characters**, no full stop at the end.
- **One topic per commit.** If the subject needs "and", consider splitting it.

### Body

- **Why first, then what.** The diff shows how; the body says why that was the right change.
- **Name the evidence:** the test that now passes, or the measurement with hardware, driver and commit. Performance claims need medians of at least 3 runs before and after.
- **Reference issues as `Marvisak/VIctory#123`** for upstream and `#123` for Project VI. A bare number always means this repository.
- **Never quote game data:** no strings, bytes or disassembly. Hashes, offsets and counts are fine.

### Trailers

- AI agents add `Co-Authored-By: <model> <noreply address>`.
- Keep the original authors' trailers when you carry over someone else's work.

## Rewrites

A rewrite of inherited code is two commits:

1. `<Area> tests: pin <thing>'s behaviour`: tests that pass on the old code.
2. `<Area>: <thing> is <what it is now>`: the rewrite, with the same tests still passing and before/after numbers if it was done for speed or memory.

See "Rewriting inherited code" in [AGENTS.md](AGENTS.md).

## Taking an upstream PR

Merge the PR's branch with `--no-ff`, so its commits and authors stay in the history:

```powershell
git fetch upstream pull/2461/head:refs/remotes/pr/2461
git merge --no-ff pr/2461
```

The merge commit message:

```
Merge upstream PR Marvisak/VIctory#2461: <its subject or a short summary>

Taken: <what came in>
Left out: <anything dropped, and why>

Tested on <GPU, driver, OS>: <which tests pass that failed before>
```

## Branches

- **`main`** is always buildable and green, and is never force-pushed or rebased.
- **Topic branches** are named `<topic>/<short-name>`, for example `nvidia/heap-cap`, `perf/copy-back`, `shaders/wave64`, `docs/roadmap`.
- **Upstream sync** (selective; we follow our own direction): `git fetch upstream`, then merge `upstream/main` or single upstream PRs into `main`. Where we've rewritten code, our version wins conflicts unless upstream's is measurably better.

## Before you push

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
```

The pre-commit hook runs the asset-policy check. Install it once with `cargo xtask install-hooks`, and never bypass it with `--no-verify`.

## Pull requests

- **Title:** the same `Area: what is true` form as a commit subject.
- **Description:** what changed and why, how it was tested (GPU, driver, OS, commit), and the issues it closes or affects.
- **Status:** if it changes what works, how fast it runs or what is translated, update the README's status, coverage or roadmap in the same PR.
- **AI help:** say so in the description when AI tools helped.
