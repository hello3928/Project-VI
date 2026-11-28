//! The asset-policy guard: rule #1 at run time.
//!
//! Everything Project VI derives from the user's files (shader caches,
//! pipeline libraries, dumps, captures, profiles) is as much "from the game"
//! as the files themselves, so it must never be written inside a checkout of
//! the repository. Code that writes such data calls [`ensure_outside_repo`]
//! on the destination first.
//!
//! A checkout is recognised by the [`ROOT_MARKER`] file at its root. The
//! guard resolves the destination (which need not exist yet) to an absolute
//! path without `.`, `..` or links in its existing part, then looks for the
//! marker in that path and each of its ancestors. The walk is bounded by
//! [`MAX_PATH_COMPONENTS`]; a deeper path is refused rather than half
//! checked.
//!
//! This module does not create, write or delete anything, and it does not
//! check what git tracks: that is the static half of the rule, the
//! `cargo xtask policy` pre-commit check.

use std::io;
use std::path::{Component, Path, PathBuf};

/// The file that marks the root of a Project VI checkout.
pub const ROOT_MARKER: &str = ".pvi-root";

/// The most components a checked path may have. It bounds the walk over a
/// path's ancestors and the search for its longest existing prefix.
pub const MAX_PATH_COMPONENTS: usize = 128;

/// Why the guard refused a path.
#[derive(Debug, thiserror::Error)]
pub enum PolicyError {
    /// The path is inside a Project VI checkout.
    #[error(
        "refusing to use {path} for derived data: it is inside the Project VI repository at \
         {root}; keep caches, dumps and profiles outside the repository (docs/asset-policy.md)"
    )]
    InsideRepo {
        /// The path that was checked, as given.
        path: PathBuf,
        /// The root of the checkout that contains it.
        root: PathBuf,
    },
    /// The path could not be made absolute or resolved.
    #[error("cannot resolve {path} to check it against the asset policy: {source}")]
    Resolve {
        /// The path that was checked, as given.
        path: PathBuf,
        /// The error from the file system.
        source: io::Error,
    },
    /// The path has more components than the guard walks.
    #[error("refusing to use {path}: it has more than {max} components", max = MAX_PATH_COMPONENTS)]
    TooDeep {
        /// The path that was checked, as given.
        path: PathBuf,
    },
}

/// Returns `Ok` only if `path` is outside every Project VI checkout.
///
/// `path` does not have to exist. A relative path is taken relative to the
/// current directory.
///
/// # Errors
///
/// [`PolicyError::InsideRepo`] if `path` or one of its ancestors holds the
/// [`ROOT_MARKER`] file; [`PolicyError::TooDeep`] or
/// [`PolicyError::Resolve`] if the path cannot be checked, which also
/// refuses it.
pub fn ensure_outside_repo(path: &Path) -> Result<(), PolicyError> {
    match find_repo_root(path)? {
        Some(root) => Err(PolicyError::InsideRepo {
            path: path.to_path_buf(),
            root,
        }),
        None => Ok(()),
    }
}

/// The root of the Project VI checkout that contains `start`, if any: the
/// nearest of `start` and its ancestors that holds the [`ROOT_MARKER`]
/// file.
///
/// `start` does not have to exist. A relative path is taken relative to the
/// current directory. The root is returned resolved (absolute, links
/// followed).
///
/// # Errors
///
/// [`PolicyError::TooDeep`] if `start` has more than
/// [`MAX_PATH_COMPONENTS`] components, [`PolicyError::Resolve`] if it
/// cannot be made absolute or no prefix of it exists.
pub fn find_repo_root(start: &Path) -> Result<Option<PathBuf>, PolicyError> {
    let resolved = resolve(start)?;
    let root = resolved
        .ancestors()
        .take(MAX_PATH_COMPONENTS)
        .find(|dir| dir.join(ROOT_MARKER).is_file())
        .map(Path::to_path_buf);
    Ok(root)
}

/// Makes `path` absolute, resolves its longest existing prefix through the
/// file system and appends the rest with `.` and `..` resolved lexically,
/// so a path that does not exist yet can still be compared.
fn resolve(path: &Path) -> Result<PathBuf, PolicyError> {
    let absolute = absolute(path)?;
    let components: Vec<Component<'_>> = absolute.components().collect();
    if components.len() > MAX_PATH_COMPONENTS {
        return Err(PolicyError::TooDeep {
            path: path.to_path_buf(),
        });
    }
    let mut last_error = None;
    for split in (1..=components.len()).rev() {
        let prefix: PathBuf = components[..split].iter().collect();
        match std::fs::canonicalize(&prefix) {
            Ok(existing) => return Ok(append_lexically(existing, &components[split..])),
            Err(error) => last_error = Some(error),
        }
    }
    Err(PolicyError::Resolve {
        path: path.to_path_buf(),
        source: last_error.unwrap_or_else(|| io::Error::from(io::ErrorKind::NotFound)),
    })
}

/// `path` if it is absolute, else `path` below the current directory.
fn absolute(path: &Path) -> Result<PathBuf, PolicyError> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .map_err(|source| PolicyError::Resolve {
            path: path.to_path_buf(),
            source,
        })
}

/// Appends `tail` to the resolved `base`, dropping `.` and letting `..`
/// remove the last component. `tail` does not exist on disk, so it holds
/// no links and lexical resolution is exact.
fn append_lexically(base: PathBuf, tail: &[Component<'_>]) -> PathBuf {
    let mut out = base;
    for component in tail {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// A temporary directory laid out as `<tmp>/repo` (holding the marker)
    /// and `<tmp>/elsewhere` (an unrelated directory).
    struct Layout {
        tmp: tempfile::TempDir,
    }

    impl Layout {
        fn new() -> Self {
            let tmp = tempfile::tempdir().unwrap();
            fs::create_dir(tmp.path().join("repo")).unwrap();
            fs::create_dir(tmp.path().join("elsewhere")).unwrap();
            fs::write(tmp.path().join("repo").join(ROOT_MARKER), "").unwrap();
            Self { tmp }
        }

        fn repo(&self) -> PathBuf {
            self.tmp.path().join("repo")
        }

        fn elsewhere(&self) -> PathBuf {
            self.tmp.path().join("elsewhere")
        }
    }

    #[test]
    fn a_path_in_an_unmarked_directory_is_accepted_even_if_it_does_not_exist() {
        let layout = Layout::new();
        let path = layout.elsewhere().join("does").join("not").join("exist");
        ensure_outside_repo(&path).unwrap();
        assert!(!path.exists());
    }

    #[test]
    fn the_marked_root_itself_is_refused() {
        let layout = Layout::new();
        let error = ensure_outside_repo(&layout.repo()).unwrap_err();
        assert!(matches!(error, PolicyError::InsideRepo { .. }));
    }

    #[test]
    fn a_path_that_does_not_exist_below_the_marked_root_is_refused() {
        let layout = Layout::new();
        let path = layout.repo().join("cache").join("shaders");
        match ensure_outside_repo(&path).unwrap_err() {
            PolicyError::InsideRepo { path: given, root } => {
                assert_eq!(given, path);
                assert_eq!(root, fs::canonicalize(layout.repo()).unwrap());
            }
            other => panic!("expected InsideRepo, got {other:?}"),
        }
        assert!(!path.exists());
    }

    #[test]
    fn dot_dot_back_into_the_repository_is_refused() {
        let layout = Layout::new();
        let path = layout
            .elsewhere()
            .join("missing")
            .join("..")
            .join("..")
            .join("repo")
            .join("cache");
        assert!(matches!(
            ensure_outside_repo(&path),
            Err(PolicyError::InsideRepo { .. })
        ));
    }

    #[test]
    fn dot_dot_out_of_the_repository_is_accepted() {
        let layout = Layout::new();
        let path = layout.repo().join("..").join("elsewhere").join("cache");
        ensure_outside_repo(&path).unwrap();
        let path = layout
            .repo()
            .join("missing")
            .join("..")
            .join("..")
            .join("out");
        ensure_outside_repo(&path).unwrap();
    }

    #[test]
    fn a_directory_named_like_the_marker_does_not_mark_a_root() {
        let layout = Layout::new();
        fs::create_dir(layout.elsewhere().join(ROOT_MARKER)).unwrap();
        ensure_outside_repo(&layout.elsewhere().join("cache")).unwrap();
    }

    #[test]
    fn the_nearest_marked_ancestor_is_the_root() {
        let layout = Layout::new();
        let nested = layout.repo().join("vendored");
        fs::create_dir(&nested).unwrap();
        fs::write(nested.join(ROOT_MARKER), "").unwrap();
        let root = find_repo_root(&nested.join("a").join("b")).unwrap();
        assert_eq!(root, Some(fs::canonicalize(&nested).unwrap()));
    }

    #[test]
    fn an_unmarked_tree_has_no_root() {
        let layout = Layout::new();
        assert_eq!(find_repo_root(&layout.elsewhere()).unwrap(), None);
    }

    #[test]
    fn this_repository_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("cache");
        assert!(matches!(
            ensure_outside_repo(&inside),
            Err(PolicyError::InsideRepo { .. })
        ));
    }

    #[test]
    fn a_relative_path_is_taken_from_the_current_directory() {
        // Tests run with the crate directory as the current directory.
        assert!(matches!(
            ensure_outside_repo(Path::new("relative-cache")),
            Err(PolicyError::InsideRepo { .. })
        ));
    }

    #[test]
    fn a_path_deeper_than_the_walk_is_refused() {
        let layout = Layout::new();
        let mut path = layout.elsewhere();
        for _ in 0..MAX_PATH_COMPONENTS {
            path.push("d");
        }
        assert!(matches!(
            ensure_outside_repo(&path),
            Err(PolicyError::TooDeep { .. })
        ));
    }

    #[test]
    fn the_refusal_names_the_path_and_the_root() {
        let layout = Layout::new();
        let path = layout.repo().join("dumps");
        let message = ensure_outside_repo(&path).unwrap_err().to_string();
        assert!(message.contains(&path.display().to_string()), "{message}");
        assert!(message.contains("repo"), "{message}");
    }

    #[test]
    fn lexical_append_drops_dot_and_pops_on_dot_dot() {
        let tail: Vec<Component<'_>> = Path::new("./a/../b/./c").components().collect();
        let out = append_lexically(PathBuf::from("base"), &tail);
        assert_eq!(out, Path::new("base").join("b").join("c"));
    }
}
