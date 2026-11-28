//! Where the user's files live: the `pvi.toml` config file and the
//! environment variables that override it.
//!
//! Each value comes from its environment variable if that is set and not
//! empty, else from the `[paths]` section of the config file, else from its
//! default. The config file is the one `PVI_CONFIG` names, else `pvi.toml`
//! at the root of the checkout that holds the current directory, else
//! `pvi.toml` at the root of the checkout this crate was built from. See
//! `pvi.example.toml` at the repository root for the format.
//!
//! [`Config::resolve`] is the whole rule as a pure function of the file's
//! text and an environment lookup; [`Config::load`] feeds it the real ones.
//! This module reads the config file and creates the subdirectories it is
//! asked for; it never writes anything else.

use std::ffi::OsString;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;

use crate::policy::{self, PolicyError};

/// Names a config file to use instead of the default `pvi.toml`.
pub const ENV_CONFIG: &str = "PVI_CONFIG";
/// Overrides `[paths].game_dir`.
pub const ENV_GAME_DIR: &str = "PVI_GAME_DIR";
/// Overrides `[paths].cache_dir`.
pub const ENV_CACHE_DIR: &str = "PVI_CACHE_DIR";
/// Overrides `[paths].data_dir`.
pub const ENV_DATA_DIR: &str = "PVI_DATA_DIR";
/// Overrides `[paths].fidelityfx_dir`.
pub const ENV_FIDELITYFX_DIR: &str = "PVI_FIDELITYFX_DIR";
/// Overrides `[paths].test_titles`, as paths separated by `;`.
pub const ENV_TEST_TITLES: &str = "PVI_TEST_TITLES";
/// The base of the default cache and data directories.
pub const ENV_LOCAL_APP_DATA: &str = "LOCALAPPDATA";

/// The name of the default config file at the root of a checkout.
pub const CONFIG_FILE_NAME: &str = "pvi.toml";
/// The largest config file read, in bytes. A larger file is refused.
pub const MAX_CONFIG_BYTES: u64 = 1 << 20;
/// The most test titles accepted. More are refused.
pub const MAX_TEST_TITLES: usize = 64;

/// Why the configuration could not be loaded or used.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// `PVI_CONFIG` names a file that does not exist.
    #[error("{var} points at {path}, which is not a file", var = ENV_CONFIG)]
    ExplicitFileMissing {
        /// The path `PVI_CONFIG` holds.
        path: PathBuf,
    },
    /// The config file could not be read.
    #[error("cannot read the config file {path}: {source}")]
    Read {
        /// The config file.
        path: PathBuf,
        /// The error from the file system.
        source: io::Error,
    },
    /// The config file is larger than [`MAX_CONFIG_BYTES`].
    #[error("the config file {path} is larger than {max} bytes", max = MAX_CONFIG_BYTES)]
    TooLarge {
        /// The config file.
        path: PathBuf,
    },
    /// The config file is not valid TOML or has keys this version does not
    /// know.
    #[error("cannot parse the config file {path}: {source}")]
    Parse {
        /// The config file.
        path: PathBuf,
        /// The parser's error, with the line and column.
        source: Box<toml::de::Error>,
    },
    /// More test titles than [`MAX_TEST_TITLES`] are configured.
    #[error("{count} test titles are configured; at most {max} are accepted", max = MAX_TEST_TITLES)]
    TooManyTestTitles {
        /// How many were configured.
        count: usize,
    },
    /// A default directory is needed but `LOCALAPPDATA` is not set.
    #[error(
        "cannot place the default {name} directory: {base} is not set; set {var} or \
         [paths].{name}_dir in pvi.toml",
        base = ENV_LOCAL_APP_DATA
    )]
    NoDefaultBase {
        /// Which directory: `cache` or `data`.
        name: &'static str,
        /// The environment variable that would set it.
        var: &'static str,
    },
    /// The game directory is needed but not configured.
    #[error(
        "no game directory configured: set {var} or [paths].game_dir in pvi.toml \
         (see pvi.example.toml)",
        var = ENV_GAME_DIR
    )]
    GameDirUnset,
    /// A subdirectory name is not a single plain path component.
    #[error("{name:?} is not a plain directory name")]
    BadSubdirName {
        /// The name that was asked for.
        name: String,
    },
    /// A directory could not be created.
    #[error("cannot create {path}: {source}")]
    CreateDir {
        /// The directory.
        path: PathBuf,
        /// The error from the file system.
        source: io::Error,
    },
    /// A directory for derived data is inside the repository.
    #[error(transparent)]
    Policy(#[from] PolicyError),
}

/// The text of a config file and where it was read from.
#[derive(Debug, Clone, Copy)]
pub struct ConfigSource<'a> {
    /// The file the text was read from, for error messages.
    pub path: &'a Path,
    /// The file's contents.
    pub text: &'a str,
}

/// Where the user's files live.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    game_dir: Option<PathBuf>,
    cache_dir: PathBuf,
    data_dir: PathBuf,
    fidelityfx_dir: Option<PathBuf>,
    test_titles: Vec<PathBuf>,
    source: Option<PathBuf>,
}

/// The config file's layout.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    #[serde(default)]
    paths: FilePaths,
}

/// The config file's `[paths]` section.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FilePaths {
    game_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    fidelityfx_dir: Option<PathBuf>,
    #[serde(default)]
    test_titles: Vec<PathBuf>,
}

impl Config {
    /// Loads the configuration from the process environment and the config
    /// file, and checks that the cache and data directories are outside the
    /// repository.
    ///
    /// # Errors
    ///
    /// Any [`ConfigError`]: the file named by `PVI_CONFIG` is missing, the
    /// file cannot be read or parsed, a value is out of bounds, or the cache
    /// or data directory is inside the repository.
    pub fn load() -> Result<Self, ConfigError> {
        let env = |key: &str| std::env::var_os(key);
        let file = match config_path(&env)? {
            Some(path) => Some((read_capped(&path)?, path)),
            None => None,
        };
        let source = file.as_ref().map(|(text, path)| ConfigSource {
            path: path.as_path(),
            text: text.as_str(),
        });
        let config = Self::resolve(source, &env)?;
        policy::ensure_outside_repo(&config.cache_dir)?;
        policy::ensure_outside_repo(&config.data_dir)?;
        Ok(config)
    }

    /// The configuration that `file` (the config file, if there is one) and
    /// `env` (an environment lookup) give. Touches neither the file system
    /// nor the process environment.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Parse`] if the file is not a valid config,
    /// [`ConfigError::TooManyTestTitles`] past [`MAX_TEST_TITLES`], and
    /// [`ConfigError::NoDefaultBase`] if a default directory is needed and
    /// `LOCALAPPDATA` is unset.
    pub fn resolve(
        file: Option<ConfigSource<'_>>,
        env: &impl Fn(&str) -> Option<OsString>,
    ) -> Result<Self, ConfigError> {
        let paths = match file {
            Some(source) => parse(source)?,
            None => FilePaths::default(),
        };
        let lookup = |key: &str| env(key).filter(|value| !value.is_empty());
        let path_var = |key: &str| lookup(key).map(PathBuf::from);
        let test_titles = match lookup(ENV_TEST_TITLES) {
            Some(value) => split_titles(&value),
            None => paths.test_titles,
        };
        if test_titles.len() > MAX_TEST_TITLES {
            return Err(ConfigError::TooManyTestTitles {
                count: test_titles.len(),
            });
        }
        let base = lookup(ENV_LOCAL_APP_DATA).map(PathBuf::from);
        let cache_dir = path_var(ENV_CACHE_DIR).or(paths.cache_dir);
        let data_dir = path_var(ENV_DATA_DIR).or(paths.data_dir);
        Ok(Self {
            game_dir: path_var(ENV_GAME_DIR).or(paths.game_dir),
            cache_dir: or_default(cache_dir, base.as_deref(), "cache", ENV_CACHE_DIR)?,
            data_dir: or_default(data_dir, base.as_deref(), "data", ENV_DATA_DIR)?,
            fidelityfx_dir: path_var(ENV_FIDELITYFX_DIR).or(paths.fidelityfx_dir),
            test_titles,
            source: file.map(|source| source.path.to_path_buf()),
        })
    }

    /// The user's dump of the title, if configured.
    #[must_use]
    pub fn game_dir(&self) -> Option<&Path> {
        self.game_dir.as_deref()
    }

    /// The user's dump of the title.
    ///
    /// # Errors
    ///
    /// [`ConfigError::GameDirUnset`], which says how to set it.
    pub fn require_game_dir(&self) -> Result<&Path, ConfigError> {
        self.game_dir().ok_or(ConfigError::GameDirUnset)
    }

    /// The root of all derived data, which may be deleted at any time.
    /// Writers use [`Config::cache_subdir`], which checks the asset policy.
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// What titles write and must keep (their persistent local storage),
    /// apart from the cache. Writers use [`Config::data_subdir`].
    #[must_use]
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// The user's copy of AMD `FidelityFX` for PC (the folder with its
    /// upscaler DLL), if configured.
    #[must_use]
    pub fn fidelityfx_dir(&self) -> Option<&Path> {
        self.fidelityfx_dir.as_deref()
    }

    /// Other titles used to test platform-level code; at most
    /// [`MAX_TEST_TITLES`].
    #[must_use]
    pub fn test_titles(&self) -> &[PathBuf] {
        &self.test_titles
    }

    /// The config file that was read, if any.
    #[must_use]
    pub fn source(&self) -> Option<&Path> {
        self.source.as_deref()
    }

    /// `<cache_dir>/<name>`, created if missing, after checking that it is
    /// outside the repository.
    ///
    /// # Errors
    ///
    /// [`ConfigError::BadSubdirName`] unless `name` is one plain component,
    /// [`ConfigError::Policy`] if the directory is inside the repository,
    /// [`ConfigError::CreateDir`] if it cannot be created.
    pub fn cache_subdir(&self, name: &str) -> Result<PathBuf, ConfigError> {
        checked_subdir(&self.cache_dir, name)
    }

    /// `<data_dir>/<name>`, created if missing, after checking that it is
    /// outside the repository.
    ///
    /// # Errors
    ///
    /// As [`Config::cache_subdir`].
    pub fn data_subdir(&self, name: &str) -> Result<PathBuf, ConfigError> {
        checked_subdir(&self.data_dir, name)
    }
}

/// Parses the `[paths]` section of a config file.
fn parse(source: ConfigSource<'_>) -> Result<FilePaths, ConfigError> {
    toml::from_str::<FileConfig>(source.text)
        .map(|file| file.paths)
        .map_err(|error| ConfigError::Parse {
            path: source.path.to_path_buf(),
            source: Box::new(error),
        })
}

/// Splits a `;`-separated list of paths, skipping empty entries.
fn split_titles(value: &OsString) -> Vec<PathBuf> {
    std::env::split_paths(value)
        .filter(|path| !path.as_os_str().is_empty())
        .collect()
}

/// `configured`, else `<base>/pvi/<name>`.
fn or_default(
    configured: Option<PathBuf>,
    base: Option<&Path>,
    name: &'static str,
    var: &'static str,
) -> Result<PathBuf, ConfigError> {
    match (configured, base) {
        (Some(dir), _) => Ok(dir),
        (None, Some(base)) => Ok(base.join("pvi").join(name)),
        (None, None) => Err(ConfigError::NoDefaultBase { name, var }),
    }
}

/// The config file to read: the one `PVI_CONFIG` names (which must exist),
/// else the first default candidate that exists, else none.
fn config_path(env: &impl Fn(&str) -> Option<OsString>) -> Result<Option<PathBuf>, ConfigError> {
    if let Some(explicit) = env(ENV_CONFIG).filter(|value| !value.is_empty()) {
        let path = PathBuf::from(explicit);
        return if path.is_file() {
            Ok(Some(path))
        } else {
            Err(ConfigError::ExplicitFileMissing { path })
        };
    }
    let from_cwd = match std::env::current_dir() {
        Ok(cwd) => policy::find_repo_root(&cwd)?,
        Err(_) => None,
    };
    let candidates = [from_cwd, built_repo_root()];
    let found = candidates
        .into_iter()
        .flatten()
        .map(|root| root.join(CONFIG_FILE_NAME))
        .find(|path| path.is_file());
    Ok(found)
}

/// The root of the checkout this crate was built from, if it still has its
/// marker.
fn built_repo_root() -> Option<PathBuf> {
    // next/crates/vi-core -> the repository root.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    root.join(policy::ROOT_MARKER).is_file().then_some(root)
}

/// Reads at most [`MAX_CONFIG_BYTES`] of a config file.
fn read_capped(path: &Path) -> Result<String, ConfigError> {
    let read_error = |source| ConfigError::Read {
        path: path.to_path_buf(),
        source,
    };
    let file = std::fs::File::open(path).map_err(read_error)?;
    let mut text = String::new();
    file.take(MAX_CONFIG_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(read_error)?;
    if u64::try_from(text.len()).map_or(true, |len| len > MAX_CONFIG_BYTES) {
        return Err(ConfigError::TooLarge {
            path: path.to_path_buf(),
        });
    }
    Ok(text)
}

/// `<root>/<name>`, checked against the asset policy and created.
fn checked_subdir(root: &Path, name: &str) -> Result<PathBuf, ConfigError> {
    let mut components = Path::new(name).components();
    let plain = matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(_)), None)
    );
    if !plain {
        return Err(ConfigError::BadSubdirName {
            name: name.to_owned(),
        });
    }
    let dir = root.join(name);
    policy::ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).map_err(|source| ConfigError::CreateDir {
        path: dir.clone(),
        source,
    })?;
    Ok(dir)
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
