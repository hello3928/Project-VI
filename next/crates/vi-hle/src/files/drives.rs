//! Virtual drives: the console's drive letters over host folders, and the
//! rewriting of title paths onto them.
//!
//! On the console a title's storage is drives of its own: its package is
//! `G:`, scratch space `T:`, and persistent local storage the drive the
//! runtime names. A [`DriveMap`] gives each mounted letter a host folder
//! and an [`Access`]. [`DriveMap::translate`] turns a title path on a
//! mounted letter (`X:\..`, `X:/..`, `X:`, `X:name`, `\\?\X:\..`) into the
//! host path behind it; any other path is not ours and goes to the host
//! unchanged.
//!
//! A rewritten path is always in the `\\?\` form, which lifts the host's
//! `MAX_PATH` limit and turns off the host's own clean-up, so it is done
//! here: `/` becomes `\`, empty and `.` components are dropped, and `..`
//! removes the component before it but never climbs above the drive's
//! folder, as it cannot climb above a drive's root. A title path can
//! therefore never reach outside its drive's folder.
//!
//! Translation allocates the host path (file opens are not a per-frame
//! path) and is a pure function of the map and the path.

use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use vi_core::{Config, ConfigError};
use windows_sys::Win32::Storage::FileSystem::GetLogicalDrives;

use crate::boundary::MAX_TITLE_STRING;
use crate::error::HleError;

/// The console's drive letter of the title's package.
pub const GAME_DRIVE: char = 'G';
/// The console's drive letter of scratch space.
pub const TEMP_DRIVE: char = 'T';
/// The folder under a title's data folder behind [`TEMP_DRIVE`].
pub const TEMP_FOLDER: &str = "temp";
/// The folder under a title's data folder behind persistent local storage.
pub const STORAGE_FOLDER: &str = "storage";

const BACKSLASH: u16 = b'\\' as u16;
const SLASH: u16 = b'/' as u16;
const DOT: u16 = b'.' as u16;
const COLON: u16 = b':' as u16;
/// `\\?\`, the verbatim prefix.
const VERBATIM: [u16; 4] = [BACKSLASH, BACKSLASH, b'?' as u16, BACKSLASH];

/// What a title may do on a drive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Access {
    /// Reads only: creating, writing, deleting or renaming fails with
    /// `ERROR_ACCESS_DENIED`, as on a read-only medium.
    ReadOnly,
    /// Reads and writes.
    ReadWrite,
}

/// Why a drive could not be mounted.
#[derive(Debug, thiserror::Error)]
pub enum DriveError {
    /// The letter is not `A`..`Z`.
    #[error("{0:?} is not a drive letter")]
    BadLetter(char),
    /// Every letter is in use by the host or the map.
    #[error("no drive letter is free")]
    NoFreeLetter,
    /// The folder's absolute path could not be found.
    #[error("cannot make {path} absolute: {source}")]
    Absolute {
        /// The folder.
        path: PathBuf,
        /// Why.
        source: std::io::Error,
    },
    /// A folder could not be created.
    #[error("cannot create {path}: {source}")]
    Create {
        /// The folder.
        path: PathBuf,
        /// Why.
        source: std::io::Error,
    },
    /// The configuration has no game folder or no usable data folder.
    #[error(transparent)]
    Config(#[from] ConfigError),
}

/// One mounted drive.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Drive {
    /// The folder, in `\\?\` form, without a trailing separator.
    root: Vec<u16>,
    access: Access,
}

/// A title path rewritten to the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Translated {
    /// The host path, NUL-terminated.
    host: Vec<u16>,
    access: Access,
}

impl Translated {
    /// The host path without its terminator.
    #[must_use]
    pub fn wide(&self) -> &[u16] {
        &self.host[..self.host.len() - 1]
    }

    /// The NUL-terminated host path, for a host call.
    #[must_use]
    pub fn as_ptr(&self) -> *const u16 {
        self.host.as_ptr()
    }

    /// The drive's access.
    #[must_use]
    pub const fn access(&self) -> Access {
        self.access
    }
}

/// The mounted drives, by letter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriveMap {
    drives: [Option<Drive>; 26],
    storage: Option<u8>,
}

impl Default for DriveMap {
    fn default() -> Self {
        Self::empty()
    }
}

impl DriveMap {
    /// No drives: every path goes to the host unchanged.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            drives: [const { None }; 26],
            storage: None,
        }
    }

    /// The title's drives: the game folder read-only on [`GAME_DRIVE`] (if
    /// configured), and under `<data_dir>/<title_folder>` scratch space on
    /// [`TEMP_DRIVE`] and persistent local storage on the highest letter
    /// the host does not use. The data folders are created.
    ///
    /// # Errors
    ///
    /// [`DriveError::Config`] if `title_folder` is not a plain name or the
    /// data folder is inside the repository, [`DriveError::Create`] or
    /// [`DriveError::Absolute`] for the folders, and
    /// [`DriveError::NoFreeLetter`].
    pub fn for_title(config: &Config, title_folder: &str) -> Result<Self, DriveError> {
        let mut map = Self::empty();
        if let Some(game) = config.game_dir() {
            map.mount(GAME_DRIVE, game, Access::ReadOnly)?;
        }
        let data = config.data_subdir(title_folder)?;
        map.mount(
            TEMP_DRIVE,
            &created(data.join(TEMP_FOLDER))?,
            Access::ReadWrite,
        )?;
        let storage = created(data.join(STORAGE_FOLDER))?;
        // SAFETY: no arguments.
        let host_drives = unsafe { GetLogicalDrives() };
        map.mount_storage(&storage, host_drives)?;
        Ok(map)
    }

    /// Mounts `root` as `letter`, replacing what was there. A host drive of
    /// that letter is hidden from the title.
    ///
    /// # Errors
    ///
    /// [`DriveError::BadLetter`] or [`DriveError::Absolute`].
    pub fn mount(&mut self, letter: char, root: &Path, access: Access) -> Result<(), DriveError> {
        let index = letter_index(letter).ok_or(DriveError::BadLetter(letter))?;
        let root = verbatim_root(root)?;
        tracing::info!(drive = %letter.to_ascii_uppercase(), root = %String::from_utf16_lossy(&root), ?access, "virtual drive");
        self.drives[usize::from(index)] = Some(Drive { root, access });
        Ok(())
    }

    /// Mounts `root` read-write as persistent local storage, on the highest
    /// letter neither in `host_drives` (a `GetLogicalDrives` mask) nor
    /// mounted, and returns the letter.
    ///
    /// # Errors
    ///
    /// [`DriveError::NoFreeLetter`] or [`DriveError::Absolute`].
    pub fn mount_storage(&mut self, root: &Path, host_drives: u32) -> Result<char, DriveError> {
        let index = (3..26_u8)
            .rev()
            .find(|&index| {
                host_drives >> index & 1 == 0 && self.drives[usize::from(index)].is_none()
            })
            .ok_or(DriveError::NoFreeLetter)?;
        let letter = char::from(b'A' + index);
        self.mount(letter, root, Access::ReadWrite)?;
        self.storage = Some(index);
        Ok(letter)
    }

    /// The letter of persistent local storage, if mounted.
    #[must_use]
    pub fn storage_drive(&self) -> Option<char> {
        self.storage.map(|index| char::from(b'A' + index))
    }

    /// Whether `letter` is mounted.
    #[must_use]
    pub fn is_mounted(&self, letter: char) -> bool {
        letter_index(letter).is_some_and(|index| self.drives[usize::from(index)].is_some())
    }

    /// Whether a narrow title path is on a mounted drive, judged on its
    /// ASCII prefix alone (the drive part is ASCII in every code page).
    #[must_use]
    pub fn is_on_drive(&self, path: &[u8]) -> bool {
        let rest = path.strip_prefix(br"\\?\").unwrap_or(path);
        match rest {
            [letter, b':', ..] => self.is_mounted(char::from(*letter)),
            _ => false,
        }
    }

    /// The host path for title path `path` (without its terminator), or
    /// `None` if it is not on a mounted drive.
    ///
    /// # Errors
    ///
    /// [`HleError::PathTooLong`] if the host path is longer than Windows
    /// accepts.
    pub fn translate(&self, path: &[u16]) -> Result<Option<Translated>, HleError> {
        let rest = path.strip_prefix(&VERBATIM[..]).unwrap_or(path);
        let (letter, tail) = match rest {
            [letter, COLON, tail @ ..] => (*letter, tail),
            _ => return Ok(None),
        };
        let Some(drive) = char::from_u32(letter.into())
            .and_then(letter_index)
            .and_then(|index| self.drives[usize::from(index)].as_ref())
        else {
            return Ok(None);
        };
        let host = join(&drive.root, tail);
        if host.len() > MAX_TITLE_STRING {
            return Err(HleError::PathTooLong);
        }
        let mut host = host;
        host.push(0);
        Ok(Some(Translated {
            host,
            access: drive.access,
        }))
    }
}

/// `root` and the title's `tail`, cleaned up as the host would clean a
/// path it may not (see the module docs).
fn join(root: &[u16], tail: &[u16]) -> Vec<u16> {
    let mut host = Vec::with_capacity(root.len() + tail.len() + 1);
    host.extend_from_slice(root);
    for part in tail.split(|&unit| unit == BACKSLASH || unit == SLASH) {
        match part {
            [] | [DOT] => {}
            [DOT, DOT] => {
                let above = host[root.len()..]
                    .iter()
                    .rposition(|&unit| unit == BACKSLASH);
                if let Some(at) = above {
                    host.truncate(root.len() + at);
                }
            }
            _ => {
                host.push(BACKSLASH);
                host.extend_from_slice(part);
            }
        }
    }
    let trailing = tail
        .last()
        .is_some_and(|&unit| unit == BACKSLASH || unit == SLASH);
    if host.len() == root.len() || trailing {
        host.push(BACKSLASH);
    }
    host
}

/// The NUL-terminated `\\?\X:\` root of the volume of a `\\?\X:\...` host
/// path; `None` for other forms (a UNC folder).
pub(crate) fn volume_root(host: &[u16]) -> Option<Vec<u16>> {
    match host.strip_prefix(&VERBATIM[..])? {
        [letter, COLON, ..] => {
            let mut root = VERBATIM.to_vec();
            root.extend([*letter, COLON, BACKSLASH, 0]);
            Some(root)
        }
        _ => None,
    }
}

/// `root` as an absolute `\\?\` path without a trailing separator.
fn verbatim_root(root: &Path) -> Result<Vec<u16>, DriveError> {
    // An empty root is the current directory, as it is to a path joined
    // to it: the title's folder when it is run by its file name alone.
    let root = if root.as_os_str().is_empty() {
        Path::new(".")
    } else {
        root
    };
    let absolute = std::path::absolute(root).map_err(|source| DriveError::Absolute {
        path: root.to_path_buf(),
        source,
    })?;
    let wide: Vec<u16> = absolute.as_os_str().encode_wide().collect();
    let mut out = if wide.starts_with(&VERBATIM) {
        wide
    } else if let Some(unc) = wide.strip_prefix(&[BACKSLASH, BACKSLASH][..]) {
        let mut out = VERBATIM.to_vec();
        out.extend("UNC\\".encode_utf16());
        out.extend_from_slice(unc);
        out
    } else {
        [&VERBATIM[..], &wide].concat()
    };
    for unit in &mut out[VERBATIM.len()..] {
        if *unit == SLASH {
            *unit = BACKSLASH;
        }
    }
    while out.len() > VERBATIM.len() && out.last() == Some(&BACKSLASH) {
        out.pop();
    }
    Ok(out)
}

/// `0` for `A`, ... `25` for `Z`, either case.
fn letter_index(letter: char) -> Option<u8> {
    let letter = u8::try_from(letter).ok()?.to_ascii_uppercase();
    letter.is_ascii_uppercase().then(|| letter - b'A')
}

/// `path`, created if missing.
fn created(path: PathBuf) -> Result<PathBuf, DriveError> {
    match std::fs::create_dir_all(&path) {
        Ok(()) => Ok(path),
        Err(source) => Err(DriveError::Create { path, source }),
    }
}

#[cfg(test)]
#[path = "drives_tests.rs"]
mod tests;
