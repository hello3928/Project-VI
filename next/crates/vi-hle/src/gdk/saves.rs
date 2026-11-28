//! Game saves on the host: the folders behind the game save area
//! ([`super::game_save`]), with no knowledge of the title's calls.
//!
//! **Layout.** A provider (one user and service configuration) is a
//! folder; each container a folder in it, named by the container's name
//! made safe ([`file_name`], cut to [`READABLE`] bytes) plus `~` and a
//! 64-bit FNV-1a hash of the exact name, so names that differ only in case
//! or in characters the host forbids get folders of their own. A container
//! is its newest committed version: a folder `v<N>` holding a `manifest`
//! (the container's name, its display name and its blob names, each a
//! little-endian `u32` length and its bytes) and blob `i` as the file `i`.
//! Names are exact in the manifest, so case, reserved device names and
//! length never reach a file name.
//!
//! **All or nothing.** An update writes a complete new version
//! (`v<N>.new`, unchanged blobs hard-linked from the previous one, every
//! file flushed), and one directory rename commits it; the old version is
//! removed after. A crash leaves the old version or the new one, never a
//! mix, and what it leaves behind is removed the next time the container
//! is read. Deleting a container renames it away (`.gone`) first.
//!
//! **Bounds.** A folder listing reads at most [`MAX_ENTRIES`] entries, a
//! container holds at most [`MAX_BLOBS`] blobs, a manifest at most
//! [`MAX_MANIFEST_BYTES`]; an update writes at most [`MAX_UPDATE_BYTES`],
//! and a provider holds at most [`QUOTA_BYTES`] (the console's per-user
//! quota, as documented).
//!
//! The design is the old runtime's (`crates/pvi-hle/src/modules/
//! xgamesave.rs`), without its migration from an older layout, which
//! `next` never wrote.

use std::fmt::Write as _;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// A provider's quota, per user and title, as documented.
pub(crate) const QUOTA_BYTES: u64 = 256 << 20;
/// What one update may write in all, as documented.
pub(crate) const MAX_UPDATE_BYTES: usize = 16 << 20;
/// The most entries one folder listing reads.
pub(crate) const MAX_ENTRIES: usize = 4_096;
/// The most blobs a container holds.
pub(crate) const MAX_BLOBS: usize = 1_024;
/// The largest manifest read.
pub(crate) const MAX_MANIFEST_BYTES: u64 = 1 << 20;
/// The readable part of a container's folder name, at most.
pub(crate) const READABLE: usize = 100;
/// A container name's longest, as documented.
pub(crate) const MAX_NAME: usize = 256;
/// The manifest's file name.
const MANIFEST: &str = "manifest";

/// Every save operation, so none sees another's half-made version.
static SAVES: Mutex<()> = Mutex::new(());

/// Holds every other save operation off.
pub(crate) fn lock() -> MutexGuard<'static, ()> {
    SAVES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `name` as a file name: letters, digits, `-` and `_` stay, every other
/// byte becomes `%XX`. The result never holds a dot.
pub(crate) fn file_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for byte in name.bytes() {
        if byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_' {
            out.push(char::from(byte));
        } else {
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

/// The folder of container `name` under a provider's `root`.
pub(crate) fn container_dir(root: &Path, name: &str) -> PathBuf {
    let hash = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let mut readable = file_name(name);
    readable.truncate(READABLE);
    root.join(format!("{readable}~{hash:016x}"))
}

/// Whether `name` is a container name, as documented: the path part (up
/// to the last `/`) letters, digits, `_` and `/`; the file part letters,
/// digits, `_`, `.` and `-`, not empty, not ending in `.`, without `..`;
/// at most [`MAX_NAME`] bytes.
pub(crate) fn valid_container(name: &str) -> bool {
    let (path, file) = name.rsplit_once('/').unwrap_or(("", name));
    name.len() <= MAX_NAME
        && path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'/')
        && !file.is_empty()
        && !file.ends_with('.')
        && !file.contains("..")
        && file
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// A committed version of a container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Version {
    /// Its folder.
    pub dir: PathBuf,
    /// The highest version number in the container's folder, readable or
    /// not: the next commit goes above it.
    pub highest: u64,
    /// The container's exact name.
    pub name: String,
    /// Its display name.
    pub display: String,
    /// Blob names; blob `i` is the file `i`.
    pub blobs: Vec<String>,
}

impl Version {
    /// The file of blob `i`.
    pub(crate) fn blob(&self, i: usize) -> PathBuf {
        self.dir.join(i.to_string())
    }

    /// Each blob's name and size.
    pub(crate) fn sizes(&self) -> Vec<(String, u64)> {
        let size = |i| std::fs::metadata(self.blob(i)).map_or(0, |m| m.len());
        let blobs = self.blobs.iter().enumerate();
        blobs.map(|(i, n)| (n.clone(), size(i))).collect()
    }

    /// The bytes of every blob.
    pub(crate) fn total(&self) -> u64 {
        self.sizes().iter().map(|(_, size)| size).sum()
    }

    /// When its manifest was written, in seconds since 1970.
    pub(crate) fn modified(&self) -> i64 {
        std::fs::metadata(self.dir.join(MANIFEST))
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
    }
}

/// A manifest: the container's name, its display name, then each blob
/// name, each a little-endian `u32` length and its bytes.
pub(crate) fn manifest(name: &str, display: &str, blobs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for text in [name, display].into_iter().chain(blobs.iter().copied()) {
        let len = u32::try_from(text.len()).unwrap_or(u32::MAX);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&text.as_bytes()[..usize::try_from(len).unwrap_or(0)]);
    }
    out
}

/// The names in a manifest; `None` unless it parses whole and has a name,
/// a display name and at most [`MAX_BLOBS`] blobs.
pub(crate) fn parse_manifest(bytes: &[u8]) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        if out.len() == MAX_BLOBS + 2 {
            return None;
        }
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let len = usize::try_from(u32::from_le_bytes(*len)).ok()?;
        out.push(String::from_utf8(tail.get(..len)?.to_vec()).ok()?);
        rest = &tail[len..];
    }
    (out.len() >= 2).then_some(out)
}

/// The number of a version folder exactly as [`commit`] names it (`v1`,
/// `v2`, ...); `None` for anything else (`v01`, `v+1`, `v0`).
pub(crate) fn version_number(file: &str) -> Option<u64> {
    let n = file.strip_prefix('v')?.parse::<u64>().ok()?;
    (n > 0 && format!("v{n}") == file).then_some(n)
}

/// The names in version folder `dir`: name, display name, blobs; `None`
/// if its manifest is missing or does not parse.
fn load(dir: &Path) -> io::Result<Option<(String, String, Vec<String>)>> {
    let path = dir.join(MANIFEST);
    match std::fs::metadata(&path) {
        Ok(meta) if meta.len() > MAX_MANIFEST_BYTES => return Ok(None),
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    }
    let Some(mut names) = parse_manifest(&std::fs::read(path)?) else {
        return Ok(None);
    };
    let blobs = names.split_off(2);
    let display = names.pop().unwrap_or_default();
    let name = names.pop().unwrap_or_default();
    Ok(Some((name, display, blobs)))
}

/// Whether `path` ends in `.<extension>`, the extension as we write it.
fn has_extension(path: &Path, extension: &str) -> bool {
    path.extension().is_some_and(|e| e == extension)
}

/// The committed version numbers in container folder `dir`, newest
/// first, and the highest number any entry carries; unfinished versions
/// are removed.
fn versions(dir: &Path) -> io::Result<(Vec<u64>, u64)> {
    let mut committed = Vec::new();
    let mut highest = 0;
    for entry in std::fs::read_dir(dir)?.flatten().take(MAX_ENTRIES) {
        let file = entry.file_name();
        let file = file.to_string_lossy();
        if has_extension(&entry.path(), "new") {
            std::fs::remove_dir_all(entry.path())?;
        } else if let Some(n) = version_number(&file) {
            highest = highest.max(n);
            if entry.file_type().is_ok_and(|t| t.is_dir()) {
                committed.push(n);
            }
        }
    }
    committed.sort_unstable_by(|a, b| b.cmp(a));
    Ok((committed, highest))
}

/// The container's newest readable committed version, if any; versions
/// older than it are removed. An unreadable newer folder (a stray, or a
/// broken manifest) is neither taken nor removed, and never costs the
/// version below it. Versions that exist but none of which reads are an
/// error, and kept.
pub(crate) fn current(dir: &Path) -> io::Result<Option<Version>> {
    let (committed, highest) = versions(dir)?;
    if committed.is_empty() {
        return Ok(None);
    }
    for (at, &number) in committed.iter().enumerate() {
        let version = dir.join(format!("v{number}"));
        let Some((name, display, blobs)) = load(&version)? else {
            continue;
        };
        for old in &committed[at + 1..] {
            std::fs::remove_dir_all(dir.join(format!("v{old}")))?;
        }
        return Ok(Some(Version {
            dir: version,
            highest,
            name,
            display,
            blobs,
        }));
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "no save version has a readable manifest",
    ))
}

/// The version of container `name` in `dir`; none for a missing container
/// or another whose name hashes alike.
pub(crate) fn current_named(dir: &Path, name: &str) -> io::Result<Option<Version>> {
    match current(dir) {
        Ok(version) => Ok(version.filter(|v| v.name == name)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// A blob of a new version: new bytes, or the previous version's file.
#[derive(Debug)]
pub(crate) enum Source<'a> {
    /// New bytes.
    Data(&'a [u8]),
    /// The previous version's file, linked or copied.
    Kept(PathBuf),
}

/// Writes `data` to a new file at `path` and flushes it to disk.
fn write_flushed(path: &Path, data: &[u8]) -> io::Result<()> {
    let mut file = std::fs::File::create(path)?;
    file.write_all(data)?;
    file.sync_all()
}

/// Writes version `number` of the container in `dir` (its name, display
/// name and blobs) and commits it with one rename.
pub(crate) fn commit(
    dir: &Path,
    number: u64,
    name: &str,
    display: &str,
    blobs: &[(&str, Source<'_>)],
) -> io::Result<()> {
    let staged = dir.join(format!("v{number}.new"));
    if staged.exists() {
        std::fs::remove_dir_all(&staged)?;
    }
    std::fs::create_dir_all(&staged)?;
    for (i, (_, source)) in blobs.iter().enumerate() {
        let path = staged.join(i.to_string());
        match source {
            Source::Data(data) => write_flushed(&path, data)?,
            // Files are never changed in place, so sharing one is safe.
            Source::Kept(from) => std::fs::hard_link(from, &path)
                .or_else(|_| write_flushed(&path, &std::fs::read(from)?))?,
        }
    }
    let names: Vec<&str> = blobs.iter().map(|(n, _)| *n).collect();
    write_flushed(&staged.join(MANIFEST), &manifest(name, display, &names))?;
    std::fs::rename(&staged, dir.join(format!("v{number}")))
}

/// The containers under a provider's `root`, by exact name, sorted;
/// leftovers of deletions are removed.
pub(crate) fn containers(root: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let entries = std::fs::read_dir(root).into_iter().flatten().flatten();
    for entry in entries.take(MAX_ENTRIES) {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let file = entry.file_name().to_string_lossy().into_owned();
        if has_extension(&path, "gone") {
            let _ = std::fs::remove_dir_all(&path);
        } else if file.contains('~')
            && let Ok(Some(version)) = current(&path)
        {
            out.push((version.name, path));
        }
    }
    out.sort();
    out
}

/// The bytes the containers under `root` hold.
pub(crate) fn used_bytes(root: &Path) -> u64 {
    containers(root)
        .iter()
        .filter_map(|(name, dir)| current_named(dir, name).ok().flatten())
        .map(|version| version.total())
        .sum()
}

/// Why an update writing `written` bytes, `replaced` of them over blobs it
/// replaces, does not fit: past the quota (`used` bytes kept), or past the
/// host disk's `free` bytes (where nothing it replaces counts: the new
/// version is written before the old one goes).
pub(crate) fn no_room(written: u64, replaced: u64, used: u64, free: u64) -> Option<RoomError> {
    if written > QUOTA_BYTES.saturating_sub(used).saturating_add(replaced) {
        Some(RoomError::Quota)
    } else if written > free {
        Some(RoomError::Disk)
    } else {
        None
    }
}

/// Why an update does not fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoomError {
    /// Past the provider's quota.
    Quota,
    /// Past the host disk's free space.
    Disk,
}

/// Deletes container `name` under `root`: renamed away, then removed.
/// Deleting a container that does not exist succeeds.
pub(crate) fn delete(root: &Path, name: &str) -> io::Result<()> {
    let _saves = lock();
    let dir = container_dir(root, name);
    if current_named(&dir, name)?.is_none() {
        return Ok(());
    }
    let gone = dir.with_extension("gone");
    let _ = std::fs::remove_dir_all(&gone);
    std::fs::rename(&dir, &gone)?;
    let _ = std::fs::remove_dir_all(&gone);
    Ok(())
}

#[cfg(test)]
#[path = "saves_tests.rs"]
mod tests;
