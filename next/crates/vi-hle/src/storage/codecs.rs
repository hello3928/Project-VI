//! The decompressor `DirectStorage` requests use: zlib with `vi-formats`'
//! inflater, `BCPack` with `vi-formats`' decoder, and zlib then `BCPack`.
//!
//! `BCPack` needs the format's constant tables, which are not ours to ship
//! in `next`: they are read from the user's files when the first `BCPack`
//! request arrives ([`TablesSource`]): the file `PVI_BCPACK_TABLES` names,
//! else `bcpack-tables.bin` in the configured game folder. When there is
//! none, or it does not parse, one warning says why and every `BCPack`
//! request is refused (`E_NOTIMPL`), counted in a rate-limited warning;
//! zlib requests are not affected.
//!
//! zlib decodes straight into the destination and needs no state. `BCPack`
//! decodes through one [`Decoder`] (its 256-block history) and, after
//! zlib, through one intermediate buffer, behind a lock held only while
//! decoding; the buffer grows to the largest request seen, at most
//! [`MAX_STAGING_BYTES`].

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

use vi_core::RateLimited;
use vi_formats::bcpack::{BcFormat, Decoder, Tables};
use vi_formats::zlib::inflate_zlib;

use super::{Compression, Decompress, DecompressError, MAX_STAGING_BYTES};

/// Names the `BCPack` table file, overriding the game folder's.
pub const ENV_BCPACK_TABLES: &str = "PVI_BCPACK_TABLES";
/// The table file's name in the game folder.
pub const TABLES_FILE_NAME: &str = "bcpack-tables.bin";
/// The largest table file read; a larger one is refused unread.
const MAX_TABLES_FILE_BYTES: u64 = 1 << 20;

/// A `BCPack` request was refused because there are no tables.
static NO_TABLES: RateLimited =
    RateLimited::new("a DirectStorage BCPack request was refused: no BCPack tables");

/// Where the `BCPack` tables come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TablesSource {
    /// The user's files: [`ENV_BCPACK_TABLES`], else [`TABLES_FILE_NAME`]
    /// in the game folder of the configuration (`vi_core::Config`).
    UserFiles,
    /// This file.
    File(PathBuf),
    /// None: `BCPack` requests are refused.
    Absent,
}

/// zlib and `BCPack` for `DirectStorage`.
pub struct Codecs {
    source: TablesSource,
    bcpack: OnceLock<Option<BcPack>>,
}

/// The `BCPack` side: the tables and the state decoding needs.
struct BcPack {
    tables: Tables,
    work: Mutex<Work>,
}

struct Work {
    decoder: Decoder,
    /// What zlib inflates to before `BCPack` unpacks it.
    intermediate: Vec<u8>,
}

impl std::fmt::Debug for Codecs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Codecs")
            .field("source", &self.source)
            .field("bcpack", &self.bcpack.get().map(Option::is_some))
            .finish()
    }
}

impl Codecs {
    /// Codecs whose `BCPack` tables come from `source` on first use.
    #[must_use]
    pub fn new(source: TablesSource) -> Self {
        Self {
            source,
            bcpack: OnceLock::new(),
        }
    }

    /// Codecs with these `BCPack` tables.
    #[must_use]
    pub fn with_tables(tables: Tables) -> Self {
        let codecs = Self::new(TablesSource::Absent);
        // A fresh lock: the set cannot find a value there.
        let _ = codecs.bcpack.set(Some(BcPack::new(tables)));
        codecs
    }

    /// Whether `BCPack` requests can be decoded, loading the tables if this
    /// is the first ask.
    pub fn has_tables(&self) -> bool {
        self.bcpack().is_some()
    }

    fn bcpack(&self) -> Option<&BcPack> {
        self.bcpack
            .get_or_init(|| load(&self.source).map(BcPack::new))
            .as_ref()
    }

    fn bcpack_or_refuse(&self) -> Result<&BcPack, DecompressError> {
        self.bcpack().ok_or_else(|| {
            NO_TABLES.hit();
            DecompressError::Unsupported
        })
    }
}

impl Decompress for Codecs {
    fn decompress(
        &self,
        compression: Compression,
        source: &[u8],
        intermediate: usize,
        out: &mut [u8],
    ) -> Result<(), DecompressError> {
        match compression {
            Compression::Zlib => inflate_zlib(source, out)
                .map(|_| ())
                .map_err(|_| DecompressError::Invalid),
            Compression::BcPack(number) => self.bcpack_or_refuse()?.unpack(number, source, out),
            Compression::ZlibThenBcPack(number) => {
                let bcpack = self.bcpack_or_refuse()?;
                bcpack.inflate_then_unpack(number, source, intermediate, out)
            }
        }
    }
}

impl BcPack {
    fn new(tables: Tables) -> Self {
        Self {
            tables,
            work: Mutex::new(Work {
                decoder: Decoder::new(),
                intermediate: Vec::new(),
            }),
        }
    }

    fn unpack(&self, number: u8, source: &[u8], out: &mut [u8]) -> Result<(), DecompressError> {
        let format = BcFormat::from_number(number).map_err(|_| DecompressError::Invalid)?;
        let mut work = self.work.lock().unwrap_or_else(PoisonError::into_inner);
        work.decoder
            .decode(&self.tables, format, source, out)
            .map_err(|_| DecompressError::Invalid)
    }

    /// zlib into the intermediate buffer (`size` bytes at most), then
    /// `BCPack` of what it inflated to.
    fn inflate_then_unpack(
        &self,
        number: u8,
        source: &[u8],
        size: usize,
        out: &mut [u8],
    ) -> Result<(), DecompressError> {
        let format = BcFormat::from_number(number).map_err(|_| DecompressError::Invalid)?;
        if size > MAX_STAGING_BYTES {
            return Err(DecompressError::Invalid);
        }
        let mut work = self.work.lock().unwrap_or_else(PoisonError::into_inner);
        let Work {
            decoder,
            intermediate,
        } = &mut *work;
        if intermediate.len() < size {
            intermediate.resize(size, 0);
        }
        let packed = &mut intermediate[..size];
        let inflated = inflate_zlib(source, packed).map_err(|_| DecompressError::Invalid)?;
        decoder
            .decode(&self.tables, format, &packed[..inflated], out)
            .map_err(|_| DecompressError::Invalid)
    }
}

/// The tables `source` names, or `None` with a warning saying why.
fn load(source: &TablesSource) -> Option<Tables> {
    let loaded = tables_path(source).and_then(|path| {
        let tables = read_tables(&path)?;
        Ok((path, tables))
    });
    match loaded {
        Ok((path, tables)) => {
            tracing::info!(path = %path.display(), "BCPack tables loaded");
            Some(tables)
        }
        Err(why) => {
            tracing::warn!(
                "DirectStorage BCPack requests are refused: {why} (set {ENV_BCPACK_TABLES} to \
                 the table file, or put {TABLES_FILE_NAME} in the game folder)"
            );
            None
        }
    }
}

/// Why the tables could not be had.
#[derive(Debug, thiserror::Error)]
enum TablesError {
    /// Nothing names a table file.
    #[error("no BCPack table file is configured")]
    NotConfigured,
    /// The configuration, which names the game folder, did not load.
    #[error(transparent)]
    Config(#[from] vi_core::ConfigError),
    /// The file could not be read.
    #[error("{}: {source}", path.display())]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The file is far larger than a table file.
    #[error("{} holds {size} bytes, more than a table file", path.display())]
    TooLarge { path: PathBuf, size: u64 },
    /// The file is not the tables.
    #[error("{}: {source}", path.display())]
    Parse {
        path: PathBuf,
        source: vi_formats::bcpack::BcPackError,
    },
}

/// The table file `source` names.
fn tables_path(source: &TablesSource) -> Result<PathBuf, TablesError> {
    match source {
        TablesSource::File(path) => Ok(path.clone()),
        TablesSource::Absent => Err(TablesError::NotConfigured),
        TablesSource::UserFiles => {
            if let Some(path) = std::env::var_os(ENV_BCPACK_TABLES).filter(|v| !v.is_empty()) {
                return Ok(PathBuf::from(path));
            }
            let config = vi_core::Config::load()?;
            Ok(config.require_game_dir()?.join(TABLES_FILE_NAME))
        }
    }
}

/// Reads and parses the table file at `path`.
fn read_tables(path: &Path) -> Result<Tables, TablesError> {
    let failed = |source| TablesError::Read {
        path: path.to_path_buf(),
        source,
    };
    let size = std::fs::metadata(path).map_err(failed)?.len();
    if size > MAX_TABLES_FILE_BYTES {
        return Err(TablesError::TooLarge {
            path: path.to_path_buf(),
            size,
        });
    }
    let bytes = std::fs::read(path).map_err(failed)?;
    Tables::parse(&bytes).map_err(|source| TablesError::Parse {
        path: path.to_path_buf(),
        source,
    })
}

#[cfg(test)]
#[path = "codecs_tests.rs"]
mod tests;
