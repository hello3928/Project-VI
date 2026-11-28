//! The TLS directory (`IMAGE_TLS_DIRECTORY64`): the template each thread's
//! copy of the image's static TLS starts from, how much zero fill follows
//! it, where `_tls_index` lives, and the TLS callbacks.
//!
//! The directory holds virtual addresses at the preferred base; they are
//! turned into RVAs here, so they stay right wherever the image is mapped.

use super::reader::{u32_at, u64_at};
use super::{DirectoryEntry, PeImage, Rva, Va};
use crate::PeError;

/// Most TLS callbacks walked before the terminating zero.
pub const MAX_TLS_CALLBACKS: usize = 1024;
/// Largest TLS template plus zero fill accepted.
pub const MAX_TLS_SIZE: u32 = 16 << 20;
/// Size of `IMAGE_TLS_DIRECTORY64`.
const TLS_DIRECTORY_SIZE: usize = 40;
/// Alignment used when the directory states none.
const DEFAULT_ALIGNMENT: u32 = 8;

/// A parsed TLS directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlsDirectory {
    /// Where the directory itself is.
    pub directory: Rva,
    /// Where the template starts (meaningless when `template_size` is 0).
    pub template: Rva,
    /// Bytes of template.
    pub template_size: u32,
    /// Zero bytes after the template.
    pub zero_fill: u32,
    /// The image's `_tls_index`, which the loader writes.
    pub index: Rva,
    /// Alignment of each thread's block, from the directory's
    /// characteristics (a power of two, at least 8).
    pub alignment: u32,
    /// The callbacks, in call order.
    pub callbacks: Vec<Rva>,
}

impl TlsDirectory {
    /// Bytes of each thread's block: the template and the zero fill.
    #[must_use]
    pub fn block_size(&self) -> u32 {
        self.template_size.saturating_add(self.zero_fill)
    }
}

pub(crate) fn parse(pe: &PeImage<'_>) -> Result<Option<TlsDirectory>, PeError> {
    let Some(directory) = pe.directory(DirectoryEntry::Tls) else {
        return Ok(None);
    };
    let raw = pe.read(directory.rva, TLS_DIRECTORY_SIZE, "TLS directory")?;
    let va = |offset| Va(u64_at(raw, offset).unwrap_or(0));
    let (start, end, index, callbacks) = (va(0), va(8), va(16), va(24));
    let zero_fill = u32_at(raw, 32).unwrap_or(0);
    let characteristics = u32_at(raw, 36).unwrap_or(0);
    let (template, template_size) = template(pe, start, end)?;
    if template_size
        .checked_add(zero_fill)
        .is_none_or(|size| size > MAX_TLS_SIZE)
    {
        return Err(PeError::TooMany {
            what: "TLS bytes",
            max: super::reader::widen(MAX_TLS_SIZE),
        });
    }
    let index = pe.va_to_rva(index, "TLS index address")?;
    if !pe.in_image(index, 4) {
        return Err(PeError::OutOfBounds {
            what: "TLS index",
            rva: index.0,
        });
    }
    Ok(Some(TlsDirectory {
        directory: directory.rva,
        template,
        template_size,
        zero_fill,
        index,
        alignment: alignment(characteristics)?,
        callbacks: parse_callbacks(pe, callbacks)?,
    }))
}

fn template(pe: &PeImage<'_>, start: Va, end: Va) -> Result<(Rva, u32), PeError> {
    if start == end {
        return Ok((Rva(0), 0));
    }
    let start_rva = pe.va_to_rva(start, "TLS template start")?;
    let size = end
        .0
        .checked_sub(start.0)
        .and_then(|n| u32::try_from(n).ok());
    let size = size.ok_or(PeError::Malformed {
        what: "TLS template end",
    })?;
    if !pe.in_image(start_rva, size) {
        return Err(PeError::OutOfBounds {
            what: "TLS template",
            rva: start_rva.0,
        });
    }
    Ok((start_rva, size))
}

/// `IMAGE_SCN_ALIGN_*` in bits 20..24: value `n` means `2^(n-1)` bytes.
fn alignment(characteristics: u32) -> Result<u32, PeError> {
    let code = (characteristics >> 20) & 0xF;
    match code {
        0 => Ok(DEFAULT_ALIGNMENT),
        1..=14 => Ok((1u32 << (code - 1)).max(DEFAULT_ALIGNMENT)),
        _ => Err(PeError::Malformed {
            what: "TLS alignment",
        }),
    }
}

fn parse_callbacks(pe: &PeImage<'_>, array: Va) -> Result<Vec<Rva>, PeError> {
    if array.0 == 0 {
        return Ok(Vec::new());
    }
    let array = pe.va_to_rva(array, "TLS callback array")?;
    let mut callbacks = Vec::new();
    for index in 0..MAX_TLS_CALLBACKS {
        let offset = u32::try_from(index * 8).unwrap_or(u32::MAX);
        let at = array.checked_add(offset).ok_or(PeError::Malformed {
            what: "TLS callback array",
        })?;
        let callback = pe.read_u64(at, "TLS callback array")?;
        if callback == 0 {
            return Ok(callbacks);
        }
        callbacks.push(pe.va_to_rva(Va(callback), "TLS callback")?);
    }
    Err(PeError::TooMany {
        what: "TLS callbacks",
        max: MAX_TLS_CALLBACKS,
    })
}
