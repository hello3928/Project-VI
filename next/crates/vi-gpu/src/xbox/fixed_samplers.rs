//! Samplers a program's code fixes (`HostConstant::ImmediateSampler`,
//! `next/docs/shader-abi.md`, "The program's own host constants"): the
//! console sampler's four words, made once into a fixed slot of the
//! device's sampler heap, whose index the draw passes in the program's
//! host constant.
//!
//! The table holds at most [`MAX_FIXED_SAMPLERS`] distinct samplers and
//! never evicts: the title's programs fix a few dozen. Past the ceiling a
//! sampler is refused, and the draw that needs it is skipped and counted.
//! The sampler is written with no lock held; two threads making the same
//! one at once each make it, and the second gives its slot back.

use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::descriptor::host::sampler_desc;
use crate::descriptor::{CacheKind, HostSlot, SamplerWords, decode_sampler, write_sampler};
use crate::error::{GpuError, Result};
use crate::xbox::gpu::Gpu;

/// The most distinct fixed samplers; the sampler heap keeps this many
/// slots for them.
pub(crate) const MAX_FIXED_SAMPLERS: u32 = 64;

/// The fixed samplers made so far.
#[derive(Debug, Default)]
pub(crate) struct FixedSamplers {
    made: Mutex<Vec<(SamplerWords, HostSlot)>>,
}

impl FixedSamplers {
    fn made(&self) -> MutexGuard<'_, Vec<(SamplerWords, HostSlot)>> {
        self.made.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The slot of the sampler of `words`, if made.
    fn find(&self, words: &SamplerWords) -> Option<HostSlot> {
        self.made()
            .iter()
            .find(|(w, _)| w == words)
            .map(|&(_, slot)| slot)
    }

    /// How many are made.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.made().len()
    }
}

/// The host sampler heap slot of the sampler of console words `words`,
/// made on first use.
///
/// # Errors
/// [`GpuError::Full`] past [`MAX_FIXED_SAMPLERS`].
pub(crate) fn fixed_sampler(gpu: &Gpu, words: &SamplerWords) -> Result<HostSlot> {
    let table = gpu.fixed_samplers();
    if let Some(slot) = table.find(words) {
        return Ok(slot);
    }
    let full = GpuError::Full {
        what: "fixed samplers",
        ceiling: u64::from(MAX_FIXED_SAMPLERS),
    };
    let (slot, at) = {
        let mut cache = gpu.cache(CacheKind::Samplers);
        let slot = cache.claim_fixed().ok_or(full.clone())?;
        (slot, cache.cpu_handle(slot))
    };
    write_sampler(gpu.device(), &sampler_desc(&decode_sampler(words)), at);
    let mut made = table.made();
    if let Some(&(_, theirs)) = made.iter().find(|(w, _)| w == words) {
        drop(made);
        gpu.cache(CacheKind::Samplers).free_fixed(slot);
        return Ok(theirs);
    }
    if made.len() >= MAX_FIXED_SAMPLERS as usize {
        drop(made);
        gpu.cache(CacheKind::Samplers).free_fixed(slot);
        return Err(full);
    }
    made.push((*words, slot));
    Ok(slot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xbox::device::gpu_of;
    use crate::xbox::live_objects;
    use crate::xbox::testing::{device, release, serial};

    #[test]
    fn a_fixed_sampler_is_made_once_per_word_pattern() {
        let _serial = serial();
        let before = live_objects();
        let Some(device) = device() else {
            return;
        };
        // SAFETY: the live device the test holds.
        let gpu = unsafe { gpu_of(device) };
        let made = gpu.fixed_samplers().len();
        let a = fixed_sampler(gpu, &[0x0000_0001, 0, 0, 0]).unwrap();
        let b = fixed_sampler(gpu, &[0x0000_0002, 0, 0, 0]).unwrap();
        assert_ne!(a, b);
        assert_eq!(fixed_sampler(gpu, &[0x0000_0001, 0, 0, 0]).unwrap(), a);
        assert_eq!(gpu.fixed_samplers().len(), made + 2);
        release(device, 1);
        assert_eq!(live_objects(), before);
    }
}
