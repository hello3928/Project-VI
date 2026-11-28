//! The static TLS of a hand-mapped image.
//!
//! # How the title reaches its TLS
//!
//! Code compiled for static TLS reads the thread's TLS array pointer
//! (`TEB.ThreadLocalStoragePointer`, `gs:[0x58]`), indexes it with the
//! image's `_tls_index`, and finds its block there. An executable assumes
//! index 0 and often skips reading `_tls_index`. The OS loader fills that
//! array only for images it maps itself; for an image mapped by hand it has
//! no entry at all, and index 0 belongs to the host executable.
//!
//! # What this module does instead
//!
//! Each image with a TLS directory gets one Win32 TLS slot (`TlsAlloc`)
//! whose per-thread value is the address of that thread's block. Every
//! `mov r64, gs:[0x58]` in the image's executable sections is rewritten
//! (same length) into `call thunk_r`, and `thunk_r` leaves in `r` the
//! address of the calling thread's value of that slot inside its TEB
//! (`TlsSlots[i]` at `gs:[0x1480 + 8i]`, or `TlsExpansionSlots[i - 64]`).
//! To the title that address is a one-entry TLS array: `[r + 8 * 0]` is its
//! block. The image's `_tls_index` is set to 0, so code that does read it
//! indexes the same entry. Nothing in the OS's own TLS array changes, so the
//! host's TLS and other images' are untouched.
//!
//! The thunks sit in one page within `rel32` reach of the image, owned with
//! the slot by [`StaticTls`], which the mapped image owns.
//!
//! # Threads
//!
//! The OS knows nothing of the slot, so a thread has no block until the
//! runtime calls [`crate::MappedImage::attach_thread`] on it before it runs
//! title code: that allocates the block from the template (taken after
//! relocation), sets the slot and runs the TLS callbacks with
//! `DLL_PROCESS_ATTACH` or `DLL_THREAD_ATTACH`. Dropping the returned
//! [`ThreadTls`] runs them with the matching detach reason. The blocks
//! belong to the image, not to the guards (`blocks`): a block stays until
//! its thread has ended, since code that runs as a thread ends (FLS
//! callbacks) still reads it, and no block outlives its image, however its
//! thread ended. At most [`MAX_TLS_THREADS`] threads hold a block of one
//! image at once.
//! A thread that runs title code without attaching faults on its
//! first TLS access (a null block), which the crash reporter names.
//!
//! # Limits
//!
//! Only the two encodings of a direct `gs:[0x58]` load are rewritten (see
//! `patch`); code that computes the TEB offset at run time, or reads the
//! TLS array of another thread, is not covered.

mod blocks;
mod patch;

use std::ffi::c_void;
use std::marker::PhantomData;

use windows_sys::Win32::System::Threading::GetCurrentThreadId;

use crate::ImageError;
use crate::os::{AlignedBlock, PAGE_SIZE, Protection, Region, TlsSlot};
use crate::pe::{PeImage, TlsDirectory, reader::widen};
use blocks::Blocks;
use patch::{THUNK_COUNT, THUNK_SIZE, TlsLoad};

/// `DLL_PROCESS_DETACH`.
const DLL_PROCESS_DETACH: u32 = 0;
/// `DLL_PROCESS_ATTACH`.
const DLL_PROCESS_ATTACH: u32 = 1;
/// `DLL_THREAD_ATTACH`.
const DLL_THREAD_ATTACH: u32 = 2;
/// `DLL_THREAD_DETACH`.
const DLL_THREAD_DETACH: u32 = 3;
/// Highest Win32 TLS slot index plus one (64 inline, 1024 expansion).
const SLOT_LIMIT: usize = 1088;
/// Most threads that hold a block of one image at once; an attach past it
/// is refused.
pub const MAX_TLS_THREADS: usize = 4096;

/// Which notification a thread's attach stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlsAttach {
    /// The first thread of the image: callbacks hear `DLL_PROCESS_ATTACH`
    /// now and `DLL_PROCESS_DETACH` at the end.
    Process,
    /// Any later thread: `DLL_THREAD_ATTACH` and `DLL_THREAD_DETACH`.
    Thread,
}

impl TlsAttach {
    fn reasons(self) -> (u32, u32) {
        match self {
            Self::Process => (DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH),
            Self::Thread => (DLL_THREAD_ATTACH, DLL_THREAD_DETACH),
        }
    }
}

/// What setting up an image's static TLS did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlsReport {
    /// The Win32 TLS slot that holds each thread's block.
    pub slot: u32,
    /// TLS array loads rewritten into thunk calls.
    pub patched_loads: usize,
    /// Bytes of each thread's block.
    pub block_size: u32,
    /// TLS callbacks.
    pub callbacks: usize,
}

/// One image's static TLS: its slot, its thunks and its template.
#[derive(Debug)]
pub(crate) struct StaticTls {
    slot: TlsSlot,
    /// Executed by the image's patched code; freed after the image.
    _thunks: Region,
    template: Vec<u8>,
    block_size: usize,
    alignment: usize,
    image_base: usize,
    callbacks: Vec<usize>,
    report: TlsReport,
    /// Each thread's block.
    blocks: Blocks,
}

impl StaticTls {
    /// Sets up the TLS of the image in `image` (mapped, relocated, still
    /// read-write) that `pe` describes.
    pub(crate) fn install(
        image: &mut Region,
        pe: &PeImage<'_>,
        directory: &TlsDirectory,
    ) -> Result<Self, ImageError> {
        let slot = TlsSlot::allocate()?;
        let thunks = make_thunks(image, slot.index())?;
        let patched_loads = patch_loads(image, pe, thunks.base())?;
        let bytes = image.bytes_mut();
        let index = widen(directory.index.0);
        bytes
            .get_mut(index..index + 4)
            .ok_or(ImageError::Pe(crate::PeError::OutOfBounds {
                what: "TLS index",
                rva: directory.index.0,
            }))?
            .copy_from_slice(&0u32.to_le_bytes());
        let start = widen(directory.template.0);
        let template = bytes
            .get(start..start + widen(directory.template_size))
            .ok_or(ImageError::Pe(crate::PeError::OutOfBounds {
                what: "TLS template",
                rva: directory.template.0,
            }))?
            .to_vec();
        let base = image.base();
        let callbacks = directory
            .callbacks
            .iter()
            .map(|rva| base + widen(rva.0))
            .collect();
        let report = TlsReport {
            slot: slot.index(),
            patched_loads,
            block_size: directory.block_size(),
            callbacks: directory.callbacks.len(),
        };
        Ok(Self {
            slot,
            _thunks: thunks,
            template,
            block_size: widen(directory.block_size()),
            alignment: widen(directory.alignment),
            image_base: base,
            callbacks,
            report,
            blocks: Blocks::default(),
        })
    }

    pub(crate) fn report(&self) -> TlsReport {
        self.report
    }

    /// Threads that hold a block now, including any that ended and are not
    /// freed yet.
    pub(crate) fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Gives the calling thread a fresh block in the slot; its id and the
    /// block.
    fn install_block(&self) -> Result<(u32, *mut u8), ImageError> {
        if self.blocks.is_attached() {
            return Err(ImageError::AlreadyAttached);
        }
        // SAFETY: no arguments.
        let thread = unsafe { GetCurrentThreadId() };
        let block = self.blocks.attach(self.new_block()?)?;
        if let Err(error) = self.slot.set(block.cast::<c_void>()) {
            self.blocks.forget(thread);
            return Err(error);
        }
        Ok((thread, block))
    }

    /// A fresh block from the template.
    fn new_block(&self) -> Result<AlignedBlock, ImageError> {
        let mut block = AlignedBlock::zeroed(self.block_size, self.alignment)?;
        if let Some(head) = block.bytes_mut().get_mut(..self.template.len()) {
            head.copy_from_slice(&self.template);
        }
        Ok(block)
    }

    /// Gives the calling thread its block and runs the callbacks.
    ///
    /// # Safety
    /// Runs title code: the image's imports are bound, and it stays mapped
    /// while the returned guard lives.
    pub(crate) unsafe fn attach(&self, attach: TlsAttach) -> Result<ThreadTls<'_>, ImageError> {
        let (thread, block) = self.install_block()?;
        let (on_attach, _) = attach.reasons();
        // SAFETY: forwarded from the caller.
        unsafe { self.run_callbacks(on_attach) };
        Ok(ThreadTls {
            tls: Some(self),
            block: Some(block),
            thread,
            attach,
            _same_thread: PhantomData,
        })
    }

    /// Gives the calling thread its block and runs the callbacks with the
    /// attach reason, for the rest of the thread's life: no guard detaches
    /// it, and its block goes when the thread has ended. For a DLL loaded
    /// at run time, whose loading thread holds no guard of it.
    ///
    /// # Safety
    /// As [`Self::attach`], and the image stays mapped while the thread
    /// runs its code.
    pub(crate) unsafe fn attach_for_life(&self, attach: TlsAttach) -> Result<(), ImageError> {
        self.install_block()?;
        let (on_attach, _) = attach.reasons();
        // SAFETY: forwarded from the caller.
        unsafe { self.run_callbacks(on_attach) };
        Ok(())
    }

    /// Gives another running thread, `thread` (its id and a handle to it),
    /// a block from the template without running callbacks, as the OS
    /// loader does for the threads that already run when it loads a DLL.
    pub(crate) fn give(
        &self,
        thread: u32,
        handle: windows_sys::Win32::Foundation::HANDLE,
    ) -> Result<(), ImageError> {
        let owned = blocks::duplicate(handle)?;
        let block = self.blocks.adopt(thread, owned, self.new_block()?)?;
        if let Err(error) = self.slot.set_for(handle, block.cast::<c_void>()) {
            self.blocks.forget(thread);
            return Err(error);
        }
        Ok(())
    }

    /// # Safety
    /// See [`Self::attach`].
    unsafe fn run_callbacks(&self, reason: u32) {
        type Callback = unsafe extern "system" fn(*mut c_void, u32, *mut c_void);
        for &address in &self.callbacks {
            // SAFETY: `address` is a TLS callback of the mapped image, which
            // has the TLS callback signature.
            let callback = unsafe { std::mem::transmute::<*const (), Callback>(address as _) };
            // SAFETY: forwarded from the caller; arguments as the loader passes them.
            unsafe { callback(self.image_base as *mut c_void, reason, std::ptr::null_mut()) };
        }
    }
}

/// Writes the 16 thunks into a page near the image and seals it.
fn make_thunks(image: &Region, slot: u32) -> Result<Region, ImageError> {
    let mut thunks = Region::commit_near(image.base(), image.base() + image.len(), PAGE_SIZE)?;
    let bytes = thunks.bytes_mut();
    for register in 0..THUNK_COUNT {
        let code = u8::try_from(register)
            .ok()
            .and_then(|register| patch::encode_thunk(register, slot))
            .ok_or(ImageError::TooMany {
                what: "Win32 TLS slot index",
                max: SLOT_LIMIT,
            })?;
        let at = register * THUNK_SIZE;
        if let Some(target) = bytes.get_mut(at..at + THUNK_SIZE) {
            target.copy_from_slice(&code);
        }
    }
    thunks.protect(0, PAGE_SIZE, Protection::ExecuteRead)?;
    thunks.flush_instructions();
    Ok(thunks)
}

/// Rewrites every TLS array load in the executable sections; returns how many.
fn patch_loads(image: &mut Region, pe: &PeImage<'_>, thunks: usize) -> Result<usize, ImageError> {
    let base = image.base();
    let bytes = image.bytes_mut();
    let mut loads: Vec<TlsLoad> = Vec::new();
    let mut total = 0;
    for section in pe.sections().iter().filter(|s| s.is_executable()) {
        let start = widen(section.rva.0);
        let Some(code) = bytes.get_mut(start..start + widen(section.virtual_size)) else {
            continue;
        };
        loads.clear();
        patch::find_loads(code, &mut loads)?;
        for load in &loads {
            let site = base + start + load.offset;
            let thunk = thunks + usize::from(load.register) * THUNK_SIZE;
            let call = patch::encode_call(load, site, thunk).ok_or(ImageError::NoRoomNearImage)?;
            if let (Some(target), Some(source)) = (
                code.get_mut(load.offset..load.offset + load.len),
                call.get(..load.len),
            ) {
                target.copy_from_slice(source);
            }
        }
        total += loads.len();
    }
    Ok(total)
}

/// A thread's attachment to an image's static TLS. Dropping it runs the
/// TLS callbacks with the detach reason; the thread's block stays until
/// the thread has ended. It stays on the thread that made it.
#[derive(Debug)]
#[must_use = "dropping it detaches the thread at once"]
pub struct ThreadTls<'a> {
    tls: Option<&'a StaticTls>,
    /// The thread's block, owned by the image's table.
    block: Option<*mut u8>,
    thread: u32,
    attach: TlsAttach,
    _same_thread: PhantomData<*const ()>,
}

impl ThreadTls<'_> {
    /// The guard for an image without static TLS: it does nothing.
    pub(crate) fn none(attach: TlsAttach) -> Self {
        Self {
            tls: None,
            block: None,
            thread: 0,
            attach,
            _same_thread: PhantomData,
        }
    }

    /// The calling thread's TLS block, if the image has static TLS.
    #[must_use]
    pub fn block(&self) -> Option<*mut u8> {
        self.block
    }
}

impl Drop for ThreadTls<'_> {
    fn drop(&mut self) {
        let Some(tls) = self.tls else { return };
        let (_, on_detach) = self.attach.reasons();
        // SAFETY: `attach` established that title code may run, and the
        // borrow keeps the image mapped.
        unsafe { tls.run_callbacks(on_detach) };
        // The slot keeps the block for what runs as the thread ends.
        tls.blocks.detach(self.thread);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `push r; call thunk; mov rax, r; pop r; ret` (no push for rax).
    fn probe(register: u8, call_at: usize, thunk: usize) -> Vec<u8> {
        let (high, low) = (register >> 3, register & 7);
        let rex_b = |op: u8| if high == 1 { vec![0x41, op] } else { vec![op] };
        let mut code = Vec::new();
        if register != 0 {
            code.extend(rex_b(0x50 | low));
        }
        let site = call_at + code.len();
        let rel = i64::try_from(thunk).unwrap() - i64::try_from(site + 5).unwrap();
        let rel = i32::try_from(rel).unwrap();
        code.push(0xE8);
        code.extend(rel.to_le_bytes());
        code.extend([0x48 | high << 2, 0x89, 0xC0 | low << 3]);
        if register != 0 {
            code.extend(rex_b(0x58 | low));
        }
        code.push(0xC3);
        code
    }

    #[test]
    fn every_thunk_yields_the_address_of_the_slot_value() {
        let slot = TlsSlot::allocate().unwrap();
        slot.set(std::ptr::dangling()).unwrap();
        let mut anchor = Region::commit(PAGE_SIZE).unwrap();
        let thunks = make_thunks(&anchor, slot.index()).unwrap();
        let mut offsets = Vec::new();
        let bytes = anchor.bytes_mut();
        for register in (0..16u8).filter(|&r| r != 4) {
            let at = usize::from(register) * 64;
            let thunk = thunks.base() + usize::from(register) * THUNK_SIZE;
            let code = probe(register, bytes.as_ptr() as usize + at, thunk);
            bytes[at..at + code.len()].copy_from_slice(&code);
            offsets.push((register, at));
        }
        anchor
            .protect(0, PAGE_SIZE, Protection::ExecuteRead)
            .unwrap();
        anchor.flush_instructions();
        for (register, at) in offsets {
            // SAFETY: the page holds the probe written above, now executable.
            let run = unsafe {
                std::mem::transmute::<usize, extern "system" fn() -> *const *mut c_void>(
                    anchor.base() + at,
                )
            };
            let address = run();
            // SAFETY: the thunk returned the address of the calling thread's
            // value of the slot, inside its TEB.
            let value = unsafe { address.read() };
            assert_eq!(value, slot.get(), "register {register}");
        }
        slot.set(std::ptr::null()).unwrap();
    }
}
