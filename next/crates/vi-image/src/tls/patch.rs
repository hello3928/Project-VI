//! Finding the title's loads of the thread's TLS array pointer and encoding
//! their replacements. Pure byte work, so it is tested without mapping.
//!
//! The loads are found by byte pattern, not by decoding: the 9-byte
//! `mov r64, gs:[0x58]` (`65 REX.W 8B ModRM(00,reg,100) SIB(25) 58 00 00 00`)
//! and the 11-byte `mov rax, gs:[0x58]` (`65 48 A1` and a 64-bit offset).
//! A pattern match inside other bytes would be patched wrongly; in the title
//! every one of the pattern's hits is an instruction start (checked against
//! a full disassembly when the first runtime was written), and the count of
//! patched loads is reported so a new build that differs shows up.

use crate::ImageError;

/// Length of `mov r64, gs:[0x58]` with a ModRM/SIB absolute address.
const MODRM_LOAD_LEN: usize = 9;
/// Length of `mov rax, gs:[0x58]` with a 64-bit offset (`A1`).
const MOFFS_LOAD_LEN: usize = 11;
/// Bytes per thunk; one thunk per general-purpose register.
pub(crate) const THUNK_SIZE: usize = 32;
/// Number of general-purpose registers, so of thunks.
pub(crate) const THUNK_COUNT: usize = 16;
/// Most loads patched in one image.
pub(crate) const MAX_TLS_LOADS: usize = 1 << 20;

/// `TEB.NtTib.Self` on x64.
const TEB_SELF: u32 = 0x30;
/// `TEB.TlsSlots`: the first 64 Win32 TLS slots, inline in the TEB.
const TEB_TLS_SLOTS: u32 = 0x1480;
/// `TEB.TlsExpansionSlots`: pointer to slots 64 and up.
const TEB_TLS_EXPANSION_SLOTS: u32 = 0x1780;
/// Inline slots (`TLS_MINIMUM_AVAILABLE`).
const INLINE_SLOTS: u32 = 64;
/// Expansion slots (`TLS_EXPANSION_SLOTS`).
const EXPANSION_SLOTS: u32 = 1024;
/// Register number of `rsp`, which a load never targets.
const RSP: u8 = 4;

/// One load found in code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TlsLoad {
    /// Where it starts, from the start of the scanned bytes.
    pub(crate) offset: usize,
    /// The register it loads (0 = rax ... 15 = r15).
    pub(crate) register: u8,
    /// Its length in bytes.
    pub(crate) len: usize,
}

/// The load starting at `code[0]`, if there is one.
fn load_at(code: &[u8]) -> Option<(u8, usize)> {
    match code {
        [0x65, rex, 0x8B, modrm, 0x25, 0x58, 0, 0, 0, ..] if rex & 0xF8 == 0x48 => {
            let register = ((modrm >> 3) & 7) | ((rex & 4) << 1);
            (modrm & 0xC7 == 0x04 && register != RSP).then_some((register, MODRM_LOAD_LEN))
        }
        [0x65, 0x48, 0xA1, 0x58, 0, 0, 0, 0, 0, 0, 0, ..] => Some((0, MOFFS_LOAD_LEN)),
        _ => None,
    }
}

/// Appends every load in `code` to `loads`, in order and not overlapping.
pub(crate) fn find_loads(code: &[u8], loads: &mut Vec<TlsLoad>) -> Result<(), ImageError> {
    let mut at = 0;
    // Bounded by `code.len()`: each pass advances `at` by at least one.
    while let Some(rest) = code.get(at..).filter(|rest| rest.len() >= MODRM_LOAD_LEN) {
        let Some((register, len)) = load_at(rest) else {
            at += 1;
            continue;
        };
        if loads.len() >= MAX_TLS_LOADS {
            return Err(ImageError::TooMany {
                what: "TLS array loads",
                max: MAX_TLS_LOADS,
            });
        }
        loads.push(TlsLoad {
            offset: at,
            register,
            len,
        });
        at += len;
    }
    Ok(())
}

/// The replacement for a load at address `site`: `call thunk` padded with a
/// multi-byte `nop` to the load's length.
pub(crate) fn encode_call(load: &TlsLoad, site: usize, thunk: usize) -> Option<[u8; 11]> {
    let next = site.checked_add(5)?;
    let displacement = i64::try_from(thunk).ok()? - i64::try_from(next).ok()?;
    let displacement = i32::try_from(displacement).ok()?;
    let mut code = [0u8; 11];
    code[0] = 0xE8;
    code[1..5].copy_from_slice(&displacement.to_le_bytes());
    let nop: &[u8] = match load.len {
        MODRM_LOAD_LEN => &[0x0F, 0x1F, 0x40, 0x00],
        MOFFS_LOAD_LEN => &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
        _ => return None,
    };
    code.get_mut(5..5 + nop.len())?.copy_from_slice(nop);
    Some(code)
}

/// The thunk that leaves in `register` the address of Win32 TLS slot `slot`
/// of the calling thread, then returns. Flags are untouched, like the load
/// it stands in for. `None` for a slot past the expansion slots.
pub(crate) fn encode_thunk(register: u8, slot: u32) -> Option<[u8; THUNK_SIZE]> {
    let (teb_field, index) = if slot < INLINE_SLOTS {
        (TEB_SELF, slot)
    } else if slot < INLINE_SLOTS + EXPANSION_SLOTS {
        (TEB_TLS_EXPANSION_SLOTS, slot - INLINE_SLOTS)
    } else {
        return None;
    };
    let displacement = if teb_field == TEB_SELF {
        TEB_TLS_SLOTS + index * 8
    } else {
        index * 8
    };
    let (high, low) = (register >> 3, register & 7);
    let mut code = [0xCC_u8; THUNK_SIZE];
    // mov r64, gs:[teb_field]
    code[..5].copy_from_slice(&[0x65, 0x48 | high << 2, 0x8B, low << 3 | 4, 0x25]);
    code[5..9].copy_from_slice(&teb_field.to_le_bytes());
    // lea r64, [r64 + displacement]
    code[9..12].copy_from_slice(&[0x48 | high << 2 | high, 0x8D, 0x80 | low << 3 | low]);
    let mut at = 12;
    if low == RSP {
        code[at] = 0x24; // SIB: base only, for rsp/r12
        at += 1;
    }
    code[at..at + 4].copy_from_slice(&displacement.to_le_bytes());
    code[at + 4] = 0xC3;
    Some(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn modrm_load(rex: u8, register: u8) -> [u8; 9] {
        [
            0x65,
            rex,
            0x8B,
            (register & 7) << 3 | 4,
            0x25,
            0x58,
            0,
            0,
            0,
        ]
    }

    #[test]
    fn loads_into_every_register_but_rsp_are_found() {
        for register in 0..16u8 {
            let rex = 0x48 | ((register >> 3) << 2);
            let mut code = vec![0x90];
            code.extend(modrm_load(rex, register));
            code.push(0xC3);
            let mut loads = Vec::new();
            find_loads(&code, &mut loads).unwrap();
            if register == RSP {
                assert!(loads.is_empty());
            } else {
                assert_eq!(
                    loads,
                    [TlsLoad {
                        offset: 1,
                        register,
                        len: 9
                    }]
                );
            }
        }
    }

    #[test]
    fn the_moffs_form_and_back_to_back_loads_are_found() {
        let mut code = vec![0x65, 0x48, 0xA1, 0x58, 0, 0, 0, 0, 0, 0, 0];
        code.extend(modrm_load(0x4C, 9));
        let mut loads = Vec::new();
        find_loads(&code, &mut loads).unwrap();
        assert_eq!(
            loads,
            [
                TlsLoad {
                    offset: 0,
                    register: 0,
                    len: 11
                },
                TlsLoad {
                    offset: 11,
                    register: 9,
                    len: 9
                },
            ]
        );
    }

    #[test]
    fn near_misses_are_not_loads() {
        let cases: [&[u8]; 4] = [
            &[0x65, 0x48, 0x8B, 0x04, 0x25, 0x60, 0, 0, 0], // gs:[0x60]
            &[0x64, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0], // fs:
            &[0x65, 0x40, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0], // 32-bit
            &[0x65, 0x48, 0x8B, 0x44, 0x25, 0x58, 0, 0, 0], // disp8 form
        ];
        for code in cases {
            let mut loads = Vec::new();
            find_loads(code, &mut loads).unwrap();
            assert!(loads.is_empty(), "{code:02x?}");
        }
    }

    #[test]
    fn a_call_keeps_the_load_length_and_reaches_its_thunk() {
        let load = TlsLoad {
            offset: 0,
            register: 0,
            len: 9,
        };
        let code = encode_call(&load, 0x1000, 0x2000).unwrap();
        assert_eq!(code[0], 0xE8);
        assert_eq!(
            i32::from_le_bytes(code[1..5].try_into().unwrap()),
            0x2000 - 0x1005
        );
        assert_eq!(&code[5..9], &[0x0F, 0x1F, 0x40, 0x00]);
        assert!(
            encode_call(&load, 0, 1 << 40).is_none(),
            "out of rel32 reach"
        );
    }

    #[test]
    fn thunks_address_inline_and_expansion_slots() {
        let inline = encode_thunk(0, 3).unwrap();
        assert_eq!(&inline[..9], &[0x65, 0x48, 0x8B, 0x04, 0x25, 0x30, 0, 0, 0]);
        assert_eq!(&inline[9..17], &[0x48, 0x8D, 0x80, 0x98, 0x14, 0, 0, 0xC3]);
        let r12 = encode_thunk(12, 70).unwrap();
        assert_eq!(&r12[..9], &[0x65, 0x4C, 0x8B, 0x24, 0x25, 0x80, 0x17, 0, 0]);
        assert_eq!(&r12[9..18], &[0x4D, 0x8D, 0xA4, 0x24, 0x30, 0, 0, 0, 0xC3]);
        assert!(encode_thunk(0, INLINE_SLOTS + EXPANSION_SLOTS).is_none());
    }
}
