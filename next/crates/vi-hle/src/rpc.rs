//! `rpcrt4.dll`: the UUID calls a title loads the RPC runtime for.
//!
//! **The console's contract.** The RPC runtime makes UUIDs
//! (`UuidCreate`, `UuidCreateSequential`, `UuidCreateNil`), converts them
//! to and from text (`UuidToString*`, `UuidFromString*`; the text form is
//! `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`, braces allowed on input) and
//! compares them; strings it hands out are freed with `RpcStringFree*`.
//! Grand Theft Auto VI loads the DLL at run time for `UuidCreate` alone.
//!
//! **What we do.** The DLL is a pseudo module ([`crate::process`]'s
//! loader calls) with these calls only: the host's own runtime is not
//! loaded, since it would give the title network paths (named pipes, TCP
//! endpoints) outside [`crate::net`]. UUIDs are version 4, random from the
//! host's system generator. A sequential UUID is random as well: on
//! Windows it carries a network card's address, which a title must not
//! learn about the machine. Strings carry their length before them, so
//! either free releases them, and they are counted ([`strings_alive`]).
//!
//! **What is unknown.** Nothing the title uses.

use std::sync::atomic::{AtomicUsize, Ordering};

use windows_sys::Win32::Security::Cryptography::{
    BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptGenRandom,
};

use crate::boundary::{TitleStr, guard};
use crate::com::{Guid, read_in, write_out};

/// `RPC_S_OK`.
pub(crate) const RPC_S_OK: i32 = 0;
/// `RPC_S_INVALID_STRING_UUID`.
pub(crate) const RPC_S_INVALID_STRING_UUID: i32 = 1705;
/// `RPC_S_OUT_OF_MEMORY`.
pub(crate) const RPC_S_OUT_OF_MEMORY: i32 = 14;
/// `RPC_S_INVALID_ARG`.
pub(crate) const RPC_S_INVALID_ARG: i32 = 87;

/// The length of a UUID's text, without a terminator.
const TEXT_LEN: usize = 36;

/// The nil UUID.
const NIL: Guid = Guid {
    data1: 0,
    data2: 0,
    data3: 0,
    data4: [0; 8],
};

/// Strings handed out and not yet freed.
static STRINGS: AtomicUsize = AtomicUsize::new(0);

/// Strings handed to the title and not yet freed.
#[must_use]
pub fn strings_alive() -> usize {
    STRINGS.load(Ordering::Relaxed)
}

/// A version 4 UUID from 16 random bytes.
fn version_4(mut bytes: [u8; 16]) -> Guid {
    // The third group's high nibble is the version, the fourth's high bits
    // the variant.
    bytes[7] = (bytes[7] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    Guid {
        data1: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        data2: u16::from_le_bytes([bytes[4], bytes[5]]),
        data3: u16::from_le_bytes([bytes[6], bytes[7]]),
        data4: [
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ],
    }
}

/// 16 bytes from the host's system generator.
fn random() -> Option<[u8; 16]> {
    let mut bytes = [0_u8; 16];
    // SAFETY: our buffer of 16 bytes and the system's preferred generator.
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            bytes.as_mut_ptr(),
            16,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    (status >= 0).then_some(bytes)
}

/// Writes a new random UUID to `uuid`.
///
/// # Safety
///
/// `uuid` is null or room for a UUID.
unsafe fn create(uuid: *mut Guid) -> i32 {
    if uuid.is_null() {
        return RPC_S_INVALID_ARG;
    }
    let Some(bytes) = random() else {
        return RPC_S_OUT_OF_MEMORY;
    };
    // SAFETY: the caller's promise; checked non-null.
    unsafe { write_out(uuid, version_4(bytes)) };
    RPC_S_OK
}

/// `UuidCreate(UUID*)`.
///
/// # Safety
///
/// `uuid` is null or room for a UUID.
pub(crate) unsafe extern "system" fn uuid_create(uuid: *mut Guid) -> i32 {
    // SAFETY: the caller's promise.
    guard("UuidCreate", RPC_S_OUT_OF_MEMORY, || unsafe {
        create(uuid)
    })
}

/// `UuidCreateSequential(UUID*)`: random, as [`uuid_create`].
///
/// # Safety
///
/// As [`uuid_create`].
pub(crate) unsafe extern "system" fn uuid_create_sequential(uuid: *mut Guid) -> i32 {
    // SAFETY: the caller's promise.
    guard("UuidCreateSequential", RPC_S_OUT_OF_MEMORY, || unsafe {
        create(uuid)
    })
}

/// `UuidCreateNil(UUID*)`.
///
/// # Safety
///
/// As [`uuid_create`].
pub(crate) unsafe extern "system" fn uuid_create_nil(uuid: *mut Guid) -> i32 {
    guard("UuidCreateNil", RPC_S_INVALID_ARG, || {
        // SAFETY: the caller's promise.
        if unsafe { write_out(uuid, NIL) } {
            RPC_S_OK
        } else {
            RPC_S_INVALID_ARG
        }
    })
}

/// The text of `uuid`, lower case.
pub(crate) fn format(uuid: &Guid) -> [u8; TEXT_LEN] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let d = uuid.data4;
    let groups: [(usize, u64, usize); 11] = [
        (0, u64::from(uuid.data1), 8),
        (9, u64::from(uuid.data2), 4),
        (14, u64::from(uuid.data3), 4),
        (19, u64::from(d[0]), 2),
        (21, u64::from(d[1]), 2),
        (24, u64::from(d[2]), 2),
        (26, u64::from(d[3]), 2),
        (28, u64::from(d[4]), 2),
        (30, u64::from(d[5]), 2),
        (32, u64::from(d[6]), 2),
        (34, u64::from(d[7]), 2),
    ];
    let mut text = [b'-'; TEXT_LEN];
    for (at, value, digits) in groups {
        for i in 0..digits {
            let nibble = (value >> (4 * (digits - 1 - i))) & 0xF;
            text[at + i] = HEX[usize::try_from(nibble).unwrap_or(0)];
        }
    }
    text
}

/// The UUID in `text`: 32 hex digits with dashes where the text form has
/// them, braces allowed around it.
pub(crate) fn parse(text: &[u16]) -> Option<Guid> {
    let inner = match text {
        [open, inner @ .., close] if *open == u16::from(b'{') && *close == u16::from(b'}') => inner,
        _ => text,
    };
    if inner.len() != TEXT_LEN {
        return None;
    }
    let mut bytes = [0_u8; 16];
    let mut nibbles = 0;
    for (at, &unit) in inner.iter().enumerate() {
        if [8, 13, 18, 23].contains(&at) {
            if unit != u16::from(b'-') {
                return None;
            }
            continue;
        }
        let digit = char::from_u32(u32::from(unit))?.to_digit(16)?;
        let digit = u8::try_from(digit).ok()?;
        bytes[nibbles / 2] |= digit << (4 * (1 - nibbles % 2));
        nibbles += 1;
    }
    // The text is the fields in big-endian order.
    Some(Guid {
        data1: u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        data2: u16::from_be_bytes([bytes[4], bytes[5]]),
        data3: u16::from_be_bytes([bytes[6], bytes[7]]),
        data4: [
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ],
    })
}

/// Writes the parse of `text` to `uuid`; a null `text` is the nil UUID.
///
/// # Safety
///
/// `uuid` is null or room for a UUID.
unsafe fn from_string(text: Option<Vec<u16>>, uuid: *mut Guid) -> i32 {
    if uuid.is_null() {
        return RPC_S_INVALID_ARG;
    }
    let parsed = match text {
        None => Some(NIL),
        Some(text) => parse(&text),
    };
    match parsed {
        Some(parsed) => {
            // SAFETY: the caller's promise; checked non-null.
            unsafe { write_out(uuid, parsed) };
            RPC_S_OK
        }
        None => RPC_S_INVALID_STRING_UUID,
    }
}

/// `UuidFromStringA(RPC_CSTR, UUID*)`.
///
/// # Safety
///
/// `text` is null or NUL-terminated; `uuid` is null or room for a UUID.
pub(crate) unsafe extern "system" fn uuid_from_string_a(text: *const u8, uuid: *mut Guid) -> i32 {
    guard("UuidFromStringA", RPC_S_INVALID_STRING_UUID, || {
        // SAFETY: the caller's promise.
        let text = unsafe { TitleStr::narrow(text) };
        let Ok(text) = text.read() else {
            return RPC_S_INVALID_STRING_UUID;
        };
        let text = text.map(|bytes| bytes.iter().map(|&b| u16::from(b)).collect());
        // SAFETY: the caller's promise.
        unsafe { from_string(text, uuid) }
    })
}

/// `UuidFromStringW(RPC_WSTR, UUID*)`.
///
/// # Safety
///
/// As [`uuid_from_string_a`], for a wide string.
pub(crate) unsafe extern "system" fn uuid_from_string_w(text: *const u16, uuid: *mut Guid) -> i32 {
    guard("UuidFromStringW", RPC_S_INVALID_STRING_UUID, || {
        // SAFETY: the caller's promise.
        let text = unsafe { TitleStr::wide(text) };
        let Ok(text) = text.read() else {
            return RPC_S_INVALID_STRING_UUID;
        };
        // SAFETY: the caller's promise.
        unsafe { from_string(text.map(<[u16]>::to_vec), uuid) }
    })
}

/// A string for the title: its byte length, then `bytes`. Only
/// [`free_string`] gives it back.
fn allocate(bytes: &[u8]) -> *mut u8 {
    let mut block = vec![0_u8; 8 + bytes.len()].into_boxed_slice();
    block[..8].copy_from_slice(&u64::try_from(bytes.len()).unwrap_or(u64::MAX).to_le_bytes());
    block[8..].copy_from_slice(bytes);
    STRINGS.fetch_add(1, Ordering::Relaxed);
    let base = Box::into_raw(block).cast::<u8>();
    base.wrapping_add(8)
}

/// Frees a string [`allocate`] made, through the title's pointer variable,
/// and nulls it.
///
/// # Safety
///
/// `string` is null or points at null or at a string of ours not freed.
unsafe fn free_string(string: *mut *mut u8) {
    // SAFETY: the caller's promise.
    let Some(text) = (unsafe { read_in(string) }) else {
        return;
    };
    if text.is_null() {
        return;
    }
    let base = text.wrapping_sub(8);
    // SAFETY: `allocate` put the length in the 8 bytes before the text.
    let len = unsafe { base.cast::<u64>().read_unaligned() };
    let Ok(len) = usize::try_from(len) else {
        return;
    };
    let block = std::ptr::slice_from_raw_parts_mut(base, 8 + len);
    // SAFETY: the boxed slice `allocate` made, of this length, freed once.
    drop(unsafe { Box::from_raw(block) });
    STRINGS.fetch_sub(1, Ordering::Relaxed);
    // SAFETY: the caller's pointer variable.
    unsafe { write_out(string, std::ptr::null_mut()) };
}

/// Writes the text of `uuid` as a new string through `out`, in `width`
/// bytes per character.
///
/// # Safety
///
/// `uuid` is null or a UUID; `out` is null or room for a pointer.
unsafe fn to_string(uuid: *const Guid, out: *mut *mut u8, width: usize) -> i32 {
    // SAFETY: the caller's promise.
    let Some(uuid) = (unsafe { read_in(uuid) }) else {
        return RPC_S_INVALID_ARG;
    };
    if out.is_null() {
        return RPC_S_INVALID_ARG;
    }
    let text = format(&uuid);
    let bytes: Vec<u8> = text
        .iter()
        .chain(&[0])
        .flat_map(|&b| [b, 0].into_iter().take(width))
        .collect();
    // SAFETY: the caller's promise; checked non-null.
    unsafe { write_out(out, allocate(&bytes)) };
    RPC_S_OK
}

/// `UuidToStringA(const UUID*, RPC_CSTR*)`.
///
/// # Safety
///
/// As `to_string`.
pub(crate) unsafe extern "system" fn uuid_to_string_a(uuid: *const Guid, out: *mut *mut u8) -> i32 {
    // SAFETY: the caller's promise.
    guard("UuidToStringA", RPC_S_OUT_OF_MEMORY, || unsafe {
        to_string(uuid, out, 1)
    })
}

/// `UuidToStringW(const UUID*, RPC_WSTR*)`.
///
/// # Safety
///
/// As `to_string`.
pub(crate) unsafe extern "system" fn uuid_to_string_w(uuid: *const Guid, out: *mut *mut u8) -> i32 {
    // SAFETY: the caller's promise.
    guard("UuidToStringW", RPC_S_OUT_OF_MEMORY, || unsafe {
        to_string(uuid, out, 2)
    })
}

/// `RpcStringFreeA(RPC_CSTR*)`.
///
/// # Safety
///
/// As `free_string`.
pub(crate) unsafe extern "system" fn rpc_string_free_a(string: *mut *mut u8) -> i32 {
    guard("RpcStringFreeA", RPC_S_INVALID_ARG, || {
        // SAFETY: the caller's promise.
        unsafe { free_string(string) };
        RPC_S_OK
    })
}

/// `RpcStringFreeW(RPC_WSTR*)`.
///
/// # Safety
///
/// As `free_string`.
pub(crate) unsafe extern "system" fn rpc_string_free_w(string: *mut *mut u8) -> i32 {
    guard("RpcStringFreeW", RPC_S_INVALID_ARG, || {
        // SAFETY: the caller's promise.
        unsafe { free_string(string) };
        RPC_S_OK
    })
}

/// Reads a UUID argument: null is the nil UUID, as the runtime takes it.
///
/// # Safety
///
/// `uuid` is null or a UUID.
unsafe fn uuid_or_nil(uuid: *const Guid) -> Guid {
    // SAFETY: the caller's promise.
    unsafe { read_in(uuid) }.unwrap_or(NIL)
}

/// The order of two UUIDs, field by field.
fn order(a: &Guid, b: &Guid) -> std::cmp::Ordering {
    (a.data1, a.data2, a.data3, a.data4).cmp(&(b.data1, b.data2, b.data3, b.data4))
}

/// Writes `RPC_S_OK` to the title's status.
///
/// # Safety
///
/// `status` is null or room for a status.
unsafe fn ok(status: *mut i32) {
    // SAFETY: the caller's promise.
    unsafe { write_out(status, RPC_S_OK) };
}

/// `UuidCompare(UUID*, UUID*, RPC_STATUS*)`: -1, 0 or 1.
///
/// # Safety
///
/// Each pointer is null or valid.
pub(crate) unsafe extern "system" fn uuid_compare(
    a: *const Guid,
    b: *const Guid,
    status: *mut i32,
) -> i32 {
    guard("UuidCompare", 0, || {
        // SAFETY: the caller's promise.
        let a = unsafe { uuid_or_nil(a) };
        // SAFETY: as above.
        let b = unsafe { uuid_or_nil(b) };
        // SAFETY: the caller's promise.
        unsafe { ok(status) };
        match order(&a, &b) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        }
    })
}

/// `UuidEqual(UUID*, UUID*, RPC_STATUS*)`.
///
/// # Safety
///
/// Each pointer is null or valid.
pub(crate) unsafe extern "system" fn uuid_equal(
    a: *const Guid,
    b: *const Guid,
    status: *mut i32,
) -> i32 {
    // SAFETY: the caller's promise.
    guard("UuidEqual", 0, || unsafe {
        i32::from(uuid_compare(a, b, status) == 0)
    })
}

/// `UuidIsNil(UUID*, RPC_STATUS*)`.
///
/// # Safety
///
/// Each pointer is null or valid.
pub(crate) unsafe extern "system" fn uuid_is_nil(uuid: *const Guid, status: *mut i32) -> i32 {
    guard("UuidIsNil", 0, || {
        // SAFETY: the caller's promise.
        let uuid = unsafe { uuid_or_nil(uuid) };
        // SAFETY: the caller's promise.
        unsafe { ok(status) };
        i32::from(uuid == NIL)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn created_uuids_are_random_version_4() {
        let (mut a, mut b) = (NIL, NIL);
        // SAFETY: a local.
        let made = unsafe { uuid_create(&raw mut a) };
        assert_eq!(made, RPC_S_OK);
        // SAFETY: as above.
        let made = unsafe { uuid_create_sequential(&raw mut b) };
        assert_eq!(made, RPC_S_OK);
        assert_ne!(a, b);
        for uuid in [a, b] {
            assert_eq!(uuid.data3 >> 12, 4, "version");
            assert_eq!(uuid.data4[0] >> 6, 2, "variant");
        }
        // SAFETY: null is refused.
        let refused = unsafe { uuid_create(std::ptr::null_mut()) };
        assert_eq!(refused, RPC_S_INVALID_ARG);
    }

    #[test]
    fn text_round_trips_with_and_without_braces() {
        let uuid = Guid {
            data1: 0x0123_4567,
            data2: 0x89AB,
            data3: 0xCDEF,
            data4: [1, 2, 3, 4, 5, 6, 7, 8],
        };
        let text = format(&uuid);
        assert_eq!(&text, b"01234567-89ab-cdef-0102-030405060708");
        let wide: Vec<u16> = text.iter().map(|&b| u16::from(b)).collect();
        assert_eq!(parse(&wide), Some(uuid));
        let braced: Vec<u16> = "{01234567-89AB-CDEF-0102-030405060708}"
            .encode_utf16()
            .collect();
        assert_eq!(parse(&braced), Some(uuid));
        let bad: Vec<u16> = "01234567-89ab-cdef-0102-03040506070g"
            .encode_utf16()
            .collect();
        assert_eq!(parse(&bad), None);
        let dashless: Vec<u16> = "0123456789abcdef0102030405060708xxxx"
            .encode_utf16()
            .collect();
        assert_eq!(parse(&dashless), None);
    }

    #[test]
    fn strings_are_handed_out_and_freed_by_either_free() {
        let uuid = version_4([7; 16]);
        let before = strings_alive();
        let (mut narrow, mut wide) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: locals.
        let made = unsafe { uuid_to_string_a(&raw const uuid, &raw mut narrow) };
        assert_eq!(made, RPC_S_OK);
        // SAFETY: as above.
        let made = unsafe { uuid_to_string_w(&raw const uuid, &raw mut wide) };
        assert_eq!(made, RPC_S_OK);
        // SAFETY: the narrow string of 36 characters and its NUL.
        let text = unsafe { std::slice::from_raw_parts(narrow, TEXT_LEN + 1) };
        assert_eq!(&text[..TEXT_LEN], &format(&uuid));
        assert_eq!(text[TEXT_LEN], 0);
        let mut parsed = NIL;
        // SAFETY: our terminated string and a local.
        let read = unsafe { uuid_from_string_a(narrow, &raw mut parsed) };
        assert_eq!((read, parsed), (RPC_S_OK, uuid));
        parsed = NIL;
        // SAFETY: as above, wide.
        let read = unsafe { uuid_from_string_w(wide.cast(), &raw mut parsed) };
        assert_eq!((read, parsed), (RPC_S_OK, uuid));
        // SAFETY: strings of ours, each freed once; either free takes either.
        let freed = unsafe { rpc_string_free_w(&raw mut narrow) };
        assert_eq!(freed, RPC_S_OK);
        // SAFETY: as above.
        let freed = unsafe { rpc_string_free_a(&raw mut wide) };
        assert_eq!(freed, RPC_S_OK);
        assert!(narrow.is_null() && wide.is_null());
        assert_eq!(strings_alive(), before);
    }

    #[test]
    fn comparisons_take_null_as_nil() {
        let uuid = version_4([1; 16]);
        let mut status = -1;
        // SAFETY: a local and null.
        let order = unsafe { uuid_compare(&raw const uuid, std::ptr::null(), &raw mut status) };
        assert_eq!((order, status), (1, RPC_S_OK));
        // SAFETY: locals.
        let equal = unsafe { uuid_equal(&raw const uuid, &raw const uuid, &raw mut status) };
        assert_eq!(equal, 1);
        // SAFETY: null and a local.
        let nil = unsafe { uuid_is_nil(std::ptr::null(), &raw mut status) };
        assert_eq!(nil, 1);
        let mut made = uuid;
        // SAFETY: a local.
        let hr = unsafe { uuid_create_nil(&raw mut made) };
        assert_eq!((hr, made), (RPC_S_OK, NIL));
        let mut parsed = uuid;
        // SAFETY: a null string is the nil UUID.
        let hr = unsafe { uuid_from_string_a(std::ptr::null(), &raw mut parsed) };
        assert_eq!((hr, parsed), (RPC_S_OK, NIL));
    }
}
