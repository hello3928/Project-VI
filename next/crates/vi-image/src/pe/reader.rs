//! Bounded little-endian reads from untrusted bytes. Every read returns
//! `None` instead of panicking when it would run past the end.

/// `N` bytes at `at`, if all of them are inside `data`.
pub(crate) fn array_at<const N: usize>(data: &[u8], at: usize) -> Option<[u8; N]> {
    let end = at.checked_add(N)?;
    data.get(at..end)?.try_into().ok()
}

/// A `u16` at `at`.
pub(crate) fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    array_at(data, at).map(u16::from_le_bytes)
}

/// A `u32` at `at`.
pub(crate) fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    array_at(data, at).map(u32::from_le_bytes)
}

/// A `u64` at `at`.
pub(crate) fn u64_at(data: &[u8], at: usize) -> Option<u64> {
    array_at(data, at).map(u64::from_le_bytes)
}

/// `len` bytes at `at`.
pub(crate) fn slice_at(data: &[u8], at: usize, len: usize) -> Option<&[u8]> {
    let end = at.checked_add(len)?;
    data.get(at..end)
}

/// The bytes before the first NUL in the first `max` bytes of `data`, or
/// `None` when there is no NUL that early.
pub(crate) fn c_string(data: &[u8], max: usize) -> Option<&[u8]> {
    let window = data.get(..max.min(data.len()))?;
    let end = window.iter().position(|&b| b == 0)?;
    window.get(..end)
}

/// `u32` to `usize`: lossless on the 64-bit targets this crate builds for.
pub(crate) fn widen(value: u32) -> usize {
    const { assert!(usize::BITS >= 32) };
    value as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_past_the_end_are_none() {
        let data = [1, 2, 3, 4, 5];
        assert_eq!(u32_at(&data, 0), Some(0x0403_0201));
        assert_eq!(u32_at(&data, 2), None);
        assert_eq!(u64_at(&data, 0), None);
        assert_eq!(u16_at(&data, usize::MAX), None);
        assert_eq!(slice_at(&data, 4, 1), Some(&[5][..]));
        assert_eq!(slice_at(&data, 4, usize::MAX), None);
    }

    #[test]
    fn a_c_string_needs_its_nul_within_the_maximum() {
        assert_eq!(c_string(b"abc\0def", 8), Some(&b"abc"[..]));
        assert_eq!(c_string(b"abc\0def", 3), None);
        assert_eq!(c_string(b"abc", 8), None);
        assert_eq!(c_string(b"\0", 8), Some(&b""[..]));
    }
}
