//! The vertex buffer table a vertex program fetches its vertices through
//! (`next/docs/shader-abi.md`, "Raw programs"): the console passes its
//! address in the program's user-data dwords 0 and 1, and the program
//! loads entry `k`, 16 bytes at `16 × k`, as the buffer descriptor of the
//! vertex buffer at input slot `k`, then reads it at the vertex index
//! plus the base vertex of dword 2. The title sets the buffers with
//! `IASetVertexBuffers`; the host writes the table from them, a draw at a
//! time ([`VertexViews::table`]), in title memory the page table maps
//! (`crate::xbox::vertex_tables`).
//!
//! Each entry is a GFX10 buffer descriptor as the translator decodes one
//! read as data: the base address (dword 0, and bits 0-15 of dword 1),
//! the stride (dword 1, bits 16-29), the records (dword 2: the view's
//! size over its stride, so an index at or past them reads 0), and
//! identity channel selects in dword 3, with no format: a fetch that
//! takes its format from the descriptor is refused by the translator. A
//! slot with no buffer, or one whose address or stride a descriptor
//! cannot hold, is a descriptor of no records. Plain data, no D3D12.

/// The most vertex buffers a list sets at once.
pub const MAX_VERTEX_BUFFERS: usize = 32;

/// The dwords of one table entry.
pub const ENTRY_DWORDS: usize = 4;

/// The bytes of the largest table.
pub const MAX_TABLE_BYTES: usize = MAX_VERTEX_BUFFERS * ENTRY_DWORDS * 4;

/// The largest stride a descriptor holds (14 bits).
const MAX_STRIDE: u32 = 0x3FFF;

/// The addresses a descriptor's base holds (48 bits).
const ADDRESS_LIMIT: u64 = 1 << 48;

/// Dword 3's channel selects: x, y, z, w from channels 0 to 3.
const IDENTITY_SELECTS: u32 = 4 | 5 << 3 | 6 << 6 | 7 << 9;

/// A vertex buffer view as the title sets it: a title GPU address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexView {
    /// The buffer's title GPU address (0: none).
    pub address: u64,
    /// Its size in bytes.
    pub size: u32,
    /// The bytes from one vertex to the next.
    pub stride: u32,
}

/// The buffer descriptor of `view`. A stride of 0 reads the same bytes
/// for every vertex: every index is in bounds of a buffer of any size.
#[must_use]
pub fn descriptor(view: VertexView) -> [u32; ENTRY_DWORDS] {
    if view.address == 0
        || view.address >= ADDRESS_LIMIT
        || view.stride > MAX_STRIDE
        || view.size == 0
    {
        return [0, 0, 0, IDENTITY_SELECTS];
    }
    let records = match view.stride {
        0 => u32::MAX,
        stride => view.size / stride,
    };
    let low = u32::try_from(view.address & 0xFFFF_FFFF).unwrap_or(0);
    let high = u32::try_from(view.address >> 32).unwrap_or(0);
    [low, high | view.stride << 16, records, IDENTITY_SELECTS]
}

/// The vertex buffers a list has set, by input slot.
#[derive(Clone, Debug, Default)]
pub struct VertexViews {
    views: [VertexView; MAX_VERTEX_BUFFERS],
    /// One past the highest slot holding a buffer.
    count: usize,
}

impl VertexViews {
    /// Sets slots `start` on to `views`, as `IASetVertexBuffers` does;
    /// slots past [`MAX_VERTEX_BUFFERS`] are dropped.
    pub fn set(&mut self, start: u32, views: &[VertexView]) {
        let start = usize::try_from(start).unwrap_or(usize::MAX);
        for (k, view) in views.iter().enumerate() {
            if let Some(slot) = start.checked_add(k).and_then(|s| self.views.get_mut(s)) {
                *slot = *view;
            }
        }
        self.count = self
            .views
            .iter()
            .rposition(|v| v.address != 0)
            .map_or(0, |last| last + 1);
    }

    /// Forgets every buffer (a `Reset`).
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// The table's dwords for the buffers set, written into `out`: an
    /// entry per slot up to the highest set, at least one.
    pub fn table<'a>(&self, out: &'a mut [u32; MAX_TABLE_BYTES / 4]) -> &'a [u32] {
        let entries = self.count.max(1);
        let (rows, _) = out.as_chunks_mut::<ENTRY_DWORDS>();
        for (entry, view) in rows.iter_mut().zip(&self.views[..entries]) {
            *entry = descriptor(*view);
        }
        &out[..entries * ENTRY_DWORDS]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_holds_the_base_stride_and_records_of_its_view() {
        let view = VertexView {
            address: 0x0000_0012_3456_7890,
            size: 3 * 24 + 5,
            stride: 24,
        };
        assert_eq!(
            descriptor(view),
            [0x3456_7890, 0x12 | 24 << 16, 3, IDENTITY_SELECTS],
            "a partial last vertex is past the records"
        );
        let same = VertexView { stride: 0, ..view };
        assert_eq!(descriptor(same)[1..3], [0x12, u32::MAX]);
        for bad in [
            VertexView::default(),
            VertexView { size: 0, ..view },
            VertexView {
                stride: MAX_STRIDE + 1,
                ..view
            },
            VertexView {
                address: ADDRESS_LIMIT,
                ..view
            },
        ] {
            assert_eq!(descriptor(bad)[..3], [0, 0, 0], "{bad:?} reads nothing");
        }
    }

    #[test]
    fn a_table_has_an_entry_per_slot_up_to_the_highest_set() {
        let mut views = VertexViews::default();
        let mut out = [0u32; MAX_TABLE_BYTES / 4];
        assert_eq!(views.table(&mut out).len(), ENTRY_DWORDS, "one null entry");
        let a = VertexView {
            address: 0x1_0000,
            size: 64,
            stride: 16,
        };
        let b = VertexView {
            address: 0x2_0000,
            size: 32,
            stride: 8,
        };
        views.set(2, &[a, VertexView::default(), b]);
        let table = views.table(&mut out).to_vec();
        assert_eq!(table.len(), 5 * ENTRY_DWORDS);
        assert_eq!(table[..3], [0, 0, 0], "slot 0 is unset");
        assert_eq!(table[8..12], descriptor(a));
        assert_eq!(table[12..15], [0, 0, 0], "slot 3 was set to none");
        assert_eq!(table[16..20], descriptor(b));
        views.set(4, &[VertexView::default()]);
        assert_eq!(
            views.table(&mut out).len(),
            3 * ENTRY_DWORDS,
            "slot 4 unset"
        );
        views.set(31, &[b, b]);
        assert_eq!(
            views.table(&mut out).len(),
            MAX_VERTEX_BUFFERS * ENTRY_DWORDS,
            "the slot past the last is dropped"
        );
        views.clear();
        assert_eq!(views.table(&mut out).len(), ENTRY_DWORDS);
    }
}
