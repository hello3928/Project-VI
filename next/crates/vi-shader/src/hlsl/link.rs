//! How a program's stage-to-stage parameters are laid out ([`Link`]).
//!
//! D3D12 links a pixel program's inputs to the outputs before it by
//! register and component, and refuses the pipeline where the two
//! programs declare them differently. By rows ([`Link::Rows`]) each
//! program declares every row up to its highest whole, which needs to
//! know nothing of the other. A mesh group's outputs are limited to
//! [`MAX_MESH_OUTPUT_BYTES`], counted by the components declared, so a
//! mesh program of many rows is over it by rows it skips, components it
//! does not export and parameters the pixel program never reads. Packed,
//! the pixel program declares the components it reads, one `uint` each in
//! ascending order ([`Link::Packed`]), and the mesh program the same list
//! ([`Link::Reads`]); DXC then gives both the same registers. A parameter
//! no pixel reads has no effect, so dropping it is exact.
//!
//! Relies on the GPU side to give a mesh program the list its pipeline's
//! pixel program declares ([`super::Interface::packed`]).

/// Rows a signature has registers for.
pub const MAX_ROWS: usize = 32;

/// The most bytes a mesh program's vertex and primitive outputs may take
/// (shader model 6.5), counted as the validator counts them.
pub const MAX_MESH_OUTPUT_BYTES: u32 = 32 * 1024;

/// Components of parameter rows: per row, bit `c` for component `c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Components([u8; MAX_ROWS]);

impl Components {
    /// Adds the components `mask` of `row`; false for a row past
    /// [`MAX_ROWS`].
    pub fn add(&mut self, row: u32, mask: u8) -> bool {
        let slot = usize::try_from(row).ok().and_then(|r| self.0.get_mut(r));
        slot.map(|s| *s |= mask & 0xF).is_some()
    }

    /// Whether component `c` of `row` is among them.
    #[must_use]
    pub fn has(&self, row: u32, c: u8) -> bool {
        let mask = usize::try_from(row).ok().and_then(|r| self.0.get(r));
        mask.is_some_and(|m| c < 4 && m >> c & 1 != 0)
    }

    /// The components as (row, component), ascending.
    pub fn iter(&self) -> impl Iterator<Item = (u32, u8)> + '_ {
        (0u32..).zip(self.0).flat_map(|(row, mask)| {
            (0..4u8)
                .filter(move |c| mask >> c & 1 != 0)
                .map(move |c| (row, c))
        })
    }

    /// How many there are.
    #[must_use]
    pub fn count(&self) -> u32 {
        self.0.iter().map(|m| m.count_ones()).sum()
    }
}

/// A program's parameter layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Link {
    /// Every row up to the highest, whole.
    #[default]
    Rows,
    /// A pixel program: the components it reads. Other stages as by rows.
    Packed,
    /// A mesh program: these components, the ones its pipeline's pixel
    /// program declares. Other stages as by rows.
    Reads(Components),
}

/// The semantic index of component `c` of `row` in a packed layout.
pub(super) fn semantic(row: u32, c: u8) -> u32 {
    4 * row + u32::from(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn components_are_listed_in_order_up_to_the_last_row() {
        let mut c = Components::default();
        assert!(c.add(31, 0b1000) && c.add(2, 0b0101) && c.add(2, 0b0001));
        assert!(!c.add(32, 1), "no register");
        assert_eq!(c.iter().collect::<Vec<_>>(), [(2, 0), (2, 2), (31, 3)]);
        assert_eq!(c.count(), 3);
        assert!(c.has(2, 2) && !c.has(2, 1) && !c.has(40, 0) && !c.has(2, 4));
        assert_eq!(semantic(2, 2), 10);
    }
}
