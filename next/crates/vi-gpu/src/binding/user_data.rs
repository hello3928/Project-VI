//! The title's root arguments, as a list holds them, and the user data a
//! translated program reads, assembled from them (`b0`,
//! `next/docs/shader-abi.md`, "Bindings").
//!
//! A list keeps one [`RootArgs`] per bind point (compute, graphics): what
//! `SetComputeRoot*` and `SetGraphicsRoot*` set, by root parameter. A draw
//! turns them into the 32 dwords each of its programs declares
//! ([`assemble`]): constants as they are, a root descriptor's title GPU
//! address in two dwords, and a descriptor table's GPU handle as the title
//! heap index of its first descriptor. Plain data, no D3D12: every rule is
//! tested on the CPU.

use crate::binding::interface::{Interface, MAX_USER_DATA, UserSource};
use crate::descriptor::{SAMPLER_DESCRIPTOR_BYTES, VIEW_DESCRIPTOR_BYTES};

/// The most root parameters a title root signature has that are kept.
pub const MAX_ROOT_PARAMETERS: usize = 32;

/// The most dwords of one root constants parameter that are kept.
pub const MAX_PARAMETER_DWORDS: usize = 32;

/// What the title set a root parameter to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RootValue {
    /// Nothing since the list's `Reset` or its root signature was set.
    #[default]
    Unset,
    /// A descriptor table: the GPU handle of its first descriptor (an
    /// address in a title descriptor heap).
    Table(u64),
    /// A root CBV, SRV or UAV: a title GPU address.
    Address(u64),
    /// Root constants, in [`RootArgs`]'s words.
    Constants,
}

/// One bind point's root arguments.
#[derive(Clone, Debug)]
pub struct RootArgs {
    values: [RootValue; MAX_ROOT_PARAMETERS],
    words: [[u32; MAX_PARAMETER_DWORDS]; MAX_ROOT_PARAMETERS],
}

impl Default for RootArgs {
    fn default() -> Self {
        Self {
            values: [RootValue::Unset; MAX_ROOT_PARAMETERS],
            words: [[0; MAX_PARAMETER_DWORDS]; MAX_ROOT_PARAMETERS],
        }
    }
}

impl RootArgs {
    /// Forgets every argument (a `Reset`, or a new root signature).
    pub fn clear(&mut self) {
        self.values = [RootValue::Unset; MAX_ROOT_PARAMETERS];
    }

    /// What parameter `parameter` holds.
    #[must_use]
    pub fn value(&self, parameter: u32) -> RootValue {
        usize::try_from(parameter)
            .ok()
            .and_then(|p| self.values.get(p).copied())
            .unwrap_or_default()
    }

    /// Sets parameter `parameter` to `value`; false past
    /// [`MAX_ROOT_PARAMETERS`].
    pub fn set(&mut self, parameter: u32, value: RootValue) -> bool {
        let Some(slot) = usize::try_from(parameter)
            .ok()
            .and_then(|p| self.values.get_mut(p))
        else {
            return false;
        };
        *slot = value;
        true
    }

    /// Sets `values` from dword `offset` of root constants `parameter`;
    /// false when any falls past what is kept (those are dropped).
    pub fn set_constants(&mut self, parameter: u32, offset: u32, values: &[u32]) -> bool {
        let Ok(p) = usize::try_from(parameter) else {
            return false;
        };
        let Some(words) = self.words.get_mut(p) else {
            return false;
        };
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        let mut all = true;
        for (i, &value) in values.iter().enumerate() {
            match start.checked_add(i).and_then(|at| words.get_mut(at)) {
                Some(word) => *word = value,
                None => all = false,
            }
        }
        self.values[p] = RootValue::Constants;
        all
    }

    /// Dword `offset` of root constants `parameter`, or 0.
    #[must_use]
    pub fn constant(&self, parameter: u32, offset: u32) -> u32 {
        let (Ok(p), Ok(o)) = (usize::try_from(parameter), usize::try_from(offset)) else {
            return 0;
        };
        match self.values.get(p) {
            Some(RootValue::Constants) => self.words[p].get(o).copied().unwrap_or(0),
            _ => 0,
        }
    }
}

/// Where a title descriptor heap's descriptors are: its first handle and
/// how many it has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeapSpan {
    /// Its first descriptor's handle (an address).
    pub start: u64,
    /// Its descriptors.
    pub count: u32,
}

impl HeapSpan {
    /// The index of the descriptor at `handle` in a heap of `step`-byte
    /// descriptors, if it lies in the heap.
    #[must_use]
    pub fn index(self, handle: u64, step: u64) -> Option<u32> {
        let index = handle.checked_sub(self.start)? / step;
        u32::try_from(index).ok().filter(|&i| i < self.count)
    }
}

/// The descriptor heaps a list has set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Heaps {
    /// The view heap.
    pub views: Option<HeapSpan>,
    /// The sampler heap.
    pub samplers: Option<HeapSpan>,
}

/// What assembling a program's user data could not resolve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Unresolved {
    /// Dwords whose root parameter the title had not set.
    pub unset: u32,
    /// Table bases outside the heap the list set (or with none set).
    pub outside: u32,
}

/// What the console itself passes a vertex program, for one draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawInputs {
    /// The title GPU address of the draw's vertex buffer table
    /// (`crate::binding::vertex_table`), if one was written.
    pub vertex_table: Option<u64>,
    /// The base vertex of an indexed draw; the first vertex of a draw of
    /// no index buffer.
    pub base_vertex: u32,
}

/// The user data `interface` reads, from `args`, the list's `heaps` and
/// the console's own `draw` inputs; dwords it does not read are 0, and
/// what could not be resolved is 0 and counted.
#[must_use]
pub fn assemble(
    interface: &Interface,
    args: &RootArgs,
    heaps: Heaps,
    draw: DrawInputs,
) -> ([u32; MAX_USER_DATA], Unresolved) {
    let mut out = [0; MAX_USER_DATA];
    let mut missed = Unresolved::default();
    for use_ in &interface.user_data {
        let Some(word) = out.get_mut(usize::from(use_.dword)) else {
            continue;
        };
        *word = match resolve(use_.source, args, heaps, draw) {
            Ok(value) => value,
            Err(Miss::Unset) => {
                missed.unset += 1;
                0
            }
            Err(Miss::Outside) => {
                missed.outside += 1;
                0
            }
        };
    }
    (out, missed)
}

/// Why a dword was not resolved.
enum Miss {
    Unset,
    Outside,
}

/// The value of one user-data dword.
fn resolve(
    source: UserSource,
    args: &RootArgs,
    heaps: Heaps,
    draw: DrawInputs,
) -> Result<u32, Miss> {
    let half = |address: u64, high: bool| {
        let half = if high { address >> 32 } else { address };
        u32::try_from(half & 0xffff_ffff).unwrap_or(0)
    };
    match source {
        UserSource::VertexTable { high } => draw
            .vertex_table
            .map(|address| half(address, high))
            .ok_or(Miss::Unset),
        UserSource::BaseVertex => Ok(draw.base_vertex),
        UserSource::Constant { parameter, offset } => match args.value(u32::from(parameter)) {
            RootValue::Constants => Ok(args.constant(u32::from(parameter), u32::from(offset))),
            _ => Err(Miss::Unset),
        },
        UserSource::Address { parameter, high } => match args.value(u32::from(parameter)) {
            RootValue::Address(address) => Ok(half(address, high)),
            _ => Err(Miss::Unset),
        },
        UserSource::TableBase {
            parameter,
            samplers,
        } => {
            let RootValue::Table(handle) = args.value(u32::from(parameter)) else {
                return Err(Miss::Unset);
            };
            let (heap, step) = if samplers {
                (heaps.samplers, SAMPLER_DESCRIPTOR_BYTES as u64)
            } else {
                (heaps.views, VIEW_DESCRIPTOR_BYTES as u64)
            };
            heap.and_then(|h| h.index(handle, step))
                .ok_or(Miss::Outside)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binding::interface::{ProgramStage, UserData, empty};

    fn reading(sources: &[(u8, UserSource)]) -> Interface {
        let mut interface = empty(ProgramStage::Compute, 0);
        interface.user_data = sources
            .iter()
            .map(|&(dword, source)| UserData { dword, source })
            .collect();
        interface
    }

    #[test]
    fn user_data_takes_constants_addresses_and_tables_as_heap_indices() {
        let mut args = RootArgs::default();
        assert!(args.set_constants(0, 1, &[7, 8]));
        assert!(args.set(1, RootValue::Address(0x0000_0012_3456_7800)));
        assert!(args.set(2, RootValue::Table(0x10_0000 + 5 * 32)));
        assert!(args.set(3, RootValue::Table(0x20_0000 + 3 * 16)));
        let heaps = Heaps {
            views: Some(HeapSpan {
                start: 0x10_0000,
                count: 100,
            }),
            samplers: Some(HeapSpan {
                start: 0x20_0000,
                count: 16,
            }),
        };
        let interface = reading(&[
            (
                0,
                UserSource::Constant {
                    parameter: 0,
                    offset: 2,
                },
            ),
            (
                1,
                UserSource::Address {
                    parameter: 1,
                    high: false,
                },
            ),
            (
                2,
                UserSource::Address {
                    parameter: 1,
                    high: true,
                },
            ),
            (
                5,
                UserSource::TableBase {
                    parameter: 2,
                    samplers: false,
                },
            ),
            (
                6,
                UserSource::TableBase {
                    parameter: 3,
                    samplers: true,
                },
            ),
        ]);
        let (data, missed) = assemble(&interface, &args, heaps, DrawInputs::default());
        assert_eq!(&data[..7], &[8, 0x3456_7800, 0x12, 0, 0, 5, 3]);
        assert_eq!(missed, Unresolved::default());
    }

    #[test]
    fn unset_parameters_and_tables_outside_the_heap_read_as_zero_and_count() {
        let mut args = RootArgs::default();
        assert!(args.set(0, RootValue::Table(0x5000)));
        assert!(
            !args.set_constants(1, 31, &[1, 2]),
            "the second is past what is kept"
        );
        assert_eq!(args.constant(1, 31), 1);
        let interface = reading(&[
            (
                0,
                UserSource::TableBase {
                    parameter: 0,
                    samplers: false,
                },
            ),
            (
                1,
                UserSource::Constant {
                    parameter: 4,
                    offset: 0,
                },
            ),
        ]);
        let heaps = Heaps {
            views: Some(HeapSpan {
                start: 0x10_0000,
                count: 4,
            }),
            samplers: None,
        };
        let (data, missed) = assemble(&interface, &args, heaps, DrawInputs::default());
        assert_eq!(&data[..2], &[0, 0]);
        assert_eq!(
            missed,
            Unresolved {
                unset: 1,
                outside: 1
            }
        );
        args.clear();
        assert_eq!(args.value(0), RootValue::Unset);
    }

    #[test]
    fn a_vertex_program_gets_the_draws_vertex_table_and_base_vertex() {
        let interface = reading(&[
            (0, UserSource::VertexTable { high: false }),
            (1, UserSource::VertexTable { high: true }),
            (2, UserSource::BaseVertex),
        ]);
        let draw = DrawInputs {
            vertex_table: Some(0x0000_0042_8765_4320),
            base_vertex: (-3i32).cast_unsigned(),
        };
        let args = RootArgs::default();
        let (data, missed) = assemble(&interface, &args, Heaps::default(), draw);
        assert_eq!(&data[..3], &[0x8765_4320, 0x42, (-3i32).cast_unsigned()]);
        assert_eq!(missed, Unresolved::default());
        let none = DrawInputs {
            vertex_table: None,
            ..draw
        };
        let (data, missed) = assemble(&interface, &args, Heaps::default(), none);
        assert_eq!(&data[..3], &[0, 0, (-3i32).cast_unsigned()]);
        assert_eq!(missed.unset, 2, "no table: both halves count");
    }
}
