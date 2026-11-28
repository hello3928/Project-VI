//! What DRED (device-removed extended data) says after a removal: for
//! each command list D3D12 tracked, how many of its operations finished
//! and which came next, and the GPU address a page fault hit.
//!
//! DRED's own breadcrumbs count D3D12 operations (draws, barriers,
//! copies), not our commands; they complement ours (`crate::breadcrumbs`)
//! when a removal happens between our markers. Read only on the failure
//! path; it allocates.

use core::fmt;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_AUTO_BREADCRUMB_NODE, ID3D12Device, ID3D12DeviceRemovedExtendedData,
};
use windows::core::Interface;

/// The most lists read from DRED's chain.
const MAX_DRED_LISTS: usize = 64;

/// The longest list name read, in UTF-16 units.
const MAX_NAME_UNITS: usize = 256;

/// One list as DRED tracked it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DredList {
    /// The list's debug name (`vi-gpu list N` for ours).
    pub name: String,
    /// Operations it recorded.
    pub operations: u32,
    /// Operations the GPU finished.
    pub completed: u32,
    /// The first unfinished operation, as `D3D12_AUTO_BREADCRUMB_OP`.
    pub next_operation: Option<i32>,
}

/// What DRED reported.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DredReport {
    /// The lists with unfinished operations.
    pub lists: Vec<DredList>,
    /// The GPU address of a page fault, if one caused the removal.
    pub page_fault: Option<u64>,
}

impl fmt::Display for DredReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(va) = self.page_fault {
            write!(f, "page fault at {va:#x}; ")?;
        }
        write!(f, "{} lists unfinished", self.lists.len())?;
        for list in &self.lists {
            write!(f, "; {} {}/{}", list.name, list.completed, list.operations)?;
            if let Some(op) = list.next_operation {
                write!(f, " next op {op}")?;
            }
        }
        Ok(())
    }
}

/// DRED's report for `device`, or `None` when DRED was not enabled.
pub(crate) fn read(device: &ID3D12Device) -> Option<DredReport> {
    let dred = device.cast::<ID3D12DeviceRemovedExtendedData>().ok()?;
    let mut report = DredReport::default();
    // SAFETY: reads the page fault data of a live DRED interface.
    if let Ok(fault) = unsafe { dred.GetPageFaultAllocationOutput() } {
        report.page_fault = (fault.PageFaultVA != 0).then_some(fault.PageFaultVA);
    }
    // SAFETY: reads the breadcrumb chain of a live DRED interface; the
    // chain lives as long as the device.
    let Ok(crumbs) = (unsafe { dred.GetAutoBreadcrumbsOutput() }) else {
        return Some(report);
    };
    let mut node = crumbs.pHeadAutoBreadcrumbNode;
    while !node.is_null() && report.lists.len() < MAX_DRED_LISTS {
        // SAFETY: a non-null node of DRED's chain, valid while the device
        // lives.
        let current = unsafe { &*node };
        if let Some(list) = list_of(current) {
            report.lists.push(list);
        }
        node = current.pNext;
    }
    Some(report)
}

/// The node's list, if it has unfinished operations.
fn list_of(node: &D3D12_AUTO_BREADCRUMB_NODE) -> Option<DredList> {
    // SAFETY: DRED's last-value pointer is null or points at a live u32.
    let completed = unsafe { node.pLastBreadcrumbValue.as_ref() }
        .copied()
        .unwrap_or(0);
    if completed >= node.BreadcrumbCount {
        return None;
    }
    let next_operation = if node.pCommandHistory.is_null() {
        None
    } else {
        let at = usize::try_from(completed).ok()?;
        // SAFETY: the history holds `BreadcrumbCount` operations and
        // `completed` is below it.
        Some(unsafe { node.pCommandHistory.wrapping_add(at).read() }.0)
    };
    Some(DredList {
        name: wide_name(node.pCommandListDebugNameW.0),
        operations: node.BreadcrumbCount,
        completed,
        next_operation,
    })
}

/// A NUL-terminated UTF-16 name DRED holds, bounded.
fn wide_name(name: *const u16) -> String {
    if name.is_null() {
        return String::new();
    }
    let mut units = [0u16; MAX_NAME_UNITS];
    let mut len = 0;
    while len < MAX_NAME_UNITS {
        // SAFETY: DRED's names are NUL-terminated; the loop stops at the
        // terminator or the bound.
        let unit = unsafe { name.wrapping_add(len).read() };
        if unit == 0 {
            break;
        }
        units[len] = unit;
        len += 1;
    }
    String::from_utf16_lossy(&units[..len])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_node_reports_its_first_unfinished_operation() {
        let history = [
            windows::Win32::Graphics::Direct3D12::D3D12_AUTO_BREADCRUMB_OP(1),
            windows::Win32::Graphics::Direct3D12::D3D12_AUTO_BREADCRUMB_OP(5),
        ];
        let completed = 1u32;
        let name: Vec<u16> = "vi-gpu list 3\0".encode_utf16().collect();
        let node = D3D12_AUTO_BREADCRUMB_NODE {
            pCommandListDebugNameW: windows::core::PCWSTR(name.as_ptr()),
            BreadcrumbCount: 2,
            pLastBreadcrumbValue: &raw const completed,
            pCommandHistory: history.as_ptr(),
            ..Default::default()
        };
        let list = list_of(&node).unwrap();
        assert_eq!(list.name, "vi-gpu list 3");
        assert_eq!(
            (list.completed, list.operations, list.next_operation),
            (1, 2, Some(5))
        );
        let report = DredReport {
            lists: vec![list],
            page_fault: Some(0x1000),
        };
        assert!(report.to_string().contains("page fault at 0x1000"));
    }
}
