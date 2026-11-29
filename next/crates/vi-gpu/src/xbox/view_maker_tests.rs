//! Buffer views made from console descriptors on the real GPU (WARP when
//! there is none; skipped when neither makes a device): a raw view whose
//! first byte is not on a 16-byte boundary of its home, which D3D12
//! removes the device for, starts at the boundary below where it is
//! written (its program adds the rest), gets a null view where it is
//! read, and the device stays.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, ID3D12DescriptorHeap,
};

use super::*;
use crate::descriptor::{BufferView, Format, Swizzle};
use crate::xbox::resource::tests::committed_buffer;
use crate::xbox::testing::{device, method, release, serial};

type Address = extern "system" fn(crate::xbox::object::This) -> u64;

/// A buffer view of `records` bytes at `base`, of stride 0 and no format:
/// a raw view whether it is read or written.
fn raw_view(base: u64, records: u32) -> ConsoleView {
    ConsoleView::Buffer(BufferView {
        base,
        stride: 0,
        records,
        format: Format(0),
        swizzle: Swizzle::IDENTITY,
        swizzle_bits: 0,
        index_stride: 0,
        add_tid: false,
        oob_select: 0,
    })
}

/// A CPU heap of `count` views on `device`, and its first slot.
fn cpu_heap(
    device: &ID3D12Device,
    count: u32,
) -> (ID3D12DescriptorHeap, D3D12_CPU_DESCRIPTOR_HANDLE) {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: count,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        NodeMask: 0,
    };
    // SAFETY: a CPU descriptor heap on a live device.
    let heap: ID3D12DescriptorHeap =
        unsafe { device.CreateDescriptorHeap(&raw const desc) }.unwrap();
    // SAFETY: a plain query of a live heap.
    let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    (heap, start)
}

#[test]
fn a_written_raw_view_off_a_16_byte_boundary_starts_below_it_and_the_device_stays() {
    let _serial = serial();
    let Some(device) = device() else {
        return;
    };
    let live = crate::xbox::device::live_device().unwrap();
    let gpu = live.gpu();
    let errors = || live.host().debug_counts().map_or(0, |c| c.errors);
    let errors_before = errors();
    let buffer = committed_buffer(device, 4096);
    let address = method::<Address>(buffer, 0x58)(buffer);
    let host = gpu.device();
    let (heap, start) = cpu_heap(host, 4);
    // SAFETY: a plain query of a live device.
    let step = u64::from(unsafe {
        host.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    });
    let slot = |n: u64| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: start.ptr + usize::try_from(n * step).unwrap(),
    };
    let mut made = [(None, None, None); 2];
    for (access, made) in [Access::Write, Access::Read].into_iter().zip(&mut made) {
        let mut maker = TitleViews::new(gpu, access);
        let aligned = maker.make_view(host, &raw_view(address + 16, 16), slot(0));
        let off = maker.make_view(host, &raw_view(address + 8, 16), slot(1));
        // 12 bytes past one, up to the buffer's last byte.
        let last = maker.make_view(host, &raw_view(address + 4096 - 20, 20), slot(2));
        *made = (aligned.unwrap(), off.unwrap(), last.unwrap());
    }
    // SAFETY: a plain query of a live device.
    let removed = unsafe { host.GetDeviceRemovedReason() };
    assert!(removed.is_ok(), "the device stays: {removed:?}");
    let [(aligned, off, last), (read_aligned, read_off, read_last)] = made;
    assert!(aligned.is_some(), "written: on a boundary");
    assert!(
        off.is_some(),
        "written: 8 bytes past one, from the one below"
    );
    assert!(last.is_some(), "written: 12 bytes past one, to the end");
    assert!(read_aligned.is_some(), "read: on a boundary");
    assert_eq!(read_off, None, "read: 8 bytes past one");
    assert_eq!(read_last, None, "read: 12 bytes past one");
    assert_eq!(
        errors(),
        errors_before,
        "no debug layer errors (with PVI_D3D12_DEBUG=1)"
    );
    drop(heap);
    drop(live);
    release(buffer, 1);
    release(device, 1);
}
