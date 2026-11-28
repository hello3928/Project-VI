//! The DXGI side of the device: one adapter with one output, reached from
//! the device by interface query.
//!
//! **The console's contract.** The device answers `IDXGIDevice` (and 1
//! and 2) as PC's does; from it the title walks to the adapter
//! (`GetParent` 0x30 or `GetAdapter` 0x38), its description (0x40), its
//! factory (`GetParent`) and its outputs (`EnumOutputs` 0x38), and an
//! output's display modes (`GetDisplayModeList` 0xa8, the console's table
//! having three more methods than PC's after its twelve). Tables follow
//! PC's order: `IUnknown`, `IDXGIObject`'s four, then the interface's (as
//! the old runtime found them, `crates/pvi-gpu/src/dxgi.rs`).
//!
//! **What we do.** Each query hands out a new object of the family, which
//! holds the device; the adapter is the console's GPU (AMD's vendor id,
//! the title's memory budgets as its memory), the output lists one mode,
//! 3840 x 2160 at 60 Hz. Enumerating past the one adapter or output is
//! `DXGI_ERROR_NOT_FOUND` with the output cleared.
//!
//! **Unknown.** What the title reads besides these is logged as every
//! unwritten slot is. The console's three extra output methods are not
//! known.

use windows::core::GUID;

use crate::xbox::device::{self, DeviceRef};
use crate::xbox::object::{
    self, E_INVALIDARG, E_UNEXPECTED, Hresult, Kind, Object, S_OK, Table, This, guard,
};

/// `DXGI_ERROR_NOT_FOUND`.
const NOT_FOUND: Hresult = i32::from_ne_bytes(0x887A_0002_u32.to_ne_bytes());
/// `DXGI_ERROR_MORE_DATA`.
const MORE_DATA: Hresult = i32::from_ne_bytes(0x887A_0003_u32.to_ne_bytes());

/// `IDXGIDevice`, `IDXGIDevice1`, `IDXGIDevice2`.
pub(crate) const DEVICE_IIDS: [GUID; 3] = [
    GUID::from_u128(0x54ec77fa_1377_44e6_8c32_88fd5f44c84c),
    GUID::from_u128(0x77db970f_6276_48ba_ba28_070143b4392c),
    GUID::from_u128(0x05008617_fbfd_4051_a790_144884b4f6a9),
];
/// `IDXGIAdapter`, `IDXGIAdapter1`, `IDXGIAdapter2`.
const ADAPTER_IIDS: [GUID; 3] = [
    GUID::from_u128(0x2411e7e1_12ac_4ccf_bd14_9798e8534dc0),
    GUID::from_u128(0x29038f61_3839_4626_91fd_086879011a05),
    GUID::from_u128(0x0aa1ae0a_fa0e_4b84_8644_e05ff8e5acb5),
];
/// `IDXGIFactory`, `IDXGIFactory1`, `IDXGIFactory2`.
const FACTORY_IIDS: [GUID; 3] = [
    GUID::from_u128(0x7b7166ec_21c7_44ae_b21a_c9ae321ae369),
    GUID::from_u128(0x770aae78_f26f_4dba_a829_253c83d1b387),
    GUID::from_u128(0x50c83a1c_e072_4c48_87b0_3630fa36a6d0),
];
/// `IDXGIOutput`.
const OUTPUT_IIDS: [GUID; 1] = [GUID::from_u128(0xae02eedb_c735_4690_8d52_5a8dc20213aa)];

/// AMD's PCI vendor id: the console's GPU.
const AMD: u32 = 0x1002;

/// Which member of the family an object is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Member {
    Device,
    Adapter,
    Factory,
    Output,
}

/// A DXGI object's body.
pub(crate) struct DxgiBody {
    member: Member,
    device: DeviceRef,
}

/// A new object of `member` for `device`, through `out`.
fn hand_out(member: Member, device: &DeviceRef, out: *mut This) -> Hresult {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let table = match member {
        Member::Device => &DEVICE_FUNCTIONS,
        Member::Adapter => &ADAPTER_FUNCTIONS,
        Member::Factory => &FACTORY_FUNCTIONS,
        Member::Output => &OUTPUT_FUNCTIONS,
    };
    let body = DxgiBody {
        member,
        device: DeviceRef::new(device.this()),
    };
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(Object::hand_out(table, body)) };
    S_OK
}

/// The body at `this`.
fn body<'a>(this: This) -> &'a DxgiBody {
    // SAFETY: called from the family's methods with a live object of it.
    &unsafe { Object::<DxgiBody>::get(this) }.body
}

/// A new `IDXGIDevice` for the device at `device`, through `out`; the
/// device's answer to the DXGI ids.
pub(crate) fn answer_device(device: This, out: *mut This) -> Hresult {
    hand_out(Member::Device, &DeviceRef::new(device), out)
}

/// The interfaces of `member`.
fn iids(member: Member) -> &'static [GUID] {
    match member {
        Member::Device => &DEVICE_IIDS,
        Member::Adapter => &ADAPTER_IIDS,
        Member::Factory => &FACTORY_IIDS,
        Member::Output => &OUTPUT_IIDS,
    }
}

/// Answers `iid` with `member` for the object at `this`'s device.
fn answer_member(this: This, member: Member, iid: *const GUID, out: *mut This) -> Hresult {
    if !object::is(iid, iids(member)) {
        return object::answer(Kind::Dxgi, iid, None, out);
    }
    hand_out(member, &body(this).device, out)
}

extern "system" fn query_interface(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        let b = body(this);
        if b.member == Member::Device && device::is_device(iid) {
            return device::answer_device(&b.device, iid, out);
        }
        let found = object::is(iid, iids(b.member)).then_some(this);
        object::answer(Kind::Dxgi, iid, found, out)
    })
}

/// `GetParent(iid, out)`: a device's is its adapter, an adapter's its
/// factory, an output's its adapter.
extern "system" fn get_parent(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        let parent = match body(this).member {
            Member::Device | Member::Output => Member::Adapter,
            Member::Adapter | Member::Factory => Member::Factory,
        };
        answer_member(this, parent, iid, out)
    })
}

/// `IDXGIDevice::GetAdapter(out)`.
extern "system" fn get_adapter(this: This, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        hand_out(Member::Adapter, &body(this).device, out)
    })
}

/// The one adapter or output at `index`, or "not found" with `out` cleared.
fn only(this: This, member: Member, index: u32, out: *mut This) -> Hresult {
    if index == 0 {
        return hand_out(member, &body(this).device, out);
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(core::ptr::null_mut()) };
    }
    NOT_FOUND
}

/// `IDXGIAdapter::EnumOutputs(index, out)`.
extern "system" fn enum_outputs(this: This, index: u32, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || only(this, Member::Output, index, out))
}

/// `IDXGIFactory::EnumAdapters(index, out)` and `EnumAdapters1`.
extern "system" fn enum_adapters(this: This, index: u32, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || only(this, Member::Adapter, index, out))
}

/// `DXGI_ADAPTER_DESC`.
#[repr(C)]
pub(crate) struct AdapterDesc {
    name: [u16; 128],
    vendor: u32,
    device: u32,
    subsystem: u32,
    revision: u32,
    dedicated_video_memory: usize,
    dedicated_system_memory: usize,
    shared_system_memory: usize,
    luid: [u32; 2],
}

const _: () = assert!(size_of::<AdapterDesc>() == 0x130);

/// `IDXGIAdapter::GetDesc(out)`: the console's GPU, its memory the title's
/// budgets.
extern "system" fn adapter_desc(_this: This, out: *mut AdapterDesc) -> Hresult {
    guard(E_UNEXPECTED, || {
        if out.is_null() {
            return E_INVALIDARG;
        }
        let mut name = [0u16; 128];
        for (to, from) in name.iter_mut().zip("Console GPU".encode_utf16()) {
            *to = from;
        }
        let bytes = |b: u64| usize::try_from(b).unwrap_or(usize::MAX);
        let desc = AdapterDesc {
            name,
            vendor: AMD,
            device: 0,
            subsystem: 0,
            revision: 0,
            dedicated_video_memory: bytes(vi_hle::memory::TITLE_GPU_OPTIMAL_BYTES),
            dedicated_system_memory: 0,
            shared_system_memory: bytes(vi_hle::memory::TITLE_STANDARD_BYTES),
            luid: [1, 0],
        };
        // SAFETY: checked non-null; the title passes room for one.
        unsafe { out.write(desc) };
        S_OK
    })
}

/// A display mode as the console lists it: PC's description and a word of
/// flags (32 bytes, the stride the title's array has).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mode {
    width: u32,
    height: u32,
    refresh: [u32; 2],
    format: u32,
    scanlines: u32,
    scaling: u32,
    flags: u32,
}

const _: () = assert!(size_of::<Mode>() == 32);

/// `IDXGIOutput::GetDisplayModeList(format, flags, count, modes)`: one
/// mode, 3840 x 2160 at 60 Hz, progressive.
extern "system" fn display_modes(
    _this: This,
    format: u32,
    _flags: u32,
    count: *mut u32,
    modes: *mut Mode,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes its count or null.
        let Some(count) = (unsafe { count.as_mut() }) else {
            return E_INVALIDARG;
        };
        if modes.is_null() {
            *count = 1;
            return S_OK;
        }
        if *count < 1 {
            return MORE_DATA;
        }
        *count = 1;
        let mode = Mode {
            width: 3840,
            height: 2160,
            refresh: [60, 1],
            format,
            scanlines: 1,
            scaling: 0,
            flags: 0,
        };
        // SAFETY: checked non-null; room for at least one mode.
        unsafe { modes.write(mode) };
        S_OK
    })
}

/// `IUnknown` 0-2, `IDXGIObject` 3-6, then `IDXGIDevice`'s.
static DEVICE_FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::Dxgi as usize }>();
    f[0] = query_interface as *const ();
    f[2] = object::release::<DxgiBody> as *const ();
    f[6] = get_parent as *const (); // 0x30
    f[7] = get_adapter as *const (); // 0x38
    Table(f)
};

/// `IUnknown` 0-2, `IDXGIObject` 3-6, then `IDXGIAdapter`'s.
static ADAPTER_FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::Dxgi as usize }>();
    f[0] = query_interface as *const ();
    f[2] = object::release::<DxgiBody> as *const ();
    f[6] = get_parent as *const (); // 0x30
    f[7] = enum_outputs as *const (); // 0x38
    f[8] = adapter_desc as *const (); // 0x40
    Table(f)
};

/// `IUnknown` 0-2, `IDXGIObject` 3-6, then `IDXGIFactory`'s.
static FACTORY_FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::Dxgi as usize }>();
    f[0] = query_interface as *const ();
    f[2] = object::release::<DxgiBody> as *const ();
    f[6] = get_parent as *const (); // 0x30
    f[7] = enum_adapters as *const (); // 0x38
    f[12] = enum_adapters as *const (); // 0x60, EnumAdapters1
    Table(f)
};

/// `IUnknown` 0-2, `IDXGIObject` 3-6, then `IDXGIOutput`'s.
static OUTPUT_FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::Dxgi as usize }>();
    f[0] = query_interface as *const ();
    f[2] = object::release::<DxgiBody> as *const ();
    f[6] = get_parent as *const (); // 0x30
    f[21] = display_modes as *const (); // 0xa8
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xbox::live_objects;
    use crate::xbox::testing::{Query, device, method, release, serial};

    type Get = extern "system" fn(This, *mut This) -> Hresult;
    type Indexed = extern "system" fn(This, u32, *mut This) -> Hresult;
    type Describe = extern "system" fn(This, *mut AdapterDesc) -> Hresult;
    type Modes = extern "system" fn(This, u32, u32, *mut u32, *mut Mode) -> Hresult;

    #[test]
    fn the_title_walks_from_the_device_to_its_output_and_modes() {
        let _serial = serial();
        let before = live_objects();
        let Some(d3d) = device() else {
            return;
        };
        let mut dxgi = core::ptr::null_mut();
        assert_eq!(
            method::<Query>(d3d, 0)(d3d, &DEVICE_IIDS[0], &raw mut dxgi),
            S_OK
        );
        let mut adapter = core::ptr::null_mut();
        assert_eq!(method::<Get>(dxgi, 0x38)(dxgi, &raw mut adapter), S_OK);
        // SAFETY: room for one description, written below.
        let mut desc: AdapterDesc = unsafe { core::mem::zeroed() };
        assert_eq!(
            method::<Describe>(adapter, 0x40)(adapter, &raw mut desc),
            S_OK
        );
        assert_eq!(desc.vendor, AMD);
        let mut output = core::ptr::null_mut();
        let outputs = method::<Indexed>(adapter, 0x38);
        assert_eq!(outputs(adapter, 0, &raw mut output), S_OK);
        let mut none = adapter;
        assert_eq!(outputs(adapter, 1, &raw mut none), NOT_FOUND);
        assert!(none.is_null());
        let mut count = 0;
        let modes = method::<Modes>(output, 0xa8);
        assert_eq!(
            modes(output, 28, 0, &raw mut count, core::ptr::null_mut()),
            S_OK
        );
        assert_eq!(count, 1);
        let mut mode = Mode {
            width: 0,
            height: 0,
            refresh: [0; 2],
            format: 0,
            scanlines: 0,
            scaling: 0,
            flags: 0,
        };
        assert_eq!(modes(output, 28, 0, &raw mut count, &raw mut mode), S_OK);
        assert_eq!(
            (mode.width, mode.height, mode.refresh),
            (3840, 2160, [60, 1])
        );
        let mut back = core::ptr::null_mut();
        let d3d_iid =
            <windows::Win32::Graphics::Direct3D12::ID3D12Device as windows::core::Interface>::IID;
        assert_eq!(
            method::<Query>(dxgi, 0)(dxgi, &raw const d3d_iid, &raw mut back),
            S_OK
        );
        assert_eq!(back, d3d);
        for object in [back, output, adapter, dxgi, d3d] {
            release(object, 1);
        }
        assert_eq!(live_objects(), before);
    }
}
