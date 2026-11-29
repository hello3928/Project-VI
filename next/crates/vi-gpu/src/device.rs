//! The host D3D12 device: which adapter, what it can do, and the
//! device-removed data (DRED) that makes a removal say what was running.
//!
//! [`HostDevice::new`] takes the first hardware adapter that makes a
//! feature level `12_0` device, or WARP when there is none (or when asked).
//! Before it makes the device it turns on DRED's automatic breadcrumbs
//! and page-fault reporting, which D3D12 applies to every device the
//! process makes from then on; where DRED is unavailable the device is
//! made without it and [`HostDevice::dred`] says so. When the environment
//! asks for them (`crate::debug_layer`), the D3D12 debug layer and
//! GPU-based validation are turned on first too, and the device's debug
//! messages go to our log.
//!
//! [`Caps`] is what the rest of the crate designs around rather than
//! discovers: the wave lane counts (32 on NVIDIA, 32 or 64 on AMD), whether
//! the CPU can write video memory directly (`ReBAR`, as D3D12's GPU upload
//! heaps), how many view descriptors one shader-visible heap may hold
//! (1,000,000 on NVIDIA, the floor every binding tier guarantees),
//! which formats a typed buffer view can have, read or written, and what
//! a texture of each DXGI format can be ([`TextureFormats`]).
//!
//! Everything here owns its COM objects; dropping the device releases
//! them. What this module does not do: make queues, lists or heaps
//! (`crate::submit`, `crate::descriptor`).

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_SUPPORT_FLAG_DIRECT, D3D12_DRED_ENABLEMENT_FORCED_ON, D3D12_FEATURE,
    D3D12_FEATURE_ARCHITECTURE1, D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_D3D12_OPTIONS1,
    D3D12_FEATURE_D3D12_OPTIONS3, D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_D3D12_OPTIONS16,
    D3D12_FEATURE_D3D12_OPTIONS19, D3D12_FEATURE_DATA_ARCHITECTURE1,
    D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    D3D12_FEATURE_DATA_D3D12_OPTIONS3, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
    D3D12_FEATURE_DATA_D3D12_OPTIONS16, D3D12_FEATURE_DATA_D3D12_OPTIONS19,
    D3D12_FEATURE_DATA_FORMAT_SUPPORT, D3D12_FEATURE_FORMAT_SUPPORT, D3D12_FORMAT_SUPPORT1_BUFFER,
    D3D12_FORMAT_SUPPORT1_RENDER_TARGET, D3D12_FORMAT_SUPPORT1_SHADER_LOAD,
    D3D12_FORMAT_SUPPORT1_TEXTURE2D, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
    D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD, D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE,
    D3D12_MESH_SHADER_TIER_1, D3D12CreateDevice, D3D12GetDebugInterface, ID3D12Device,
    ID3D12DeviceRemovedExtendedDataSettings,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_SINT, DXGI_FORMAT_R32_UINT,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
    IDXGIAdapter1, IDXGIFactory4,
};

use crate::debug_layer::{self, DebugCounts, DebugOptions, MessageSink};
use crate::descriptor::host::mapped_formats;
use crate::error::{GpuError, Result, hresult_bits};

/// How many adapters are tried before WARP.
const MAX_ADAPTERS: u32 = 16;

/// The view descriptors every shader-visible heap may hold on every
/// binding tier, and exactly what NVIDIA allows.
pub const PORTABLE_VIEW_DESCRIPTORS: u32 = 1_000_000;

/// Which adapter a device is made on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterChoice {
    /// The first hardware adapter that makes a `12_0` device, else WARP.
    Hardware,
    /// WARP, the software rasterizer.
    Warp,
}

/// What the device can do, as the crate designs around it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is a separate capability the device reports, not a state"
)]
pub struct Caps {
    /// The fewest lanes a wave has (32 on NVIDIA).
    pub wave_lanes_min: u32,
    /// The most lanes a wave has (64 on AMD in wave64 mode).
    pub wave_lanes_max: u32,
    /// Lanes across the whole GPU.
    pub total_lanes: u32,
    /// `D3D12_RESOURCE_BINDING_TIER` (1 to 3).
    pub resource_binding_tier: i32,
    /// Whether the CPU can map video memory (ReBAR): D3D12's GPU upload
    /// heaps.
    pub gpu_upload_heap: bool,
    /// The most view descriptors one shader-visible heap may hold: what
    /// the device reports (options 19), else [`PORTABLE_VIEW_DESCRIPTORS`].
    pub max_view_descriptors: u32,
    /// Whether direct lists can `WriteBufferImmediate`, which breadcrumbs
    /// need.
    pub write_buffer_immediate: bool,
    /// Whether CPU and GPU share one memory (WARP, integrated GPUs).
    pub uma: bool,
    /// Whether the device runs mesh shaders (mesh shader tier 1, options
    /// 7), which mesh pipelines need.
    pub mesh_shaders: bool,
    /// The GFX10 unified formats (bit `n` for format `n`) a typed buffer
    /// view can be read in, as a shader resource view.
    pub typed_srv_formats: u128,
    /// The unified formats a typed buffer view can be read and written in,
    /// as an unordered access view: typed loads and stores of the format
    /// (beyond the three 32-bit formats every device loads, only with
    /// `TypedUAVLoadAdditionalFormats`).
    pub typed_uav_formats: u128,
    /// What a texture of each DXGI format can be.
    pub textures: TextureFormats,
}

/// DXGI format numbers asked about for textures: every one below this.
pub const DXGI_FORMATS: u32 = 192;

/// What a texture of each DXGI format (below [`DXGI_FORMATS`]) can be on
/// the host: made at all, a render target, written through a typed
/// unordered access view. Bit `n % 64` of word `n / 64` stands for format
/// `n`; a format the device does not report can be none of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureFormats {
    made: [u64; 3],
    rendered: [u64; 3],
    written: [u64; 3],
}

impl TextureFormats {
    /// Every format every way: what tests assume of an ideal host.
    pub const ALL: Self = Self {
        made: [u64::MAX; 3],
        rendered: [u64::MAX; 3],
        written: [u64::MAX; 3],
    };

    /// Where format `format`'s bit is: its word and the bit; `None` past
    /// the table.
    fn bit(format: u32) -> Option<(usize, u64)> {
        let word = usize::try_from(format / 64).ok().filter(|&w| w < 3)?;
        Some((word, 1 << (format % 64)))
    }

    /// Whether `format` is in `set`.
    fn has(set: &[u64; 3], format: u32) -> bool {
        Self::bit(format).is_some_and(|(word, bit)| set[word] & bit != 0)
    }

    /// Whether a 2D texture of `format` can be made.
    #[must_use]
    pub fn made(&self, format: u32) -> bool {
        Self::has(&self.made, format)
    }

    /// Whether a texture of `format` can be a render target.
    #[must_use]
    pub fn rendered(&self, format: u32) -> bool {
        Self::has(&self.rendered, format)
    }

    /// Whether a texture of `format` can be written through a typed
    /// unordered access view of its own format.
    #[must_use]
    pub fn written(&self, format: u32) -> bool {
        Self::has(&self.written, format)
    }

    /// These formats, but `format` not made, rendered to or written where
    /// `made`, `rendered` or `written` says so: a host that lacks those
    /// uses, for tests.
    #[must_use]
    pub fn without(mut self, format: u32, made: bool, rendered: bool, written: bool) -> Self {
        if let Some((word, bit)) = Self::bit(format) {
            for (set, lacks) in [
                (&mut self.made, made),
                (&mut self.rendered, rendered),
                (&mut self.written, written),
            ] {
                if lacks {
                    set[word] &= !bit;
                }
            }
        }
        self
    }

    /// Records `format`'s support as the device reports it.
    fn note(&mut self, format: u32, support1: i32, support2: i32) {
        let Some((word, bit)) = Self::bit(format) else {
            return;
        };
        let all = |support: i32, wanted: i32| support & wanted == wanted;
        if all(support1, D3D12_FORMAT_SUPPORT1_TEXTURE2D.0) {
            self.made[word] |= bit;
        }
        if all(support1, D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0) {
            self.rendered[word] |= bit;
        }
        if all(
            support1,
            D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0,
        ) && all(support2, D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0)
        {
            self.written[word] |= bit;
        }
    }
}

/// The host D3D12 device and what is known about it.
#[derive(Debug)]
pub struct HostDevice {
    /// The debug layer's callback; first, so it is unregistered before
    /// the device is released.
    messages: Option<MessageSink>,
    device: ID3D12Device,
    caps: Caps,
    name: String,
    vendor_id: u32,
    dedicated_video_memory: u64,
    warp: bool,
    dred: bool,
    debug: DebugOptions,
}

impl HostDevice {
    /// A device on the adapter `choice` names, with DRED enabled where
    /// the runtime has it, and the debug layer where the environment asks
    /// for it ([`DebugOptions::from_env`]).
    ///
    /// # Errors
    /// [`GpuError::NoDevice`] when no adapter (WARP included) makes a `12_0`
    /// device; [`GpuError::Call`] when DXGI cannot be reached.
    pub fn new(choice: AdapterChoice) -> Result<Self> {
        Self::with_debug(choice, DebugOptions::from_env())
    }

    /// A device as [`HostDevice::new`] makes, with the debug layer and
    /// validation `debug` asks for. Turning them on is process-wide: every
    /// device made later has them too.
    ///
    /// # Errors
    /// As [`HostDevice::new`].
    pub fn with_debug(choice: AdapterChoice, debug: DebugOptions) -> Result<Self> {
        let dred = enable_dred();
        let debug = debug_layer::enable(debug);
        // SAFETY: creates a DXGI factory; no preconditions.
        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }
            .map_err(|e| GpuError::call("CreateDXGIFactory2", &e))?;
        let (adapter, device, warp) = match choice {
            AdapterChoice::Hardware => hardware_device(&factory).or_else(|_| warp_device(&factory)),
            AdapterChoice::Warp => warp_device(&factory),
        }?;
        // SAFETY: reads the description of a live adapter.
        let desc = unsafe { adapter.GetDesc1() }.map_err(|e| GpuError::call("GetDesc1", &e))?;
        let caps = query_caps(&device);
        let name = adapter_name(&desc);
        let messages = MessageSink::register(&device);
        let layer = debug;
        tracing::info!(adapter = %name, warp, dred, ?layer, ?caps, "host D3D12 device made");
        Ok(Self {
            device,
            caps,
            name,
            vendor_id: desc.VendorId,
            dedicated_video_memory: u64::try_from(desc.DedicatedVideoMemory).unwrap_or(u64::MAX),
            warp,
            dred,
            debug,
            messages,
        })
    }

    /// The device.
    #[must_use]
    pub fn device(&self) -> &ID3D12Device {
        &self.device
    }

    /// What it can do.
    #[must_use]
    pub fn caps(&self) -> Caps {
        self.caps
    }

    /// The adapter's description.
    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.name
    }

    /// The adapter's PCI vendor id (0x10de NVIDIA, 0x1002 AMD, 0x1414
    /// Microsoft for WARP).
    #[must_use]
    pub fn vendor_id(&self) -> u32 {
        self.vendor_id
    }

    /// The adapter's own video memory in bytes (0 for WARP).
    #[must_use]
    pub fn dedicated_video_memory(&self) -> u64 {
        self.dedicated_video_memory
    }

    /// Whether the device is WARP.
    #[must_use]
    pub fn is_warp(&self) -> bool {
        self.warp
    }

    /// Whether DRED was enabled before the device was made.
    #[must_use]
    pub fn dred(&self) -> bool {
        self.dred
    }

    /// What of the debug layer was turned on for this device.
    #[must_use]
    pub fn debug(&self) -> DebugOptions {
        self.debug
    }

    /// The debug layer's messages about this device so far, or `None`
    /// when it has no message callback (made without the layer).
    #[must_use]
    pub fn debug_counts(&self) -> Option<DebugCounts> {
        self.messages.as_ref().map(MessageSink::counts)
    }

    /// Why the device was removed, as an HRESULT's bits, or `None` while
    /// it works.
    #[must_use]
    pub fn removed_reason(&self) -> Option<u32> {
        removed_reason(&self.device)
    }
}

/// Why `device` was removed, or `None` while it works.
pub(crate) fn removed_reason(device: &ID3D12Device) -> Option<u32> {
    // SAFETY: reads the state of a live device.
    let reason = unsafe { device.GetDeviceRemovedReason() };
    reason.err().map(|e| hresult_bits(e.code()))
}

/// Turns on DRED's automatic breadcrumbs and page-fault reporting for
/// devices made from now on; false where the runtime has no DRED.
fn enable_dred() -> bool {
    let mut settings: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
    // SAFETY: fills `settings` with the DRED settings interface, if the
    // runtime has one.
    if unsafe { D3D12GetDebugInterface(&raw mut settings) }.is_err() {
        return false;
    }
    let Some(settings) = settings else {
        return false;
    };
    // SAFETY: sets a process-wide option on a live settings interface.
    unsafe { settings.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON) };
    // SAFETY: as above.
    unsafe { settings.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON) };
    true
}

/// The first hardware adapter that makes a `12_0` device.
fn hardware_device(factory: &IDXGIFactory4) -> Result<(IDXGIAdapter1, ID3D12Device, bool)> {
    for index in 0..MAX_ADAPTERS {
        // SAFETY: enumerates adapters of a live factory.
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
            break;
        };
        // SAFETY: reads the description of a live adapter.
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0.cast_unsigned() != 0 {
            continue;
        }
        if let Ok(device) = device_on(&adapter) {
            return Ok((adapter, device, false));
        }
    }
    Err(GpuError::NoDevice)
}

/// A `12_0` device on WARP.
fn warp_device(factory: &IDXGIFactory4) -> Result<(IDXGIAdapter1, ID3D12Device, bool)> {
    // SAFETY: asks a live factory for the WARP adapter.
    let adapter: IDXGIAdapter1 =
        unsafe { factory.EnumWarpAdapter() }.map_err(|_| GpuError::NoDevice)?;
    let device = device_on(&adapter)?;
    Ok((adapter, device, true))
}

/// A `12_0` device on `adapter`.
fn device_on(adapter: &IDXGIAdapter1) -> Result<ID3D12Device> {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: creates a device on a live adapter into `device`.
    unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &raw mut device) }
        .map_err(|_| GpuError::NoDevice)?;
    device.ok_or(GpuError::NoDevice)
}

/// The adapter's description string.
fn adapter_name(desc: &DXGI_ADAPTER_DESC1) -> String {
    let end = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    String::from_utf16_lossy(&desc.Description[..end])
}

/// Feature data `T` for `feature`, or `None` when the runtime or driver
/// does not know the query.
fn feature<T: Default>(device: &ID3D12Device, feature: D3D12_FEATURE) -> Option<T> {
    let mut data = T::default();
    let size = u32::try_from(size_of::<T>()).ok()?;
    // SAFETY: fills `data`, of the size given, on a live device.
    unsafe { device.CheckFeatureSupport(feature, (&raw mut data).cast(), size) }.ok()?;
    Some(data)
}

/// What `device` reports; a query it does not know reads as the
/// conservative answer.
fn query_caps(device: &ID3D12Device) -> Caps {
    let options: D3D12_FEATURE_DATA_D3D12_OPTIONS =
        feature(device, D3D12_FEATURE_D3D12_OPTIONS).unwrap_or_default();
    let options1: D3D12_FEATURE_DATA_D3D12_OPTIONS1 =
        feature(device, D3D12_FEATURE_D3D12_OPTIONS1).unwrap_or_default();
    let options3: D3D12_FEATURE_DATA_D3D12_OPTIONS3 =
        feature(device, D3D12_FEATURE_D3D12_OPTIONS3).unwrap_or_default();
    let options16: D3D12_FEATURE_DATA_D3D12_OPTIONS16 =
        feature(device, D3D12_FEATURE_D3D12_OPTIONS16).unwrap_or_default();
    let options7: D3D12_FEATURE_DATA_D3D12_OPTIONS7 =
        feature(device, D3D12_FEATURE_D3D12_OPTIONS7).unwrap_or_default();
    let architecture: D3D12_FEATURE_DATA_ARCHITECTURE1 =
        feature(device, D3D12_FEATURE_ARCHITECTURE1).unwrap_or_default();
    let reported =
        feature::<D3D12_FEATURE_DATA_D3D12_OPTIONS19>(device, D3D12_FEATURE_D3D12_OPTIONS19)
            .map_or(0, |o| o.MaxViewDescriptorHeapSize);
    Caps {
        wave_lanes_min: options1.WaveLaneCountMin,
        wave_lanes_max: options1.WaveLaneCountMax,
        total_lanes: options1.TotalLaneCount,
        resource_binding_tier: options.ResourceBindingTier.0,
        gpu_upload_heap: options16.GPUUploadHeapSupported.as_bool(),
        max_view_descriptors: view_descriptor_cap(reported),
        write_buffer_immediate: options3.WriteBufferImmediateSupportFlags.0
            & D3D12_COMMAND_LIST_SUPPORT_FLAG_DIRECT.0
            != 0,
        uma: architecture.UMA.as_bool(),
        mesh_shaders: options7.MeshShaderTier.0 >= D3D12_MESH_SHADER_TIER_1.0,
        textures: texture_formats(device),
        typed_srv_formats: typed_formats(device, |_, s1, _| s1 & BUFFER_LOAD == BUFFER_LOAD),
        typed_uav_formats: typed_formats(device, |format, s1, s2| {
            let loads = options.TypedUAVLoadAdditionalFormats.as_bool()
                || [
                    DXGI_FORMAT_R32_FLOAT,
                    DXGI_FORMAT_R32_UINT,
                    DXGI_FORMAT_R32_SINT,
                ]
                .contains(&format);
            loads && s1 & BUFFER_UAV == BUFFER_UAV && s2 & UAV_LOAD_STORE == UAV_LOAD_STORE
        }),
    }
}

/// What a format needs for a typed buffer shader resource view.
const BUFFER_LOAD: i32 = D3D12_FORMAT_SUPPORT1_BUFFER.0 | D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0;

/// What a format needs for a typed buffer unordered access view.
const BUFFER_UAV: i32 =
    D3D12_FORMAT_SUPPORT1_BUFFER.0 | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;

/// And for its typed loads and stores.
const UAV_LOAD_STORE: i32 =
    D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0 | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0;

/// The unified formats this crate maps to DXGI (bit `n` for format `n`)
/// for which `usable(format, support1, support2)` holds, as `device`
/// reports the format's support; a format it does not report is not
/// usable.
fn typed_formats(device: &ID3D12Device, usable: impl Fn(DXGI_FORMAT, i32, i32) -> bool) -> u128 {
    let mut out = 0u128;
    for (number, format) in mapped_formats() {
        let mut data = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: format,
            ..Default::default()
        };
        let size = u32::try_from(size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>()).unwrap_or(0);
        // SAFETY: fills `data`, of the size given, on a live device.
        let asked = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut data).cast(), size)
        };
        if asked.is_ok() && number.0 < 128 && usable(format, data.Support1.0, data.Support2.0) {
            out |= 1 << number.0;
        }
    }
    out
}

/// What a texture of each DXGI format can be on `device`.
fn texture_formats(device: &ID3D12Device) -> TextureFormats {
    let mut out = TextureFormats::default();
    for number in 1..DXGI_FORMATS {
        let mut data = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: DXGI_FORMAT(number.cast_signed()),
            ..Default::default()
        };
        let size = u32::try_from(size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>()).unwrap_or(0);
        // SAFETY: fills `data`, of the size given, on a live device.
        let asked = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut data).cast(), size)
        };
        if asked.is_ok() {
            out.note(number, data.Support1.0, data.Support2.0);
        }
    }
    out
}

/// The view-heap cap from what options 19 reported (0: nothing): a
/// report below the portable floor is not believed.
fn view_descriptor_cap(reported: u32) -> u32 {
    reported.max(PORTABLE_VIEW_DESCRIPTORS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_formats_keep_each_use_apart_and_nothing_past_the_table() {
        let mut formats = TextureFormats::default();
        let rendered = D3D12_FORMAT_SUPPORT1_TEXTURE2D.0 | D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0;
        formats.note(86, rendered, 0);
        formats.note(130, D3D12_FORMAT_SUPPORT1_TEXTURE2D.0, 0);
        formats.note(DXGI_FORMATS + 5, rendered, 0);
        assert!(formats.made(86) && formats.rendered(86) && !formats.written(86));
        assert!(formats.made(130) && !formats.rendered(130));
        assert!(!formats.made(85) && !formats.made(DXGI_FORMATS + 5));
        assert!(TextureFormats::ALL.written(191) && !TextureFormats::ALL.made(DXGI_FORMATS));
    }

    #[test]
    fn the_device_reports_the_formats_every_host_renders_to() {
        let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
            return;
        };
        let textures = host.caps().textures;
        // R8G8B8A8_UNORM and R16G16B16A16_FLOAT: required of every
        // feature level 12_0 device, every way.
        for format in [28, 10] {
            assert!(textures.made(format) && textures.rendered(format));
            assert!(textures.written(format), "format {format}");
        }
    }

    #[test]
    fn the_view_cap_never_drops_below_the_portable_floor() {
        assert_eq!(view_descriptor_cap(0), PORTABLE_VIEW_DESCRIPTORS);
        assert_eq!(view_descriptor_cap(500), PORTABLE_VIEW_DESCRIPTORS);
        assert_eq!(view_descriptor_cap(2_000_000), 2_000_000);
    }
}
