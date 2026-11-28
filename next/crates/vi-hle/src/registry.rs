//! The export registry: every function this crate gives the title, in one
//! sorted static table, and how a title import is resolved against it.
//!
//! A title imports `dll!symbol`, where `dll` is a classic DLL name
//! (`kernel32.dll`) or a versioned API set (`api-ms-win-core-synch-l1-2-0.dll`)
//! and `symbol` a name or an ordinal. The DLL name is folded to a
//! [`Group`]: all of kernel32, kernelbase and the `api-ms-win-core-*` sets
//! are one group, because they are routes to one set of functions whose
//! names are unique across them; likewise ucrtbase and `api-ms-win-crt-*`.
//! Lookup is then a binary search of the table by group and name (an
//! ordinal goes through a second sorted table to its name first), with no
//! allocation: DLL names are folded in a stack buffer.
//!
//! Each entry has a [`Status`]:
//!
//! * **implemented**: our function, with the console's behaviour;
//! * **stub**: our function, which does nothing and reports success,
//!   because the call has no meaning on the host (each says why);
//! * **host pass-through**: we checked that the host's own function
//!   behaves as the console's, and bind the import straight to it.
//!
//! [`resolve_with`] binds an import: the table first; then, for a DLL the
//! [`HostPolicy`] allows, the host's own export of the same name; else
//! [`Resolution::Missing`]. The table is sorted at compile time: the
//! constant fails to evaluate if it is not, so a misplaced entry is a build
//! error.

use crate::host::{self, HostPolicy};
use crate::table::{EXPORTS, ORDINALS};

/// The longest DLL name folded, in bytes. Longer names belong to no group.
pub const MAX_DLL_NAME: usize = 96;

/// A set of DLL names that export one set of functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Group {
    /// The console's audio hardware, `acphal.dll` ([`crate::audio`]).
    AcpHal,
    /// The console's audio DSP, `chad.dll` ([`crate::audio`]).
    Chad,
    /// The `GameInput` API, `gameinput.dll` ([`crate::input`]).
    GameInput,
    /// `WinHTTP`, `winhttp.dll`, offline ([`crate::net`]).
    WinHttp,
    /// Winsock, `ws2_32.dll`, offline ([`crate::net`]).
    Winsock,
    /// The console's audio decoder, `xapu.dll` ([`crate::audio`]).
    Xapu,
    /// The console's `DirectStorage`, `xcrdapi.dll` ([`crate::storage`]).
    Xcrdapi,
    /// The console's texture layout library, `xg_xs.dll` ([`crate::xg`]).
    Xg,
    /// `kernel32.dll`, `kernelbase.dll` and every `api-ms-win-core-*` set.
    Kernel,
    /// The universal C runtime: `ucrtbase.dll` and `api-ms-win-crt-*`.
    Crt,
    /// The C++ standard library, `msvcp140.dll`.
    Msvcp,
    /// The console's memory API, `xmem.dll` ([`crate::memory`]). The host
    /// never serves it.
    Memory,
    /// The GDK runtime, `xgameruntime.dll` ([`crate::gdk`]).
    XGameRuntime,
    /// The RPC runtime's UUID calls, `rpcrt4.dll` ([`crate::rpc`]). The host
    /// never serves it.
    Rpcrt4,
    /// Windows and messages: `user32.dll` and the `ext-ms-win-rtcore-ntuser-*`
    /// sets ([`crate::window`]).
    User,
}

/// DLL names, folded, and their groups; sorted by name.
const DLL_NAMES: &[(&str, Group)] = &[
    ("acphal", Group::AcpHal),
    ("chad", Group::Chad),
    ("gameinput", Group::GameInput),
    ("kernel32", Group::Kernel),
    ("kernelbase", Group::Kernel),
    ("msvcp140", Group::Msvcp),
    ("rpcrt4", Group::Rpcrt4),
    ("ucrtbase", Group::Crt),
    ("user32", Group::User),
    ("winhttp", Group::WinHttp),
    ("ws2_32", Group::Winsock),
    ("xapu", Group::Xapu),
    ("xcrdapi", Group::Xcrdapi),
    ("xg_xs", Group::Xg),
    ("xgameruntime", Group::XGameRuntime),
    ("xmem", Group::Memory),
];

/// Prefixes of folded API-set names and their groups.
const DLL_PREFIXES: &[(&str, Group)] = &[
    ("api-ms-win-core-", Group::Kernel),
    ("api-ms-win-crt-", Group::Crt),
    ("ext-ms-win-rtcore-ntuser-", Group::User),
];

impl Group {
    /// The group a DLL name belongs to, if any; case-insensitive, with or
    /// without `.dll`.
    #[must_use]
    pub fn of(dll: &str) -> Option<Self> {
        let mut buffer = [0; MAX_DLL_NAME];
        let name = fold_dll_name(dll, &mut buffer)?;
        if let Ok(at) = DLL_NAMES.binary_search_by(|(known, _)| (*known).cmp(name)) {
            return Some(DLL_NAMES[at].1);
        }
        DLL_PREFIXES
            .iter()
            .find(|(prefix, _)| name.starts_with(prefix))
            .map(|&(_, group)| group)
    }

    /// The host DLL that holds the host's own functions of this group; for
    /// a group only the console has, the console's DLL name.
    #[must_use]
    pub const fn host_dll(self) -> &'static str {
        match self {
            Self::AcpHal => "acphal.dll",
            Self::Chad => "chad.dll",
            Self::GameInput => "gameinput.dll",
            Self::WinHttp => "winhttp.dll",
            Self::Winsock => "ws2_32.dll",
            Self::Xapu => "xapu.dll",
            Self::Xcrdapi => "xcrdapi.dll",
            Self::Xg => "xg_xs.dll",
            Self::Kernel => "kernelbase.dll",
            Self::Crt => "ucrtbase.dll",
            Self::Msvcp => "msvcp140.dll",
            Self::Memory => "xmem.dll",
            Self::XGameRuntime => "xgameruntime.dll",
            Self::Rpcrt4 => "rpcrt4.dll",
            Self::User => "user32.dll",
        }
    }
}

/// `dll` in lower case without a `.dll` suffix, in `buffer`; `None` if it
/// is empty or longer than [`MAX_DLL_NAME`].
pub(crate) fn fold_dll_name<'b>(dll: &str, buffer: &'b mut [u8; MAX_DLL_NAME]) -> Option<&'b str> {
    let bytes = dll.as_bytes();
    let bytes = match bytes.len().checked_sub(4) {
        Some(stem) if bytes[stem..].eq_ignore_ascii_case(b".dll") => &bytes[..stem],
        _ => bytes,
    };
    if bytes.is_empty() || bytes.len() > MAX_DLL_NAME {
        return None;
    }
    let out = &mut buffer[..bytes.len()];
    out.copy_from_slice(bytes);
    out.make_ascii_lowercase();
    // Only ASCII bytes changed, so the bytes are still UTF-8.
    std::str::from_utf8(out).ok()
}

/// What an export is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Status {
    /// Our function, with the console's behaviour.
    Implemented,
    /// The host's own function, bound directly.
    HostPassThrough,
    /// Our function, which does nothing and reports success.
    Stub,
}

/// The module an export belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    /// [`crate::audio`].
    Audio,
    /// [`crate::input`].
    Input,
    /// [`crate::net`].
    Network,
    /// [`crate::storage`].
    Storage,
    /// [`crate::xg`].
    Textures,
    /// [`crate::time`].
    Time,
    /// [`crate::sync`].
    Sync,
    /// [`crate::threads`].
    Threads,
    /// [`crate::files`].
    Files,
    /// [`crate::memory`].
    Memory,
    /// [`crate::process`].
    Process,
    /// [`crate::gdk`].
    Gdk,
    /// [`crate::rpc`].
    Rpc,
    /// [`crate::window`].
    Window,
}

/// The address of one of our functions.
#[derive(Debug, Clone, Copy)]
struct Function(*const ());

// SAFETY: the pointer is a code address of a function of ours; it is never
// dereferenced as data, and calling it is equally sound from any thread.
unsafe impl Sync for Function {}
// SAFETY: as above.
unsafe impl Send for Function {}

/// One entry of the export table.
#[derive(Debug, Clone, Copy)]
pub struct Export {
    group: Group,
    name: &'static str,
    family: Family,
    status: Status,
    function: Option<Function>,
}

impl Export {
    /// Our implementation `function` of `group!name`.
    #[must_use]
    pub const fn implemented(
        group: Group,
        name: &'static str,
        family: Family,
        function: *const (),
    ) -> Self {
        Self::ours(group, name, family, Status::Implemented, function)
    }

    /// Our stub `function` for `group!name`.
    #[must_use]
    pub const fn stub(
        group: Group,
        name: &'static str,
        family: Family,
        function: *const (),
    ) -> Self {
        Self::ours(group, name, family, Status::Stub, function)
    }

    /// `group!name`, bound to the host's own function.
    #[must_use]
    pub const fn host(group: Group, name: &'static str, family: Family) -> Self {
        Self {
            group,
            name,
            family,
            status: Status::HostPassThrough,
            function: None,
        }
    }

    const fn ours(
        group: Group,
        name: &'static str,
        family: Family,
        status: Status,
        function: *const (),
    ) -> Self {
        assert!(!function.is_null(), "an export of ours has an address");
        Self {
            group,
            name,
            family,
            status,
            function: Some(Function(function)),
        }
    }

    /// The group of DLLs that export it.
    #[must_use]
    pub const fn group(&self) -> Group {
        self.group
    }

    /// The name the title imports.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// The module it belongs to.
    #[must_use]
    pub const fn family(&self) -> Family {
        self.family
    }

    /// What it is.
    #[must_use]
    pub const fn status(&self) -> Status {
        self.status
    }

    /// The address of our function; `None` for a host pass-through.
    #[must_use]
    pub fn address(&self) -> Option<usize> {
        self.function.map(|function| function.0 as usize)
    }
}

/// An export by ordinal: its group, its ordinal and the name it stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ordinal {
    /// The group of DLLs that export it.
    pub group: Group,
    /// The ordinal the title imports.
    pub ordinal: u16,
    /// The name of the export it is.
    pub name: &'static str,
}

/// A symbol a title imports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Symbol<'a> {
    /// By name.
    Name(&'a str),
    /// By ordinal.
    Ordinal(u16),
}

/// A sorted table of exports and of ordinals.
#[derive(Debug, Clone, Copy)]
pub struct ExportTable {
    exports: &'static [Export],
    ordinals: &'static [Ordinal],
}

impl ExportTable {
    /// A table over `exports`, sorted by group and then name, and
    /// `ordinals`, sorted by group and then ordinal, each without
    /// duplicates; every ordinal names an export.
    ///
    /// # Panics
    ///
    /// If either is unsorted or an ordinal names no export. Tables are
    /// constants, so this is a compile-time error.
    #[must_use]
    pub const fn new(exports: &'static [Export], ordinals: &'static [Ordinal]) -> Self {
        assert!(
            exports_sorted(exports),
            "exports are sorted by group and name"
        );
        assert!(
            ordinals_sorted(ordinals),
            "ordinals are sorted by group and ordinal"
        );
        let table = Self { exports, ordinals };
        let mut at = 0;
        while at < ordinals.len() {
            let ordinal = &ordinals[at];
            assert!(
                table.position(ordinal.group, ordinal.name).is_some(),
                "every ordinal names an export"
            );
            at += 1;
        }
        table
    }

    /// Every export, in table order.
    #[must_use]
    pub const fn exports(&self) -> &'static [Export] {
        self.exports
    }

    /// The export `symbol` of `group`.
    #[must_use]
    pub fn find(&self, group: Group, symbol: Symbol<'_>) -> Option<&'static Export> {
        let name = match symbol {
            Symbol::Name(name) => name,
            Symbol::Ordinal(ordinal) => {
                let at = self
                    .ordinals
                    .binary_search_by(|o| (o.group, o.ordinal).cmp(&(group, ordinal)))
                    .ok()?;
                self.ordinals[at].name
            }
        };
        let at = self
            .exports
            .binary_search_by(|e| (e.group, e.name).cmp(&(group, name)))
            .ok()?;
        Some(&self.exports[at])
    }

    /// The export `symbol` of `dll`.
    #[must_use]
    pub fn lookup(&self, dll: &str, symbol: Symbol<'_>) -> Option<&'static Export> {
        self.find(Group::of(dll)?, symbol)
    }

    /// The index of `group!name`, by binary search, in a constant context.
    const fn position(&self, group: Group, name: &str) -> Option<usize> {
        let (mut low, mut high) = (0, self.exports.len());
        while low < high {
            let middle = low + (high - low) / 2;
            let entry = &self.exports[middle];
            match compare(entry.group, entry.name, group, name) {
                Order::Less => low = middle + 1,
                Order::Greater => high = middle,
                Order::Equal => return Some(middle),
            }
        }
        None
    }
}

/// The crate's export table.
pub const TABLE: ExportTable = ExportTable::new(EXPORTS, ORDINALS);

/// How the import was resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    /// Our implementation.
    Implemented,
    /// Our stub.
    Stub,
    /// The host's own function.
    HostPassThrough,
}

/// Where a title import is bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Resolution {
    /// Bound to `address`.
    Found {
        /// The code address the import table gets.
        address: usize,
        /// Whose function it is.
        class: Class,
    },
    /// Neither we nor (under the policy) the host provide it.
    Missing,
}

/// Resolves `dll!symbol` with the default [`HostPolicy`].
#[must_use]
pub fn resolve(dll: &str, symbol: Symbol<'_>) -> Resolution {
    resolve_with(&HostPolicy::DEFAULT, dll, symbol)
}

/// Resolves `dll!symbol`: our table, then the host if `policy` allows
/// `dll`. A host pass-through entry binds to the host function whatever the
/// policy, looked up in `dll` and then in its group's host DLL. The memory
/// group never reaches the host.
#[must_use]
pub fn resolve_with(policy: &HostPolicy, dll: &str, symbol: Symbol<'_>) -> Resolution {
    let group = Group::of(dll);
    if let Some(export) = group.and_then(|group| TABLE.find(group, symbol)) {
        return resolve_export(export, dll);
    }
    if group == Some(Group::Memory) || !policy.allows(dll) {
        return Resolution::Missing;
    }
    host_resolution(host::proc_address(dll, symbol))
}

/// Where one of our table's entries is bound.
fn resolve_export(export: &Export, dll: &str) -> Resolution {
    let class = match export.status {
        Status::Implemented => Class::Implemented,
        Status::Stub => Class::Stub,
        Status::HostPassThrough => {
            let name = Symbol::Name(export.name);
            let address = host::proc_address(dll, name)
                .or_else(|| host::proc_address(export.group.host_dll(), name));
            return host_resolution(address);
        }
    };
    match export.address() {
        Some(address) => Resolution::Found { address, class },
        None => Resolution::Missing,
    }
}

fn host_resolution(address: Option<usize>) -> Resolution {
    address.map_or(Resolution::Missing, |address| Resolution::Found {
        address,
        class: Class::HostPassThrough,
    })
}

/// A comparison result usable in constant contexts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Order {
    Less,
    Equal,
    Greater,
}

/// `(a_group, a_name)` against `(b_group, b_name)`, bytewise as `str`'s
/// `Ord` compares.
const fn compare(a_group: Group, a_name: &str, b_group: Group, b_name: &str) -> Order {
    let (a, b) = (a_group as u8, b_group as u8);
    if a != b {
        return if a < b { Order::Less } else { Order::Greater };
    }
    let (a, b) = (a_name.as_bytes(), b_name.as_bytes());
    let mut at = 0;
    while at < a.len() && at < b.len() {
        if a[at] != b[at] {
            return if a[at] < b[at] {
                Order::Less
            } else {
                Order::Greater
            };
        }
        at += 1;
    }
    if a.len() == b.len() {
        Order::Equal
    } else if a.len() < b.len() {
        Order::Less
    } else {
        Order::Greater
    }
}

/// Whether `exports` is strictly increasing by group and name.
const fn exports_sorted(exports: &[Export]) -> bool {
    let mut at = 1;
    while at < exports.len() {
        let (a, b) = (&exports[at - 1], &exports[at]);
        if !matches!(compare(a.group, a.name, b.group, b.name), Order::Less) {
            return false;
        }
        at += 1;
    }
    true
}

/// Whether `ordinals` is strictly increasing by group and ordinal.
const fn ordinals_sorted(ordinals: &[Ordinal]) -> bool {
    let mut at = 1;
    while at < ordinals.len() {
        let (a, b) = (&ordinals[at - 1], &ordinals[at]);
        let (ga, gb) = (a.group as u8, b.group as u8);
        if ga > gb || (ga == gb && a.ordinal >= b.ordinal) {
            return false;
        }
        at += 1;
    }
    true
}

#[cfg(test)]
#[path = "registry_tests.rs"]
mod tests;
