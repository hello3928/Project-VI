//! A small PE32+ writer and the synthetic image the tests map: our own
//! bytes, laid out like a linker would, with every table this crate reads.
#![allow(dead_code, reason = "each test binary uses a different part")]

pub mod writer;

use vi_image::pe::Rva;
use vi_image::{MappedImage, Provider, Resolution, Resolver};
use writer::{Bytes, PeWriter};

/// Section RVAs of the synthetic image; each section is one page.
pub const TEXT: u32 = 0x1000;
pub const RDATA: u32 = 0x2000;
pub const DATA: u32 = 0x3000;
pub const PDATA: u32 = 0x4000;
pub const RELOC: u32 = 0x5000;

/// Functions in `.text`, as offsets from `TEXT`.
pub const F_CONST: u32 = 0x00;
pub const F_IMPORT_NAME: u32 = 0x10;
pub const F_IMPORT_ORDINAL: u32 = 0x20;
pub const F_UNRESOLVED: u32 = 0x30;
pub const F_DELAYED: u32 = 0x40;
pub const F_READ_POINTER: u32 = 0x50;
pub const F_TLS_ADD: u32 = 0x60;
pub const F_TLS_CALLBACK: u32 = 0x80;
pub const F_FAULT: u32 = 0x90;
pub const F_EXPORTED: u32 = 0xA0;
/// Every function, sorted, with its length (for `.pdata`).
const FUNCTIONS: [(u32, u32); 10] = [
    (F_CONST, 6),
    (F_IMPORT_NAME, 6),
    (F_IMPORT_ORDINAL, 6),
    (F_UNRESOLVED, 6),
    (F_DELAYED, 6),
    (F_READ_POINTER, 8),
    (F_TLS_ADD, 19),
    (F_TLS_CALLBACK, 13),
    (F_FAULT, 8),
    (F_EXPORTED, 6),
];

/// Tables in `.rdata`, as offsets from `RDATA`.
const IMPORT_DESCRIPTORS: u32 = 0x000;
const INT_A: u32 = 0x100;
const INT_B: u32 = 0x120;
pub const IAT_A: u32 = 0x140;
pub const IAT_B: u32 = 0x160;
const HINT_NAME_A: u32 = 0x200;
const HINT_NAME_B: u32 = 0x220;
const NAME_A: u32 = 0x240;
const NAME_B: u32 = 0x260;
const DELAY_DESCRIPTORS: u32 = 0x300;
const DELAY_NAME: u32 = 0x340;
const DELAY_INT: u32 = 0x380;
const HINT_NAME_DELAYED: u32 = 0x3A0;
const EXPORT_DIRECTORY: u32 = 0x400;
const EXPORT_FUNCTIONS: u32 = 0x440;
const EXPORT_NAMES: u32 = 0x450;
const EXPORT_ORDINALS: u32 = 0x460;
const EXPORT_DLL_NAME: u32 = 0x470;
const FORWARDER: u32 = 0x480;
const NAME_FORWARD: u32 = 0x4A0;
const NAME_SEVEN: u32 = 0x4C0;
const UNWIND_INFO: u32 = 0x600;
const DEBUG_DIRECTORY: u32 = 0x700;
const CODEVIEW: u32 = 0x720;
pub const LOAD_CONFIG: u32 = 0x800;
const LOAD_CONFIG_SIZE: u32 = 148;

/// Data in `.data`, as offsets from `DATA`.
pub const DATA_POINTER: u32 = 0x00;
pub const CALLBACK_REASON: u32 = 0x08;
pub const CALLBACK_COUNT: u32 = 0x0C;
pub const TLS_INDEX: u32 = 0x10;
pub const TLS_DIRECTORY: u32 = 0x20;
pub const DELAY_IAT: u32 = 0x50;
pub const COOKIE: u32 = 0x60;
pub const TLS_CALLBACKS: u32 = 0x80;
pub const TLS_TEMPLATE: u32 = 0x100;
/// The template: four dwords, then 16 bytes of zero fill.
pub const TLS_VALUES: [u32; 4] = [0x1111_1111, 1000, 0x2222, 0x3333];
pub const TLS_ZERO_FILL: u32 = 0x10;

/// The import names and ordinal the synthetic image uses.
pub const DLL_A: &str = "probe-alpha.dll";
pub const DLL_B: &str = "probe-beta.dll";
pub const DLL_DELAYED: &str = "probe-delayed.dll";
pub const NAMED_IMPORT: &str = "alpha_one";
pub const ORDINAL_IMPORT: u16 = 7;
pub const MISSING_IMPORT: &str = "beta_missing";
pub const DELAYED_IMPORT: &str = "delayed_fn";
pub const PDB_PATH: &str = "synthetic.pdb";
pub const PDB_GUID: [u8; 16] = *b"0123456789abcdef";
pub const PDB_AGE: u32 = 3;

/// A preferred base for test `n` of a binary, so tests running in
/// parallel do not compete for one.
pub fn base_for(n: u64) -> u64 {
    0x7_0000_0000 + n * 0x1000_0000
}

/// The RVA of a function in `.text`.
pub fn text(offset: u32) -> Rva {
    Rva(TEXT + offset)
}

/// The synthetic image linked for `image_base`.
pub fn synthetic_image(image_base: u64) -> Vec<u8> {
    let mut pe = PeWriter::new(image_base);
    pe.entry = TEXT + F_CONST;
    pe.section(*b".text\0\0\0", TEXT, text_section(), 0x6000_0020);
    pe.section(
        *b".rdata\0\0",
        RDATA,
        rdata_section(image_base, &pe),
        0x4000_0040,
    );
    pe.section(*b".data\0\0\0", DATA, data_section(image_base), 0xC000_0040);
    pe.section(*b".pdata\0\0", PDATA, pdata_section(), 0x4000_0040);
    let relocations = reloc_section();
    let relocation_size = relocations.len_used();
    pe.section(*b".reloc\0\0", RELOC, relocations, 0x4200_0040);
    pe.directory(0, RDATA + EXPORT_DIRECTORY, 0x100);
    pe.directory(1, RDATA + IMPORT_DESCRIPTORS, 60);
    pe.directory(3, PDATA, u32::try_from(FUNCTIONS.len() * 12).unwrap());
    pe.directory(5, RELOC, relocation_size);
    pe.directory(6, RDATA + DEBUG_DIRECTORY, 28);
    pe.directory(9, DATA + TLS_DIRECTORY, 40);
    pe.directory(10, RDATA + LOAD_CONFIG, LOAD_CONFIG_SIZE);
    pe.directory(12, RDATA + IAT_A, 0x30);
    pe.directory(13, RDATA + DELAY_DESCRIPTORS, 64);
    pe.build()
}

/// `jmp qword [rip + to]`, the shape of a call through the IAT.
fn jump_through(code: &mut Bytes, at: u32, slot: u32) {
    let next = TEXT + at + 6;
    code.put(at, &[0xFF, 0x25]);
    code.put_i32(at + 2, rel(slot, next));
}

fn rel(target: u32, next: u32) -> i32 {
    i32::try_from(i64::from(target) - i64::from(next)).unwrap()
}

fn text_section() -> Bytes {
    let mut code = Bytes::new(0x1000);
    code.put(F_CONST, &[0xB8, 42, 0, 0, 0, 0xC3]);
    jump_through(&mut code, F_IMPORT_NAME, RDATA + IAT_A);
    jump_through(&mut code, F_IMPORT_ORDINAL, RDATA + IAT_A + 8);
    jump_through(&mut code, F_UNRESOLVED, RDATA + IAT_B);
    jump_through(&mut code, F_DELAYED, DATA + DELAY_IAT);
    // mov rax, [rip + DATA_POINTER]; ret
    code.put(F_READ_POINTER, &[0x48, 0x8B, 0x05]);
    code.put_i32(
        F_READ_POINTER + 3,
        rel(DATA + DATA_POINTER, TEXT + F_READ_POINTER + 7),
    );
    code.put(F_READ_POINTER + 7, &[0xC3]);
    // mov rax, gs:[0x58]; mov rax, [rax]; add [rax+4], ecx; mov eax, [rax+4]; ret
    code.put(
        F_TLS_ADD,
        &[
            0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0, 0x48, 0x8B, 0x00, 0x01, 0x48, 0x04, 0x8B,
            0x40, 0x04, 0xC3,
        ],
    );
    // mov [rip + reason], edx; inc dword [rip + count]; ret
    let at = F_TLS_CALLBACK;
    code.put(at, &[0x89, 0x15]);
    code.put_i32(at + 2, rel(DATA + CALLBACK_REASON, TEXT + at + 6));
    code.put(at + 6, &[0xFF, 0x05]);
    code.put_i32(at + 8, rel(DATA + CALLBACK_COUNT, TEXT + at + 12));
    code.put(at + 12, &[0xC3]);
    // mov eax, [0]; ret
    code.put(F_FAULT, &[0x8B, 0x04, 0x25, 0, 0, 0, 0, 0xC3]);
    code.put(F_EXPORTED, &[0xB8, 7, 0, 0, 0, 0xC3]);
    code
}

fn rdata_section(image_base: u64, pe: &PeWriter) -> Bytes {
    let mut r = Bytes::new(0x1000);
    imports(&mut r);
    delay_imports(&mut r);
    exports(&mut r);
    r.put(UNWIND_INFO, &[1, 0, 0, 0]);
    // The debug directory: one CodeView entry, found by its file offset.
    let record_len = 24 + PDB_PATH.len() + 1;
    r.put_u32(DEBUG_DIRECTORY + 12, 2);
    r.put_u32(DEBUG_DIRECTORY + 16, u32::try_from(record_len).unwrap());
    r.put_u32(DEBUG_DIRECTORY + 20, RDATA + CODEVIEW);
    r.put_u32(DEBUG_DIRECTORY + 24, pe.next_raw_offset() + CODEVIEW);
    r.put(CODEVIEW, b"RSDS");
    r.put(CODEVIEW + 4, &PDB_GUID);
    r.put_u32(CODEVIEW + 20, PDB_AGE);
    r.put_c_str(CODEVIEW + 24, PDB_PATH);
    r.put_u32(LOAD_CONFIG, LOAD_CONFIG_SIZE);
    r.put_u64(LOAD_CONFIG + 88, image_base + u64::from(DATA + COOKIE));
    r
}

fn imports(r: &mut Bytes) {
    let descriptor = |r: &mut Bytes, at: u32, lookup: u32, name: u32, iat: u32| {
        r.put_u32(at, RDATA + lookup);
        r.put_u32(at + 12, RDATA + name);
        r.put_u32(at + 16, RDATA + iat);
    };
    descriptor(r, IMPORT_DESCRIPTORS, INT_A, NAME_A, IAT_A);
    descriptor(r, IMPORT_DESCRIPTORS + 20, INT_B, NAME_B, IAT_B);
    for table in [INT_A, IAT_A] {
        r.put_u64(table, u64::from(RDATA + HINT_NAME_A));
        r.put_u64(table + 8, 1 << 63 | u64::from(ORDINAL_IMPORT));
    }
    for table in [INT_B, IAT_B] {
        r.put_u64(table, u64::from(RDATA + HINT_NAME_B));
    }
    r.put_u16(HINT_NAME_A, 3);
    r.put_c_str(HINT_NAME_A + 2, NAMED_IMPORT);
    r.put_c_str(HINT_NAME_B + 2, MISSING_IMPORT);
    r.put_c_str(NAME_A, DLL_A);
    r.put_c_str(NAME_B, DLL_B);
}

fn delay_imports(r: &mut Bytes) {
    let at = DELAY_DESCRIPTORS;
    r.put_u32(at, 1); // RVA-based
    r.put_u32(at + 4, RDATA + DELAY_NAME);
    r.put_u32(at + 8, DATA + 0x48);
    r.put_u32(at + 12, DATA + DELAY_IAT);
    r.put_u32(at + 16, RDATA + DELAY_INT);
    r.put_c_str(DELAY_NAME, DLL_DELAYED);
    r.put_u64(DELAY_INT, u64::from(RDATA + HINT_NAME_DELAYED));
    r.put_c_str(HINT_NAME_DELAYED + 2, DELAYED_IMPORT);
}

/// Ordinal base 5: ordinal 5 is `probe_seven`, 6 is unused, 7 forwards.
fn exports(r: &mut Bytes) {
    let at = EXPORT_DIRECTORY;
    r.put_u32(at + 12, RDATA + EXPORT_DLL_NAME);
    r.put_u32(at + 16, 5);
    r.put_u32(at + 20, 3);
    r.put_u32(at + 24, 2);
    r.put_u32(at + 28, RDATA + EXPORT_FUNCTIONS);
    r.put_u32(at + 32, RDATA + EXPORT_NAMES);
    r.put_u32(at + 36, RDATA + EXPORT_ORDINALS);
    r.put_u32(EXPORT_FUNCTIONS, TEXT + F_EXPORTED);
    r.put_u32(EXPORT_FUNCTIONS + 8, RDATA + FORWARDER);
    r.put_u32(EXPORT_NAMES, RDATA + NAME_FORWARD);
    r.put_u32(EXPORT_NAMES + 4, RDATA + NAME_SEVEN);
    r.put_u16(EXPORT_ORDINALS, 2);
    r.put_u16(EXPORT_ORDINALS + 2, 0);
    r.put_c_str(EXPORT_DLL_NAME, "synthetic.dll");
    r.put_c_str(FORWARDER, "other.target_fn");
    r.put_c_str(NAME_FORWARD, "probe_forward");
    r.put_c_str(NAME_SEVEN, "probe_seven");
}

fn data_section(image_base: u64) -> Bytes {
    let va = |rva: u32| image_base + u64::from(rva);
    let mut d = Bytes::new(0x1000);
    d.put_u64(DATA_POINTER, va(TEXT + F_CONST));
    d.put_u32(CALLBACK_REASON, u32::MAX);
    d.put_u32(TLS_INDEX, 5);
    let tls = TLS_DIRECTORY;
    d.put_u64(tls, va(DATA + TLS_TEMPLATE));
    d.put_u64(tls + 8, va(DATA + TLS_TEMPLATE + 16));
    d.put_u64(tls + 16, va(DATA + TLS_INDEX));
    d.put_u64(tls + 24, va(DATA + TLS_CALLBACKS));
    d.put_u32(tls + 32, TLS_ZERO_FILL);
    d.put_u32(tls + 36, 0x0050_0000); // IMAGE_SCN_ALIGN_16BYTES
    d.put_u64(COOKIE, 0x2B99_2DDF_A232);
    d.put_u64(TLS_CALLBACKS, va(TEXT + F_TLS_CALLBACK));
    for (index, value) in TLS_VALUES.iter().enumerate() {
        d.put_u32(TLS_TEMPLATE + 4 * u32::try_from(index).unwrap(), *value);
    }
    d
}

fn pdata_section() -> Bytes {
    let mut p = Bytes::new(0x1000);
    for (index, (offset, len)) in FUNCTIONS.iter().enumerate() {
        let at = u32::try_from(index * 12).unwrap();
        p.put_u32(at, TEXT + offset);
        p.put_u32(at + 4, TEXT + offset + len);
        p.put_u32(at + 8, RDATA + UNWIND_INFO);
    }
    p
}

/// The `.data` pointers and the load configuration's cookie pointer.
pub const DIR64_TARGETS: [u32; 7] = [
    DATA + DATA_POINTER,
    DATA + TLS_DIRECTORY,
    DATA + TLS_DIRECTORY + 8,
    DATA + TLS_DIRECTORY + 16,
    DATA + TLS_DIRECTORY + 24,
    DATA + TLS_CALLBACKS,
    RDATA + LOAD_CONFIG + 88,
];

fn reloc_section() -> Bytes {
    let mut r = Bytes::new(0x1000);
    // Block 1: page DATA, six DIR64 and two ABSOLUTE entries (24 bytes).
    r.put_u32(0, DATA);
    r.put_u32(4, 24);
    for (index, target) in DIR64_TARGETS[..6].iter().enumerate() {
        let at = 8 + 2 * u32::try_from(index).unwrap();
        r.put_u16(at, 0xA000 | u16::try_from(target - DATA).unwrap());
    }
    // Block 2: page RDATA, one DIR64 and one ABSOLUTE entry (12 bytes).
    r.put_u32(24, RDATA);
    r.put_u32(28, 12);
    r.put_u16(
        32,
        0xA000 | u16::try_from(DIR64_TARGETS[6] - RDATA).unwrap(),
    );
    r.mark_used(36);
    r
}

/// Resolves the synthetic image's imports to host functions, except
/// `beta_missing`.
pub struct HostFunctions;

pub extern "system" fn alpha_one() -> u64 {
    101
}
pub extern "system" fn alpha_ordinal() -> u64 {
    102
}
pub extern "system" fn delayed() -> u64 {
    103
}

fn address(function: extern "system" fn() -> u64) -> usize {
    function as usize
}

impl Resolver for HostFunctions {
    fn resolve(&self, dll: &str, symbol: &vi_image::pe::ImportSymbol) -> Resolution {
        use vi_image::pe::ImportSymbol;
        let address = match (dll, symbol) {
            (DLL_A, ImportSymbol::Name { name, .. }) if name == NAMED_IMPORT => address(alpha_one),
            (DLL_A, ImportSymbol::Ordinal(ORDINAL_IMPORT)) => address(alpha_ordinal),
            (DLL_DELAYED, ImportSymbol::Name { name, .. }) if name == DELAYED_IMPORT => {
                address(delayed)
            }
            _ => return Resolution::Unresolved,
        };
        Resolution::Found {
            address,
            provider: Provider::Host,
        }
    }
}

/// A function of the mapped image with no arguments.
pub fn function0(image: &MappedImage, rva: Rva) -> extern "system" fn() -> u64 {
    let address = image.address_of(rva).unwrap();
    // SAFETY: tests only name RVAs of functions this file wrote, which have
    // this signature.
    unsafe { std::mem::transmute::<usize, extern "system" fn() -> u64>(address) }
}

/// A function of the mapped image with one `u32` argument.
pub fn function1(image: &MappedImage, rva: Rva) -> extern "system" fn(u32) -> u32 {
    let address = image.address_of(rva).unwrap();
    // SAFETY: as for `function0`.
    unsafe { std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(address) }
}

/// Reads a `u32` of the mapped image.
pub fn read_u32(image: &MappedImage, rva: u32) -> u32 {
    let address = image.address_of(Rva(rva)).unwrap();
    // SAFETY: the address is inside the mapped, readable image.
    unsafe { std::ptr::read_volatile(address as *const u32) }
}

/// Reads a `u64` of the mapped image.
pub fn read_u64(image: &MappedImage, rva: u32) -> u64 {
    let address = image.address_of(Rva(rva)).unwrap();
    // SAFETY: the address is inside the mapped, readable image.
    unsafe { std::ptr::read_volatile(address as *const u64) }
}
