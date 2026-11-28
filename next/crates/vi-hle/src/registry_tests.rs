use super::*;

extern "system" fn probe_a() -> u32 {
    1
}

extern "system" fn probe_b() -> u32 {
    2
}

static SYNTHETIC: &[Export] = &[
    Export::implemented(Group::Kernel, "Alpha", Family::Time, probe_a as *const ()),
    Export::stub(Group::Kernel, "Beta", Family::Sync, probe_b as *const ()),
    Export::host(Group::Kernel, "GetTickCount64", Family::Time),
    Export::implemented(Group::Crt, "Alpha", Family::Files, probe_b as *const ()),
];

static SYNTHETIC_ORDINALS: &[Ordinal] = &[
    Ordinal {
        group: Group::Kernel,
        ordinal: 7,
        name: "Beta",
    },
    Ordinal {
        group: Group::Crt,
        ordinal: 1,
        name: "Alpha",
    },
];

const SYNTHETIC_TABLE: ExportTable = ExportTable::new(SYNTHETIC, SYNTHETIC_ORDINALS);

#[test]
fn dll_names_fold_to_their_group_in_any_case() {
    assert_eq!(Group::of("KERNEL32.DLL"), Some(Group::Kernel));
    assert_eq!(Group::of("kernelbase"), Some(Group::Kernel));
    assert_eq!(
        Group::of("api-ms-win-core-synch-l1-2-0.dll"),
        Some(Group::Kernel)
    );
    assert_eq!(
        Group::of("API-MS-WIN-CRT-STDIO-L1-1-0.DLL"),
        Some(Group::Crt)
    );
    assert_eq!(Group::of("ucrtbase.dll"), Some(Group::Crt));
    assert_eq!(Group::of("msvcp140.dll"), Some(Group::Msvcp));
    assert_eq!(Group::of("xmem.dll"), Some(Group::Memory));
    assert_eq!(Group::of("msvcp140_1.dll"), None);
    assert_eq!(Group::of("kernel33.dll"), None);
    assert_eq!(Group::of(".dll"), None);
    assert_eq!(Group::of(&"k".repeat(MAX_DLL_NAME + 1)), None);
}

#[test]
fn lookups_find_names_and_ordinals_and_nothing_else() {
    let table = SYNTHETIC_TABLE;
    let alpha = table.lookup("kernel32.dll", Symbol::Name("Alpha")).unwrap();
    assert_eq!(alpha.address(), Some(probe_a as *const () as usize));
    let crt_alpha = table.lookup("ucrtbase.dll", Symbol::Ordinal(1)).unwrap();
    assert_eq!(crt_alpha.family(), Family::Files);
    let beta = table.lookup("api-ms-win-core-x-l1-1-0.dll", Symbol::Ordinal(7));
    assert_eq!(beta.map(Export::status), Some(Status::Stub));
    assert!(
        table
            .lookup("kernel32.dll", Symbol::Name("alpha"))
            .is_none()
    );
    assert!(table.lookup("kernel32.dll", Symbol::Ordinal(8)).is_none());
    assert!(table.lookup("other.dll", Symbol::Name("Alpha")).is_none());
}

#[test]
fn the_crate_table_is_sorted_unique_and_complete() {
    let exports = TABLE.exports();
    for pair in exports.windows(2) {
        assert!(
            (pair[0].group(), pair[0].name()) < (pair[1].group(), pair[1].name()),
            "{} before {}",
            pair[0].name(),
            pair[1].name()
        );
    }
    for export in exports {
        let has_address = export.address().is_some();
        assert_eq!(
            has_address,
            export.status() != Status::HostPassThrough,
            "{}",
            export.name()
        );
        assert_eq!(
            TABLE
                .find(export.group(), Symbol::Name(export.name()))
                .map(Export::name),
            Some(export.name())
        );
    }
}

#[test]
fn every_pass_through_entry_exists_on_this_host() {
    for export in TABLE.exports() {
        if export.status() == Status::HostPassThrough {
            let resolution = resolve_with(
                &HostPolicy::NONE,
                export.group().host_dll(),
                Symbol::Name(export.name()),
            );
            assert!(
                matches!(
                    resolution,
                    Resolution::Found {
                        class: Class::HostPassThrough,
                        ..
                    }
                ),
                "{}",
                export.name()
            );
        }
    }
}

#[test]
fn our_functions_win_over_the_host_under_any_policy() {
    for policy in [HostPolicy::DEFAULT, HostPolicy::NONE] {
        let resolution = resolve_with(
            &policy,
            "api-ms-win-core-file-l1-1-0.dll",
            Symbol::Name("CreateFileW"),
        );
        let ours = TABLE
            .lookup("kernel32.dll", Symbol::Name("CreateFileW"))
            .and_then(Export::address);
        assert_eq!(
            resolution,
            Resolution::Found {
                address: ours.unwrap(),
                class: Class::Implemented
            }
        );
    }
}

#[test]
fn the_policy_decides_what_the_table_does_not_have() {
    let sleep = Symbol::Name("Beep");
    assert!(matches!(
        resolve("kernel32.dll", sleep),
        Resolution::Found {
            class: Class::HostPassThrough,
            ..
        }
    ));
    assert_eq!(
        resolve_with(&HostPolicy::NONE, "kernel32.dll", sleep),
        Resolution::Missing
    );
    assert_eq!(
        resolve("wininet.dll", Symbol::Name("InternetOpenW")),
        Resolution::Missing
    );
    assert_eq!(
        resolve("kernel32.dll", Symbol::Name("NoSuchExport")),
        Resolution::Missing
    );
}

#[test]
fn a_stub_resolves_as_a_stub() {
    let resolution = resolve("kernel32.dll", Symbol::Name("SetFileIoOverlappedRange"));
    assert!(matches!(
        resolution,
        Resolution::Found {
            class: Class::Stub,
            ..
        }
    ));
}

#[test]
fn counts_by_status_cover_the_table() {
    let count = |status| {
        TABLE
            .exports()
            .iter()
            .filter(|e| e.status() == status)
            .count()
    };
    let (implemented, host, stub) = (
        count(Status::Implemented),
        count(Status::HostPassThrough),
        count(Status::Stub),
    );
    assert_eq!(implemented + host + stub, TABLE.exports().len());
    assert!(implemented > 0 && host > 0 && stub > 0);
}
