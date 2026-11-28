use std::ffi::OsString;
use std::path::Path;

use super::*;

fn units(text: &str) -> Vec<u16> {
    text.encode_utf16().collect()
}

fn text(units: &[u16]) -> String {
    String::from_utf16_lossy(units)
}

/// A map with `root` mounted read-write on `Q` and read-only on `R`.
fn map(root: &Path) -> DriveMap {
    let mut map = DriveMap::empty();
    map.mount('q', root, Access::ReadWrite).unwrap();
    map.mount('R', root, Access::ReadOnly).unwrap();
    map
}

fn translated(map: &DriveMap, path: &str) -> Option<String> {
    map.translate(&units(path))
        .unwrap()
        .map(|host| text(host.wide()))
}

#[test]
fn paths_on_a_drive_become_verbatim_host_paths_in_any_spelling() {
    let dir = tempfile::tempdir().unwrap();
    let map = map(dir.path());
    let root = format!(r"\\?\{}", dir.path().display());
    let expect = |tail: &str| Some(format!("{root}{tail}"));
    assert_eq!(translated(&map, r"Q:\a\b.txt"), expect(r"\a\b.txt"));
    assert_eq!(translated(&map, "q:/a/b.txt"), expect(r"\a\b.txt"));
    assert_eq!(translated(&map, r"\\?\Q:\a"), expect(r"\a"));
    assert_eq!(translated(&map, "Q:"), expect("\\"));
    assert_eq!(translated(&map, "Q:\\"), expect("\\"));
    assert_eq!(translated(&map, "Q:name"), expect(r"\name"));
    assert_eq!(translated(&map, r"Q:\a\\.\b\"), expect(r"\a\b\"));
}

#[test]
fn dot_dot_never_climbs_above_the_drive_folder() {
    let dir = tempfile::tempdir().unwrap();
    let map = map(dir.path());
    let root = format!(r"\\?\{}", dir.path().display());
    assert_eq!(translated(&map, r"Q:\a\..\b"), Some(format!(r"{root}\b")));
    assert_eq!(
        translated(&map, r"Q:\..\..\Windows\System32"),
        Some(format!(r"{root}\Windows\System32"))
    );
    assert_eq!(translated(&map, "Q:/a/../.."), Some(format!("{root}\\")));
}

#[test]
fn other_paths_are_not_ours() {
    let dir = tempfile::tempdir().unwrap();
    let map = map(dir.path());
    for path in [
        r"C:\Windows",
        "relative/path",
        "",
        r"\\server\share",
        "1:/x",
        "Z:",
    ] {
        assert_eq!(translated(&map, path), None, "{path:?}");
    }
}

#[test]
fn a_path_too_long_for_windows_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let map = map(dir.path());
    let long = format!("Q:/{}", "a".repeat(MAX_TITLE_STRING));
    assert_eq!(map.translate(&units(&long)), Err(HleError::PathTooLong));
}

#[test]
fn each_drive_keeps_its_access() {
    let dir = tempfile::tempdir().unwrap();
    let map = map(dir.path());
    let access = |path: &str| map.translate(&units(path)).unwrap().map(|t| t.access());
    assert_eq!(access("Q:/x"), Some(Access::ReadWrite));
    assert_eq!(access("R:/x"), Some(Access::ReadOnly));
}

#[test]
fn a_later_mount_of_a_letter_replaces_the_earlier_one() {
    let (first, second) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut map = DriveMap::empty();
    map.mount('G', first.path(), Access::ReadOnly).unwrap();
    map.mount('g', second.path(), Access::ReadOnly).unwrap();
    let host = translated(&map, "G:/x").unwrap();
    assert_eq!(host, format!(r"\\?\{}\x", second.path().display()));
}

#[test]
fn bad_letters_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut map = DriveMap::empty();
    assert!(matches!(
        map.mount('1', dir.path(), Access::ReadOnly),
        Err(DriveError::BadLetter('1'))
    ));
    assert!(matches!(
        map.mount('\u{e9}', dir.path(), Access::ReadOnly),
        Err(DriveError::BadLetter(_))
    ));
}

#[test]
fn storage_takes_the_highest_letter_the_host_and_map_leave_free() {
    let dir = tempfile::tempdir().unwrap();
    let mut map = DriveMap::empty();
    map.mount('Z', dir.path(), Access::ReadWrite).unwrap();
    // The host uses Y.
    let letter = map.mount_storage(dir.path(), 1 << 24).unwrap();
    assert_eq!(letter, 'X');
    assert_eq!(map.storage_drive(), Some('X'));
    assert!(map.is_mounted('x'));
    let mut full = DriveMap::empty();
    assert!(matches!(
        full.mount_storage(dir.path(), u32::MAX),
        Err(DriveError::NoFreeLetter)
    ));
}

#[test]
fn narrow_paths_are_judged_on_their_drive_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let map = map(dir.path());
    assert!(map.is_on_drive(b"Q:/x"));
    assert!(map.is_on_drive(br"\\?\r:\x"));
    assert!(!map.is_on_drive(b"C:/x"));
    assert!(!map.is_on_drive(b"Q"));
}

#[test]
fn a_unc_folder_is_mounted_in_its_verbatim_form() {
    let mut map = DriveMap::empty();
    map.mount('U', Path::new(r"\\server\share\dir\"), Access::ReadOnly)
        .unwrap();
    assert_eq!(
        translated(&map, "U:/f"),
        Some(r"\\?\UNC\server\share\dir\f".to_owned())
    );
}

#[test]
fn an_empty_root_is_the_current_directory() {
    let mut map = DriveMap::empty();
    map.mount('E', Path::new(""), Access::ReadOnly).unwrap();
    let cwd = std::env::current_dir().unwrap();
    let host = translated(&map, r"E:\a.rpf").unwrap();
    assert_eq!(host, format!(r"\\?\{}\a.rpf", cwd.display()));
}

#[test]
fn the_volume_root_of_a_drive_path_is_its_host_volume() {
    let root = volume_root(&units(r"\\?\C:\data\x")).unwrap();
    assert_eq!(text(&root), "\\\\?\\C:\\\0");
    assert_eq!(volume_root(&units(r"\\?\UNC\server\share")), None);
}

#[test]
fn a_title_gets_its_game_scratch_and_storage_drives_from_the_config() {
    let (game, data) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let env = |key: &str| match key {
        "PVI_GAME_DIR" => Some(OsString::from(game.path())),
        "PVI_DATA_DIR" => Some(OsString::from(data.path())),
        "PVI_CACHE_DIR" => Some(OsString::from(data.path().join("cache"))),
        _ => None,
    };
    let config = Config::resolve(None, &env).unwrap();
    let map = DriveMap::for_title(&config, "0000ABCD").unwrap();
    let game_file = map.translate(&units(r"G:\pack.rpf")).unwrap().unwrap();
    assert_eq!(game_file.access(), Access::ReadOnly);
    assert!(text(game_file.wide()).ends_with(r"\pack.rpf"));
    let temp = data.path().join("0000ABCD").join(TEMP_FOLDER);
    assert!(temp.is_dir());
    assert_eq!(
        translated(&map, "T:/t.bin"),
        Some(format!(r"\\?\{}\t.bin", temp.display()))
    );
    let storage = map.storage_drive().unwrap();
    assert!(data.path().join("0000ABCD").join(STORAGE_FOLDER).is_dir());
    assert!(map.is_mounted(storage) && storage != GAME_DRIVE && storage != TEMP_DRIVE);
}
