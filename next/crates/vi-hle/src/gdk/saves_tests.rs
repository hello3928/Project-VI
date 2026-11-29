use super::*;

/// A fresh provider folder of the test's, removed when dropped.
struct Root(tempfile::TempDir);

impl Root {
    fn new() -> Self {
        Self(tempfile::tempdir().unwrap())
    }

    fn path(&self) -> &Path {
        self.0.path()
    }
}

/// Commits `blobs` as version `number` of container `name` under `root`.
fn save(root: &Path, number: u64, name: &str, blobs: &[(&str, &[u8])]) -> PathBuf {
    let dir = container_dir(root, name);
    std::fs::create_dir_all(&dir).unwrap();
    let sources: Vec<_> = blobs.iter().map(|&(n, d)| (n, Source::Data(d))).collect();
    commit(&dir, number, name, "shown", &sources).unwrap();
    dir
}

#[test]
fn names_become_safe_file_names_and_distinct_folders() {
    assert_eq!(file_name("Slot_1-a"), "Slot_1-a");
    assert_eq!(file_name("a/b.c"), "a%2Fb%2Ec");
    let root = Path::new("r");
    assert_ne!(container_dir(root, "Save"), container_dir(root, "save"));
    let long = "x".repeat(300);
    let dir = container_dir(root, &long);
    let folder = dir.file_name().unwrap().to_string_lossy().into_owned();
    assert_eq!(folder.len(), READABLE + 1 + 16);
}

#[test]
fn container_names_follow_the_documented_rules() {
    for good in ["save", "a/b_c/slot-1.dat", "S.1"] {
        assert!(valid_container(good), "{good}");
    }
    for bad in ["", "a/", "x.", "a..b", "a-b/c", "sp ace", &"y".repeat(257)] {
        assert!(!valid_container(bad), "{bad}");
    }
}

#[test]
fn manifests_round_trip_and_bad_ones_are_refused() {
    let bytes = manifest("name", "shown", &["one", "two"]);
    let names = parse_manifest(&bytes).unwrap();
    assert_eq!(names, ["name", "shown", "one", "two"]);
    assert_eq!(parse_manifest(&bytes[..bytes.len() - 1]), None);
    assert_eq!(parse_manifest(&manifest("only", "", &[])[..8]), None);
    assert_eq!(version_number("v12"), Some(12));
    for other in ["v0", "v01", "v+1", "x1", "v1.new"] {
        assert_eq!(version_number(other), None, "{other}");
    }
}

#[test]
fn a_committed_version_reads_back_with_its_blobs() {
    let root = Root::new();
    let dir = save(root.path(), 1, "slot", &[("a", b"12345"), ("b", b"")]);
    let version = current(&dir).unwrap().unwrap();
    assert_eq!(
        (version.name.as_str(), version.display.as_str()),
        ("slot", "shown")
    );
    assert_eq!(version.blobs, ["a", "b"]);
    assert_eq!(version.total(), 5);
    assert_eq!(std::fs::read(version.blob(0)).unwrap(), b"12345");
    assert_eq!(current_named(&dir, "other").unwrap(), None);
    assert_eq!(containers(root.path()), [("slot".to_owned(), dir.clone())]);
    assert_eq!(used_bytes(root.path()), 5);
}

#[test]
fn the_newest_readable_version_wins_and_leftovers_go() {
    let root = Root::new();
    let dir = save(root.path(), 1, "slot", &[("a", b"old")]);
    save(root.path(), 2, "slot", &[("a", b"new!")]);
    std::fs::create_dir(dir.join("v3.new")).unwrap();
    std::fs::create_dir(dir.join("v4")).unwrap(); // no manifest: unreadable
    let version = current(&dir).unwrap().unwrap();
    assert_eq!(version.dir, dir.join("v2"));
    assert_eq!(
        version.highest, 4,
        "the next commit goes above every number"
    );
    assert!(!dir.join("v1").exists(), "older versions removed");
    assert!(!dir.join("v3.new").exists(), "unfinished versions removed");
    assert!(dir.join("v4").exists(), "an unreadable newer folder stays");
}

#[test]
fn versions_none_of_which_reads_are_an_error_and_kept() {
    let root = Root::new();
    let dir = container_dir(root.path(), "slot");
    std::fs::create_dir_all(dir.join("v1")).unwrap();
    assert!(current(&dir).is_err());
    assert!(dir.join("v1").exists());
    assert_eq!(
        current_named(&root.path().join("none"), "slot").unwrap(),
        None
    );
}

#[test]
fn a_kept_blob_is_linked_into_the_next_version() {
    let root = Root::new();
    let dir = save(root.path(), 1, "slot", &[("a", b"keep")]);
    let first = current(&dir).unwrap().unwrap();
    let kept = vec![
        ("a", Source::Kept(first.blob(0))),
        ("b", Source::Data(b"x")),
    ];
    commit(&dir, 2, "slot", "", &kept).unwrap();
    let second = current(&dir).unwrap().unwrap();
    assert_eq!(second.blobs, ["a", "b"]);
    assert_eq!(std::fs::read(second.blob(0)).unwrap(), b"keep");
}

#[test]
fn deleting_a_container_removes_it_and_a_missing_one_is_no_error() {
    let root = Root::new();
    let dir = save(root.path(), 1, "slot", &[("a", b"1")]);
    delete(root.path(), "slot").unwrap();
    assert!(!dir.exists());
    assert!(containers(root.path()).is_empty());
    delete(root.path(), "slot").unwrap();
    std::fs::create_dir(root.path().join("x~0.gone")).unwrap();
    assert!(containers(root.path()).is_empty());
    assert!(
        !root.path().join("x~0.gone").exists(),
        "deletion leftovers go"
    );
}

#[test]
fn an_update_fits_the_quota_and_the_disk_or_says_which_it_does_not() {
    assert_eq!(no_room(10, 0, 0, 100), None);
    assert_eq!(
        no_room(QUOTA_BYTES + 1, 0, 0, u64::MAX),
        Some(RoomError::Quota)
    );
    assert_eq!(
        no_room(10, 10, QUOTA_BYTES, u64::MAX),
        None,
        "replacing frees room"
    );
    assert_eq!(no_room(10, 0, 0, 9), Some(RoomError::Disk));
}
