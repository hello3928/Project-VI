//! Tests of the configuration rule, with synthetic files and environments.

use super::*;

/// An environment lookup over a fixed list of variables.
fn env_of(vars: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> + use<> {
    let owned: Vec<(String, OsString)> = vars
        .iter()
        .map(|(key, value)| ((*key).to_owned(), OsString::from(value)))
        .collect();
    move |key: &str| {
        owned
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.clone())
    }
}

/// An environment with only `LOCALAPPDATA` set.
fn base_env() -> impl Fn(&str) -> Option<OsString> {
    env_of(&[(ENV_LOCAL_APP_DATA, r"C:\Users\u\AppData\Local")])
}

fn file(text: &str) -> ConfigSource<'_> {
    ConfigSource {
        path: Path::new(r"C:\cfg\pvi.toml"),
        text,
    }
}

const FULL_FILE: &str = r"
[paths]
game_dir = 'D:\file\game'
cache_dir = 'D:\file\cache'
data_dir = 'D:\file\data'
fidelityfx_dir = 'D:\file\ffx'
test_titles = ['D:\file\t1', 'D:\file\t2']
";

#[test]
fn file_values_are_used_when_the_environment_is_unset() {
    let config = Config::resolve(Some(file(FULL_FILE)), &base_env()).unwrap();
    assert_eq!(config.game_dir(), Some(Path::new(r"D:\file\game")));
    assert_eq!(config.cache_dir(), Path::new(r"D:\file\cache"));
    assert_eq!(config.data_dir(), Path::new(r"D:\file\data"));
    assert_eq!(config.fidelityfx_dir(), Some(Path::new(r"D:\file\ffx")));
    assert_eq!(
        config.test_titles(),
        [PathBuf::from(r"D:\file\t1"), PathBuf::from(r"D:\file\t2")]
    );
    assert_eq!(config.source(), Some(Path::new(r"C:\cfg\pvi.toml")));
}

#[test]
fn the_environment_overrides_every_file_value() {
    let env = env_of(&[
        (ENV_GAME_DIR, r"E:\env\game"),
        (ENV_CACHE_DIR, r"E:\env\cache"),
        (ENV_DATA_DIR, r"E:\env\data"),
        (ENV_FIDELITYFX_DIR, r"E:\env\ffx"),
        (ENV_TEST_TITLES, r"E:\env\t1"),
    ]);
    let config = Config::resolve(Some(file(FULL_FILE)), &env).unwrap();
    assert_eq!(config.game_dir(), Some(Path::new(r"E:\env\game")));
    assert_eq!(config.cache_dir(), Path::new(r"E:\env\cache"));
    assert_eq!(config.data_dir(), Path::new(r"E:\env\data"));
    assert_eq!(config.fidelityfx_dir(), Some(Path::new(r"E:\env\ffx")));
    assert_eq!(config.test_titles(), [PathBuf::from(r"E:\env\t1")]);
}

#[test]
fn an_empty_environment_value_counts_as_unset() {
    let env = env_of(&[
        (ENV_LOCAL_APP_DATA, r"C:\local"),
        (ENV_GAME_DIR, ""),
        (ENV_CACHE_DIR, ""),
        (ENV_TEST_TITLES, ""),
    ]);
    let config = Config::resolve(Some(file(FULL_FILE)), &env).unwrap();
    assert_eq!(config.game_dir(), Some(Path::new(r"D:\file\game")));
    assert_eq!(config.cache_dir(), Path::new(r"D:\file\cache"));
    assert_eq!(config.test_titles().len(), 2);
}

#[test]
fn without_a_file_cache_and_data_default_below_local_app_data() {
    let config = Config::resolve(None, &base_env()).unwrap();
    let base = Path::new(r"C:\Users\u\AppData\Local").join("pvi");
    assert_eq!(config.cache_dir(), base.join("cache"));
    assert_eq!(config.data_dir(), base.join("data"));
    assert_eq!(config.game_dir(), None);
    assert_eq!(config.fidelityfx_dir(), None);
    assert!(config.test_titles().is_empty());
    assert_eq!(config.source(), None);
}

#[test]
fn a_missing_local_app_data_is_an_error_only_when_a_default_is_needed() {
    let none = env_of(&[]);
    assert!(matches!(
        Config::resolve(None, &none),
        Err(ConfigError::NoDefaultBase { name: "cache", .. })
    ));
    let only_cache = env_of(&[(ENV_CACHE_DIR, r"E:\cache")]);
    assert!(matches!(
        Config::resolve(None, &only_cache),
        Err(ConfigError::NoDefaultBase { name: "data", .. })
    ));
    Config::resolve(Some(file(FULL_FILE)), &none).unwrap();
}

#[test]
fn test_titles_from_the_environment_split_on_semicolons_and_skip_empty_entries() {
    let env = env_of(&[
        (ENV_LOCAL_APP_DATA, r"C:\local"),
        (ENV_TEST_TITLES, r"E:\one;;E:\two;"),
    ]);
    let config = Config::resolve(None, &env).unwrap();
    assert_eq!(
        config.test_titles(),
        [PathBuf::from(r"E:\one"), PathBuf::from(r"E:\two")]
    );
}

#[test]
fn more_test_titles_than_the_ceiling_are_refused() {
    let many = vec![r"E:\t"; MAX_TEST_TITLES + 1].join(";");
    let env = env_of(&[(ENV_LOCAL_APP_DATA, r"C:\local"), (ENV_TEST_TITLES, &many)]);
    assert!(matches!(
        Config::resolve(None, &env),
        Err(ConfigError::TooManyTestTitles { count }) if count == MAX_TEST_TITLES + 1
    ));
    let at_ceiling = vec![r"E:\t"; MAX_TEST_TITLES].join(";");
    let env = env_of(&[
        (ENV_LOCAL_APP_DATA, r"C:\local"),
        (ENV_TEST_TITLES, &at_ceiling),
    ]);
    assert_eq!(
        Config::resolve(None, &env).unwrap().test_titles().len(),
        MAX_TEST_TITLES
    );
}

#[test]
fn a_file_without_a_paths_section_gives_the_defaults() {
    let config = Config::resolve(Some(file("")), &base_env()).unwrap();
    assert_eq!(config.game_dir(), None);
    assert!(config.cache_dir().ends_with(Path::new("pvi").join("cache")));
    assert_eq!(config.source(), Some(Path::new(r"C:\cfg\pvi.toml")));
}

#[test]
fn an_unknown_key_is_refused_and_the_error_names_the_file() {
    let text = "[paths]\ngame_dri = 'D:\\typo'\n";
    let error = Config::resolve(Some(file(text)), &base_env()).unwrap_err();
    assert!(matches!(error, ConfigError::Parse { .. }));
    assert!(error.to_string().contains(r"C:\cfg\pvi.toml"), "{error}");
}

#[test]
fn an_unknown_section_is_refused() {
    let text = "[path]\ngame_dir = 'D:\\game'\n";
    assert!(matches!(
        Config::resolve(Some(file(text)), &base_env()),
        Err(ConfigError::Parse { .. })
    ));
}

#[test]
fn malformed_toml_is_refused() {
    assert!(matches!(
        Config::resolve(Some(file("[paths\n")), &base_env()),
        Err(ConfigError::Parse { .. })
    ));
}

#[test]
fn the_repository_example_config_parses() {
    let text = include_str!("../../../../pvi.example.toml");
    let config = Config::resolve(Some(file(text)), &base_env()).unwrap();
    assert!(config.game_dir().is_some());
    assert!(config.test_titles().is_empty());
}

#[test]
fn require_game_dir_says_how_to_set_it_when_unset() {
    let config = Config::resolve(None, &base_env()).unwrap();
    let error = config.require_game_dir().unwrap_err();
    assert!(error.to_string().contains(ENV_GAME_DIR), "{error}");
    let config = Config::resolve(Some(file(FULL_FILE)), &base_env()).unwrap();
    assert_eq!(
        config.require_game_dir().unwrap(),
        Path::new(r"D:\file\game")
    );
}

#[test]
fn an_explicit_config_file_that_does_not_exist_is_an_error() {
    let tmp = tempfile::tempdir().unwrap();
    let missing = tmp.path().join("missing.toml");
    let env = env_of(&[(ENV_CONFIG, missing.to_str().unwrap())]);
    assert!(matches!(
        config_path(&env),
        Err(ConfigError::ExplicitFileMissing { path }) if path == missing
    ));
}

#[test]
fn an_explicit_config_file_that_exists_is_chosen() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("custom.toml");
    std::fs::write(&path, FULL_FILE).unwrap();
    let env = env_of(&[(ENV_CONFIG, path.to_str().unwrap())]);
    assert_eq!(config_path(&env).unwrap(), Some(path.clone()));
    let text = read_capped(&path).unwrap();
    assert_eq!(text, FULL_FILE);
}

#[test]
fn a_config_file_over_the_ceiling_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("big.toml");
    let size = usize::try_from(MAX_CONFIG_BYTES).unwrap() + 1;
    std::fs::write(&path, "#".repeat(size)).unwrap();
    assert!(matches!(
        read_capped(&path),
        Err(ConfigError::TooLarge { .. })
    ));
    std::fs::write(&path, "#".repeat(size - 1)).unwrap();
    read_capped(&path).unwrap();
}

#[test]
fn a_subdir_outside_the_repository_is_created() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = tmp.path().join("cache");
    let env = env_of(&[
        (ENV_CACHE_DIR, cache.to_str().unwrap()),
        (ENV_DATA_DIR, tmp.path().join("data").to_str().unwrap()),
    ]);
    let config = Config::resolve(None, &env).unwrap();
    let shaders = config.cache_subdir("shaders").unwrap();
    assert_eq!(shaders, cache.join("shaders"));
    assert!(shaders.is_dir());
    assert!(config.data_subdir("saves").unwrap().is_dir());
}

#[test]
fn a_subdir_inside_the_repository_is_refused_and_not_created() {
    let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("no-such-cache");
    let env = env_of(&[
        (ENV_CACHE_DIR, inside.to_str().unwrap()),
        (ENV_DATA_DIR, inside.to_str().unwrap()),
    ]);
    let config = Config::resolve(None, &env).unwrap();
    assert!(matches!(
        config.cache_subdir("x"),
        Err(ConfigError::Policy(PolicyError::InsideRepo { .. }))
    ));
    assert!(matches!(
        config.data_subdir("x"),
        Err(ConfigError::Policy(PolicyError::InsideRepo { .. }))
    ));
    assert!(!inside.exists());
}

#[test]
fn a_subdir_name_must_be_one_plain_component() {
    let tmp = tempfile::tempdir().unwrap();
    let env = env_of(&[
        (ENV_CACHE_DIR, tmp.path().to_str().unwrap()),
        (ENV_DATA_DIR, tmp.path().to_str().unwrap()),
    ]);
    let config = Config::resolve(None, &env).unwrap();
    for name in ["", ".", "..", r"a\b", "a/b", r"C:\abs", r"\rooted"] {
        assert!(
            matches!(
                config.cache_subdir(name),
                Err(ConfigError::BadSubdirName { .. })
            ),
            "{name:?} was accepted"
        );
    }
}
