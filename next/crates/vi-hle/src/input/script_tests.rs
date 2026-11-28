use super::*;

fn pad_of(control: Control) -> PadState {
    let mut pad = PadState::default();
    control.hold(&mut pad);
    pad
}

#[test]
fn a_script_parses_steps_comments_and_default_holds() {
    let text = "# boot\n\n 12.5 a 200  # confirm\n3 lup\n3 RT 1000\n";
    let script = Script::parse(text).unwrap();
    let steps = script.steps();
    assert_eq!(steps.len(), 3);
    assert_eq!(
        (steps[0].start_ms, steps[0].end_ms, steps[0].line),
        (3_000, 3_000 + DEFAULT_HOLD_MS, 4)
    );
    assert_eq!(steps[0].control, Control::LeftStick(0.0, 1.0));
    assert_eq!(
        (steps[1].control, steps[1].end_ms),
        (Control::RightTrigger, 4_000)
    );
    assert_eq!(
        (steps[2].start_ms, steps[2].end_ms, steps[2].control),
        (12_500, 12_700, Control::Button(buttons::A))
    );
    assert_eq!(script.end_ms(), 12_700);
}

#[test]
fn every_control_name_is_known_in_any_case() {
    let names = [
        "A", "b", "X", "y", "Menu", "VIEW", "up", "DOWN", "Left", "RIGHT", "lb", "RB", "L3", "r3",
        "LT", "rt", "LUP", "ldown", "LLEFT", "LRIGHT", "rup", "RDOWN", "RLEFT", "rright",
    ];
    for name in names {
        assert!(Control::parse(name).is_some(), "{name}");
    }
    assert_eq!(Control::parse("start"), None);
    assert_eq!(
        pad_of(Control::parse("lb").unwrap()).buttons,
        buttons::LEFT_SHOULDER
    );
    assert!((pad_of(Control::parse("rleft").unwrap()).right_x + 1.0).abs() < f32::EPSILON);
    assert!((pad_of(Control::parse("lt").unwrap()).left_trigger - 1.0).abs() < f32::EPSILON);
}

#[test]
fn a_bad_line_is_refused_with_its_number() {
    let cases = [
        ("1 A\nsoon A\n", 2, LineError::Start),
        ("-1 A\n", 1, LineError::Start),
        ("1e9 A\n", 1, LineError::Start),
        ("NaN A\n", 1, LineError::Start),
        ("1\n", 1, LineError::Control),
        ("1 START\n", 1, LineError::Control),
        ("1 A 0\n", 1, LineError::Hold),
        ("1 A 600001\n", 1, LineError::Hold),
        ("1 A -5\n", 1, LineError::Hold),
        ("# x\n1 A 100 B\n", 2, LineError::Extra),
    ];
    for (text, line, what) in cases {
        match Script::parse(text) {
            Err(ScriptError::Line {
                line: got,
                what: why,
            }) => {
                assert_eq!((got, why), (line, what), "{text:?}");
            }
            other => panic!("{text:?}: {other:?}"),
        }
    }
}

#[test]
fn a_script_past_its_ceiling_is_refused() {
    let text = "1 A\n".repeat(MAX_STEPS);
    assert_eq!(Script::parse(&text).unwrap().steps().len(), MAX_STEPS);
    let text = "1 A\n".repeat(MAX_STEPS + 1);
    assert!(matches!(
        Script::parse(&text),
        Err(ScriptError::TooManySteps)
    ));
}

#[test]
fn the_player_holds_each_step_for_its_hold_and_overlaps_combine() {
    let text = "1 A 100\n1.05 LRIGHT 100\n1.05 LUP 100\n5 B 10000\n2 X 50\n";
    let mut player = Player::new(Script::parse(text).unwrap());
    assert_eq!(player.pad(0), PadState::default());
    assert_eq!(player.pad(999), PadState::default());
    assert_eq!(player.pad(1_000).buttons, buttons::A);
    let both = player.pad(1_060);
    assert_eq!(both.buttons, buttons::A);
    assert_eq!((both.left_x, both.left_y), (1.0, 1.0));
    let stick = player.pad(1_100);
    assert_eq!((stick.buttons, stick.left_x), (0, 1.0));
    assert_eq!(player.pad(1_150), PadState::default());
    assert_eq!(player.pad(2_010).buttons, buttons::X);
    assert_eq!(player.pad(2_050), PadState::default());
    assert_eq!(player.pad(9_000).buttons, buttons::B);
    assert!(!player.finished);
    assert_eq!(player.pad(15_000), PadState::default());
    assert!(player.finished);
}

#[test]
fn a_hold_shorter_than_a_poll_can_fall_between_two_polls() {
    // The default hold is many polls long, so a step that names none is
    // always seen.
    const { assert!(DEFAULT_HOLD_MS >= 4 * crate::input::POLL_MS) };
    let mut player = Player::new(Script::parse("1 A 1\n").unwrap());
    assert_eq!(player.pad(995), PadState::default());
    assert_eq!(player.pad(1_003), PadState::default());
}

#[test]
fn a_script_inside_the_repository_is_refused() {
    let root = vi_core::find_repo_root(Path::new(env!("CARGO_MANIFEST_DIR")))
        .unwrap()
        .expect("the tests run inside a checkout");
    let path = root.join("next").join("no-such-script.txt");
    assert!(matches!(Script::load(&path), Err(ScriptError::Policy(_))));
}

#[test]
fn a_script_outside_the_repository_loads_and_a_missing_one_does_not() {
    let dir = std::env::temp_dir().join(format!("vi-hle-script-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("script.txt");
    std::fs::write(&path, "2 MENU 300\n").unwrap();
    let script = Script::load(&path).unwrap();
    assert_eq!(script.steps().len(), 1);
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(Script::load(&path), Err(ScriptError::Read { .. })));
    std::fs::remove_dir(&dir).unwrap();
}
