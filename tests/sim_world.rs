//! World simulator end-to-end tests: mobility modes, expert pickup,
//! chat CLI, and training-mode imitation learning.

use polybot::learn::{Dataset, KnnPolicy};
use polybot::planner::{ExpertPickupPolicy, ManualPolicy, Primitive};
use polybot::urdf::load_robot;
use polybot::world::{run_world_episode, MobilityMode, WorldHal};
use std::io::Write;
use std::process::{Command, Stdio};

const RATE: f64 = 20.0;

fn spec() -> polybot::RobotSpec {
    load_robot(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/robots/mobile_manipulator.urdf"
    ))
    .unwrap()
}

fn silent_log() -> impl FnMut(&str) {
    |_line: &str| {}
}

#[test]
fn expert_pickup_rolling_and_walking_and_red() {
    for (mode, goal, ox) in [
        (MobilityMode::Rolling, "blue", 1.35),
        (MobilityMode::Walking, "blue", 1.35),
        (MobilityMode::Rolling, "red", 1.35), // red sits at 2.10 in this scene
    ] {
        let s = spec();
        let mut hal = WorldHal::new(mode, RATE, ox);
        let mut pol = ExpertPickupPolicy::new(&s, goal, RATE, mode);
        let mut log = silent_log();
        let out = run_world_episode(&mut hal, &s, &mut pol, goal, 800, None, 0, &mut log);
        assert!(out.success, "{mode:?} pickup {goal}: {out:?}");
        assert_eq!(out.carrying.as_deref(), Some(goal));
    }
}

#[test]
fn manual_demo_then_learned_replay_picks_up() {
    // Drive it by hand with primitives (this is what training mode records),
    // then check the learned kNN policy reproduces the pickup from a
    // perturbed start. Regression coverage for the wheel-target anchoring
    // bug (recreated ManualPolicy must continue from current wheel angles).
    let s = spec();
    let mut hal = WorldHal::new(MobilityMode::Rolling, RATE, 1.35);
    let mut ds = Dataset::new();
    let mut log = silent_log();
    for prim in [
        Primitive::DriveForward,
        Primitive::DriveForward,
        Primitive::PreGrasp,
        Primitive::GraspPoint,
        Primitive::CloseGripper,
        Primitive::RaiseArm,
    ] {
        let mut pol = ManualPolicy::new(&s, prim, RATE);
        run_world_episode(
            &mut hal,
            &s,
            &mut pol,
            "blue",
            40,
            Some(&mut ds),
            0,
            &mut log,
        );
    }
    assert_eq!(
        hal.carrying_color(),
        Some("blue"),
        "manual demo should end holding blue"
    );
    assert!(!ds.is_empty());

    // Fresh world, object nudged +0.15 m: learned replay must still work.
    let mut hal2 = WorldHal::new(MobilityMode::Rolling, RATE, 1.50);
    let mut knn = KnnPolicy::new(ds.clone(), &s, 1);
    let out = run_world_episode(&mut hal2, &s, &mut knn, "blue", 500, None, 0, &mut log);
    assert!(out.success, "learned replay: {out:?}");
}

fn run_cli(args: &[&str], stdin_text: &str) -> (bool, String) {
    let bin = env!("CARGO_BIN_EXE_polybot");
    let mut child = Command::new(bin)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn polybot");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stdin_text.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    (
        out.status.success(),
        format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
    )
}

#[test]
fn cli_chat_pickup_look_and_drop() {
    let (ok, text) = run_cli(
        &["chat"],
        "what do you see\npick up the blue object\nstatus\ndrop it\n",
    );
    assert!(ok, "chat exit ok:\n{text}");
    assert!(
        text.contains("blue block 1.35 m ahead"),
        "vision greeting:\n{text}"
    );
    assert!(
        text.contains("Done — I'm holding the blue object."),
        "pickup:\n{text}"
    );
    assert!(
        text.contains("carrying=blue"),
        "status while holding:\n{text}"
    );
    assert!(text.contains("Dropped."), "drop:\n{text}");
    assert!(text.contains("carrying=nothing"), "after drop:\n{text}");
}

#[test]
fn cli_chat_walking_mode_pickup() {
    let (ok, text) = run_cli(
        &["chat"],
        "switch to walking mode\npick up the blue object\n",
    );
    assert!(ok);
    assert!(text.contains("Switched to walking mode."));
    assert!(text.contains("holding the blue object"), "{text}");
    assert!(text.contains("mode=walking"), "{text}");
}

#[test]
fn cli_world_goal_red() {
    let (ok, text) = run_cli(&["world", "--mode", "rolling", "--goal", "red"], "");
    assert!(ok, "{text}");
    assert!(text.contains("SUCCESS"), "{text}");
}

#[test]
fn cli_train_manual_commands_then_learn() {
    let script =
        "move forward\nmove forward\npre-grasp\ngrasp point\nclose gripper\nraise arm\nlearn\nexit training\n";
    let (ok, text) = run_cli(&["train", "--ticks", "40"], script);
    assert!(ok, "{text}");
    assert!(
        text.contains("Learned movement SUCCESSFUL"),
        "learned replay:\n{text}"
    );
    assert!(
        text.contains("240 samples recorded") || text.contains("samples recorded"),
        "{text}"
    );
}

#[test]
fn cli_demo_and_learn_round_trip() {
    let dir = std::env::temp_dir();
    let path = dir.join("polybot_demo_test_dataset.json");
    let path_s = path.to_str().unwrap();
    let (ok, text) = run_cli(&["demo", "--episodes", "3", "--out", path_s], "");
    assert!(ok, "{text}");
    assert!(text.contains("Recorded"), "{text}");
    let (ok2, text2) = run_cli(&["learn", "--dataset", path_s, "--object-x", "1.45"], "");
    assert!(ok2, "{text2}");
    assert!(text2.contains("SUCCESSFUL"), "{text2}");
    let _ = std::fs::remove_file(&path);
}
