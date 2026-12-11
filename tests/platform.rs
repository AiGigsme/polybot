//! End-to-end platform tests: contract consistency, domain-randomized
//! robustness, and the shipped CLI binary.

use polybot::control::{ControlConfig, ControlLoop};
use polybot::drivers::sim::SimHal;
use polybot::policy::load_policy;
use polybot::urdf::load_robot;
use polybot::watchdog::{SafetyConfig, Watchdog};
use std::process::Command;

fn manifest() -> &'static str {
    env!("CARGO_MANIFEST_DIR")
}

fn biped() -> polybot::RobotSpec {
    load_robot(&format!("{}/robots/biped_duck.urdf", manifest())).unwrap()
}

#[test]
fn contract_json_matches_runtime_layout() {
    let spec = biped();
    let c = spec.to_contract_json();
    assert_eq!(c["contract_version"], 1);
    assert_eq!(c["joint_count"], 6);
    assert_eq!(c["obs_dim"], 37); // 4*6 + 13
    assert_eq!(c["act_dim"], 6);
    assert_eq!(c["obs_fields"].as_array().unwrap().len(), 37);
    assert_eq!(c["obs_fields"][0], "q:hip_l");
    assert_eq!(c["obs_fields"][36], "cmd_yaw_rate");
    // training consumes obs_fields; runtime layout must agree index-for-index
    let l = spec.obs_layout();
    assert_eq!(l.q, (0, 6));
    assert_eq!(l.qd, (6, 12));
    assert_eq!(l.q_norm, (12, 18));
    assert_eq!(l.accel, (18, 21));
    assert_eq!(l.gyro, (21, 24));
    assert_eq!(l.quat, (24, 28));
    assert_eq!(l.prev_action, (28, 34));
    assert_eq!(l.cmd, (34, 37));
}

#[test]
fn heuristic_survives_domain_randomization() {
    // The sim-to-real smoke test: sample several randomized robots
    // (perturbed gain/delay/tau/backlash/gravity) and require the
    // classical controller to keep every one standing.
    for seed in 1..=10u64 {
        let spec = biped();
        let hal = SimHal::randomized(&spec, 50.0, &polybot::DomainRandomization::default(), seed);
        let mut lp = ControlLoop::new(
            hal,
            spec,
            ControlConfig::default(),
            Watchdog::new(SafetyConfig::default()),
            load_policy(&biped(), "heuristic").unwrap(),
        );
        let reports = lp.run_steps(500, true).unwrap();
        assert_eq!(
            reports.len(),
            500,
            "seed {seed} tripped: {:?}",
            lp.watchdog.tripped()
        );
        assert!(
            reports.last().unwrap().pitch_rad.abs() < 0.08,
            "seed {seed} final pitch {}",
            reports.last().unwrap().pitch_rad
        );
    }
}

#[test]
fn cli_inspect_and_validate() {
    let bin = env!("CARGO_BIN_EXE_polybot");
    let out = Command::new(bin)
        .current_dir(manifest())
        .args(["inspect", "robots/biped_duck.urdf"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("obs_dim:"), "output:\n{s}");
    assert!(s.contains("37"), "output:\n{s}");
    assert!(s.contains("ankle_l"), "output:\n{s}");

    let out = Command::new(bin)
        .current_dir(manifest())
        .args(["validate", "robots/biped_duck.urdf"])
        .output()
        .unwrap();
    assert!(out.status.success());
}

#[test]
fn cli_sim_heuristic_stands_zero_falls() {
    let bin = env!("CARGO_BIN_EXE_polybot");
    let ok = Command::new(bin)
        .current_dir(manifest())
        .args([
            "sim",
            "--robot",
            "robots/biped_duck.urdf",
            "--policy",
            "heuristic",
            "--steps",
            "300",
        ])
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "heuristic sim: {}",
        String::from_utf8_lossy(&ok.stdout)
    );
    assert!(String::from_utf8_lossy(&ok.stdout).contains("STANDING"));

    let fall = Command::new(bin)
        .current_dir(manifest())
        .args([
            "sim",
            "--robot",
            "robots/biped_duck.urdf",
            "--policy",
            "zero",
            "--steps",
            "300",
        ])
        .output()
        .unwrap();
    assert_eq!(
        fall.status.code(),
        Some(3),
        "zero policy must trip watchdog (exit 3)"
    );
    assert!(String::from_utf8_lossy(&fall.stdout).contains("TRIPPED"));
}
