//! polybot CLI.
//!
//!   polybot inspect  <robot.urdf>
//!   polybot validate <robot.urdf>
//!   polybot spec     <robot.urdf> [--out spec.json]
//!   polybot sim      --robot <urdf> [--policy heuristic|zero|mlp:path|onnx:path]
//!                    [--steps N] [--rate HZ] [--tilt RAD] [--seed N]
//!                    [--randomized] [--dump trace.jsonl]
//!   polybot calibrate --robot <urdf> [--joint NAME] [--amplitude RAD]
//!   polybot run-config <config.json> [--steps N] [--dump trace.jsonl]
//!   polybot world    [--mode rolling|walking] [--goal blue] [--object-x M]
//!                    [--steps N] [--show]
//!   polybot chat     [--mode rolling|walking] [--object-x M] [--show]
//!                    [--chat-mode rules|auto|llm] [--model M] [--ticks N]
//!   polybot train    [--mode rolling|walking] [--object-x M] [--ticks N]
//!                    [--out dataset.json] [--show]
//!   polybot demo     [--mode rolling|walking] [--episodes N] [--out dataset.json]
//!   polybot learn    --dataset dataset.json [--mode rolling|walking]
//!                    [--object-x M] [--steps N] [--show]
//!
//! Exit codes: 0 ok | 1 usage/IO | 2 validation errors | 3 sim/watchdog trip
//! or task failure (world/chat pickup/learn).

use polybot::calibration::sweep_joint;
use polybot::chat::{ollama_intent, parse_command, ChatCommand, HELP_TEXT};
use polybot::config::PlatformConfig;
use polybot::control::{ControlConfig, ControlLoop};
use polybot::drivers::sim::SimHal;
use polybot::hal::Hal;
use polybot::learn::{Dataset, KnnPolicy};
use polybot::planner::{ExpertPickupPolicy, GoToPolicy, ManualPolicy, Primitive};
use polybot::policy::load_policy;
use polybot::spec::RobotSpec;
use polybot::telemetry::JsonlSink;
use polybot::urdf::load_robot;
use polybot::vision;
use polybot::watchdog::{SafetyConfig, Watchdog};
use polybot::world::{run_world_episode, MobilityMode, WorldHal};
use std::io::BufRead;
use std::time::Duration;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn usage() {
    println!(
        "polybot {VERSION} -- standalone Rust robotics platform\n\
\n\
USAGE\n\
  polybot inspect  <robot.urdf|robot.xml>\n\
  polybot validate <robot.urdf>\n\
  polybot spec     <robot.urdf> [--out FILE]\n\
  polybot sim      --robot FILE [--policy P] [--steps N] [--rate HZ]\n\
                   [--tilt RAD] [--seed N] [--randomized] [--dump FILE]\n\
  polybot calibrate --robot FILE [--joint NAME] [--amplitude RAD]\n\
  polybot run-config <config.json> [--steps N] [--dump FILE]\n\
  polybot world    [--mode rolling|walking] [--goal COLOR] [--object-x M] [--show]\n\
  polybot chat     [--mode rolling|walking] [--show] [--chat-mode rules|auto|llm]\n\
  polybot train    [--mode rolling|walking] [--out dataset.json] [--show]\n\
  polybot demo     [--episodes N] [--out dataset.json]\n\
  polybot learn    --dataset FILE [--object-x M] [--show]\n\
\n\
POLICIES  zero | heuristic | mlp:<weights.json> | onnx:<model.onnx> (feature onnx)\n\
WORLD SIM 2D basics: rolling/walking base + arm + gripper + vision.\n\
  chat:  \"pick up the blue object\", \"go to the red object\", \"lower arm\", \"drop it\", ...\n\
  train: drive it by hand (\"move forward\", \"lower arm\", \"close gripper\"),\n\
         then say \"learn\" and it replays what you taught it.\n\
EXAMPLES\n\
  polybot inspect robots/biped_duck.urdf\n\
  polybot sim --robot robots/biped_duck.urdf --policy heuristic --steps 500\n\
  polybot world --mode rolling --goal blue --show\n\
  polybot chat --mode walking          # then type: pick up the blue object\n\
  polybot demo --out dataset.json && polybot learn --dataset dataset.json"
    );
}

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn positional(args: &[String]) -> Option<String> {
    args.iter().find(|a| !a.starts_with('-')).cloned()
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

/// Shared sim runner parameters (CLI flags / config file both build this).
struct SimRun {
    spec: RobotSpec,
    policy_desc: String,
    hal_kind: String,
    rate_hz: f64,
    tilt: f64,
    seed: u64,
    randomized: bool,
    steps: usize,
    dump: Option<String>,
    safety: SafetyConfig,
}

/// Shared sim runner. Returns process exit code.
fn run_sim_loop(r: SimRun) -> i32 {
    let SimRun {
        spec,
        policy_desc,
        hal_kind,
        rate_hz,
        tilt,
        seed,
        randomized,
        steps,
        dump,
        safety,
    } = r;
    let policy_desc = policy_desc.as_str();
    let hal_kind = hal_kind.as_str();
    let policy = match load_policy(&spec, policy_desc) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let nj = spec.joint_count();
    let mut lp: ControlLoop<Box<dyn Hal>> = {
        let hal: Box<dyn Hal> = if hal_kind == "mock" {
            Box::new(polybot::drivers::mock::MockHal::new(nj))
        } else if randomized {
            Box::new(SimHal::randomized(
                &spec,
                rate_hz,
                &polybot::DomainRandomization::default(),
                seed,
            ))
        } else {
            Box::new(SimHal::new(&spec, rate_hz, tilt))
        };
        let mut lp = ControlLoop::new(
            hal,
            spec.clone(),
            ControlConfig {
                rate_hz,
                command: [0.0, 0.0, 0.0],
            },
            Watchdog::new(safety),
            policy,
        );
        if let Some(path) = &dump {
            match JsonlSink::create(path) {
                Ok(sink) => lp = lp.with_telemetry(Box::new(sink)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return 1;
                }
            }
        }
        lp
    };

    println!(
        "robot={} joints={} obs_dim={} act_dim={} rate={}Hz policy={} hal={}{}",
        spec.name,
        nj,
        spec.obs_dim(),
        spec.act_dim(),
        rate_hz,
        policy_desc,
        hal_kind,
        if randomized {
            " (domain-randomized)"
        } else {
            ""
        }
    );
    match lp.run_steps(steps, true) {
        Ok(reports) => {
            let survived = lp.watchdog.tripped().is_none();
            let last_pitch = reports.last().map(|r| r.pitch_rad).unwrap_or(0.0);
            println!(
                "ticks={} survived={} final_pitch={:.4}rad max_abs_pitch={:.4}rad mean_infer={:.3}ms max_infer={:.3}ms trips={}",
                lp.stats.ticks,
                survived,
                last_pitch,
                lp.stats.max_abs_pitch,
                lp.stats.mean_infer_ms(),
                lp.stats.max_infer_ms,
                lp.stats.trips
            );
            if let Some(trip) = lp.watchdog.tripped() {
                println!("TRIPPED: {trip}");
                3
            } else {
                println!(
                    "result: STANDING (policy kept the robot up for {:.1}s sim time)",
                    lp.stats.ticks as f64 / rate_hz
                );
                0
            }
        }
        Err(e) => {
            eprintln!("error: control loop failed: {e}");
            1
        }
    }
}

// ---- world simulator / chat / training mode ----

const WORLD_RATE_HZ: f64 = 20.0;

fn mobile_spec() -> Result<RobotSpec, String> {
    load_robot(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/robots/mobile_manipulator.urdf"
    ))
}

fn mode_arg(rest: &[String]) -> MobilityMode {
    arg(rest, "--mode")
        .and_then(|s| MobilityMode::parse(&s))
        .unwrap_or(MobilityMode::Rolling)
}

fn f64_arg(rest: &[String], flag: &str, def: f64) -> f64 {
    arg(rest, flag).and_then(|v| v.parse().ok()).unwrap_or(def)
}

fn usize_arg(rest: &[String], flag: &str, def: usize) -> usize {
    arg(rest, flag).and_then(|v| v.parse().ok()).unwrap_or(def)
}

fn round2(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.2}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Lazy line source over stdin (works for TTY typing and piped scripts).
struct LineSource {
    stdin: std::io::Stdin,
}

impl LineSource {
    fn new() -> Self {
        LineSource {
            stdin: std::io::stdin(),
        }
    }
    fn next_line(&mut self) -> Option<String> {
        loop {
            match self.stdin.lock().lines().next() {
                Some(Ok(l)) => {
                    let t = l.trim().to_string();
                    if !t.is_empty() {
                        return Some(t);
                    }
                }
                _ => return None,
            }
        }
    }
}

fn resolve_intent(text: &str, chat_mode: &str, model: &str) -> (ChatCommand, bool) {
    if chat_mode == "rules" {
        return (parse_command(text), false);
    }
    let host = std::env::var("POLYBOT_OLLAMA_HOST").unwrap_or_else(|_| "127.0.0.1:11434".into());
    let timeout = if chat_mode == "llm" {
        Duration::from_secs(20)
    } else {
        Duration::from_secs(3)
    };
    match ollama_intent(text, model, host.as_str(), timeout) {
        Some(cmd) => (cmd, true),
        None => (parse_command(text), false),
    }
}

fn status_line(hal: &WorldHal) -> String {
    format!(
        "mode={} base_x={:.2}m vx={:.2}m/s carrying={} joints(wheel,wheel,shoulder,elbow,gripper)=[{}]",
        hal.mode().as_str(),
        hal.base_x,
        hal.vx(),
        hal.carrying_color().unwrap_or("nothing"),
        round2(&hal.joints())
    )
}

fn run_primitive_cmd(
    hal: &mut WorldHal,
    spec: &RobotSpec,
    prim: Primitive,
    goal: &str,
    ticks: usize,
    mut record: Option<&mut Dataset>,
) -> polybot::world::EpisodeOutcome {
    let mut pol = ManualPolicy::new(spec, prim, WORLD_RATE_HZ);
    run_world_episode(
        hal,
        spec,
        &mut pol,
        goal,
        ticks,
        record.take(),
        0,
        &mut |line: &str| println!("{line}"),
    )
}

fn run_pickup_cmd(
    hal: &mut WorldHal,
    spec: &RobotSpec,
    color: &str,
    max_steps: usize,
    show_every: usize,
    mut record: Option<&mut Dataset>,
) -> polybot::world::EpisodeOutcome {
    let mut pol = ExpertPickupPolicy::new(spec, color, WORLD_RATE_HZ, hal.mode());
    run_world_episode(
        hal,
        spec,
        &mut pol,
        color,
        max_steps,
        record.take(),
        show_every,
        &mut |line: &str| println!("{line}"),
    )
}

fn learn_and_test(
    hal: &mut WorldHal,
    spec: &RobotSpec,
    dataset: &Dataset,
    goal: &str,
    learn_object_x: f64,
    show: bool,
) -> bool {
    if dataset.is_empty() {
        println!("No recorded movement yet — drive me by hand first (training mode).");
        return false;
    }
    println!("Learning from {} recorded ticks…", dataset.len());
    let mode = hal.mode();
    *hal = WorldHal::new(mode, WORLD_RATE_HZ, learn_object_x);
    // k=1 (pure nearest-neighbour replay): averaging across demonstrator
    // phases stalls at phase boundaries where identical features legitimately
    // map to different actions (drive vs. hold). Pure replay follows the
    // recorded trajectory through those boundaries.
    let mut pol = KnnPolicy::new(dataset.clone(), spec, 1);
    println!("Testing the learned movement (object moved to {learn_object_x:.2} m):");
    let show_every = if show { 40 } else { 0 };
    let out = run_world_episode(
        hal,
        spec,
        &mut pol,
        goal,
        500,
        None,
        show_every,
        &mut |line: &str| println!("{line}"),
    );
    if show {
        println!("{}", vision::render_ascii(hal));
    }
    if out.success {
        println!("Learned movement SUCCESSFUL — picked up the {goal} object from a new start.");
        true
    } else {
        println!(
            "Learned movement FAILED (carrying={}, base_x={:.2}m, trip={:?}). Record more/better demonstrations.",
            out.carrying.as_deref().unwrap_or("nothing"),
            out.base_x,
            out.tripped
        );
        false
    }
}

/// Training mode: the human drives with primitive commands; every tick is
/// recorded. "learn" fits the imitation policy and tests it from a
/// perturbed start. Runs until "exit training" or EOF.
#[allow(clippy::too_many_arguments)]
fn training_loop(
    source: &mut LineSource,
    hal: &mut WorldHal,
    spec: &RobotSpec,
    goal: &str,
    base_object_x: f64,
    learn_object_x: f64,
    ticks_per_cmd: usize,
    show: bool,
    dataset: &mut Dataset,
) {
    println!("Training mode: drive me with commands like \"move forward\", \"lower arm\", \"close gripper\", \"raise arm\".");
    println!(
        "Say \"learn\" when done and I'll replay what you taught me. \"exit training\" to leave."
    );
    while let Some(line) = source.next_line() {
        let cmd = parse_command(&line);
        match cmd {
            ChatCommand::Learn => {
                learn_and_test(hal, spec, dataset, goal, learn_object_x, show);
                // reset to the original scene for further recording
                *hal = WorldHal::new(hal.mode(), WORLD_RATE_HZ, base_object_x);
                println!("(reset to start; {} samples so far)", dataset.len());
            }
            ChatCommand::ExitTraining => break,
            ChatCommand::Drive { forward, dist_m } => {
                let prim = if forward { Primitive::DriveForward } else { Primitive::DriveBack };
                let ticks = dist_m
                    .map(|d| (((d / 0.25) * WORLD_RATE_HZ) as usize).clamp(1, 800))
                    .unwrap_or(ticks_per_cmd);
                run_primitive_cmd(hal, spec, prim, goal, ticks, Some(dataset));
            }
            ChatCommand::LowerArm => { run_primitive_cmd(hal, spec, Primitive::LowerArm, goal, ticks_per_cmd, Some(dataset)); }
            ChatCommand::RaiseArm => { run_primitive_cmd(hal, spec, Primitive::RaiseArm, goal, ticks_per_cmd, Some(dataset)); }
            ChatCommand::PreGrasp { .. } => { run_primitive_cmd(hal, spec, Primitive::PreGrasp, goal, ticks_per_cmd, Some(dataset)); }
            ChatCommand::GraspPoint { .. } => { run_primitive_cmd(hal, spec, Primitive::GraspPoint, goal, ticks_per_cmd, Some(dataset)); }
            ChatCommand::CloseGripper => { run_primitive_cmd(hal, spec, Primitive::CloseGripper, goal, ticks_per_cmd, Some(dataset)); }
            ChatCommand::OpenGripper | ChatCommand::Drop => { run_primitive_cmd(hal, spec, Primitive::OpenGripper, goal, ticks_per_cmd, Some(dataset)); }
            ChatCommand::GoTo { .. } => {
                let mut pol = GoToPolicy::new(spec, WORLD_RATE_HZ);
                run_world_episode(hal, spec, &mut pol, goal, 500, Some(dataset), 0, &mut |l: &str| println!("{l}"));
            }
            ChatCommand::SetMode(m) => {
                hal.set_mode(m);
                println!("Switched to {} mode.", m.as_str());
            }
            ChatCommand::Look => {
                let dets = vision::detect(hal, 3.0, None);
                println!("{}", vision::describe_detections(&dets));
                println!("({} samples recorded so far)", dataset.len());
            }
            ChatCommand::Status => println!("{}", status_line(hal)),
            ChatCommand::Help => println!("{HELP_TEXT}\nIn training mode I record every move you command. Say \"learn\" to try it back."),
            ChatCommand::Pickup { .. } => {
                println!("In training mode I can't pick it up by myself yet — that's the point. Drive me: \"move forward\", \"lower arm\" (or \"pre-grasp\"), \"close gripper\", \"raise arm\".");
            }
            _ => println!("I didn't understand \"{line}\". Try: move forward / lower arm / close gripper / raise arm / learn / exit training."),
        }
        if show {
            println!("{}", vision::render_ascii(hal));
        }
    }
}

fn cmd_world(rest: &[String]) -> i32 {
    let mode = mode_arg(rest);
    let goal = arg(rest, "--goal").unwrap_or_else(|| "blue".into());
    let object_x = f64_arg(rest, "--object-x", 1.35);
    let steps = usize_arg(rest, "--steps", 800);
    let show = has_flag(rest, "--show");
    let spec = match mobile_spec() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let mut hal = WorldHal::new(mode, WORLD_RATE_HZ, object_x);
    println!(
        "world sim: robot=mobile_manipulator joints={} mode={} goal={} object_x={:.2}m rate={}Hz",
        spec.joint_count(),
        mode.as_str(),
        goal,
        object_x,
        WORLD_RATE_HZ as i32
    );
    let show_every = if show { 40 } else { 0 };
    let out = run_pickup_cmd(&mut hal, &spec, &goal, steps, show_every, None);
    if show {
        println!("{}", vision::render_ascii(&hal));
    }
    if out.success {
        println!(
            "result: SUCCESS — picked up and lifted the {goal} object (ticks={}, base_x={:.2}m)",
            out.ticks, out.base_x
        );
        0
    } else {
        println!(
            "result: FAILED (carrying={}, ticks={}, trip={:?})",
            out.carrying.as_deref().unwrap_or("nothing"),
            out.ticks,
            out.tripped
        );
        3
    }
}

fn cmd_chat(rest: &[String]) -> i32 {
    let mode = mode_arg(rest);
    let object_x = f64_arg(rest, "--object-x", 1.35);
    let show = has_flag(rest, "--show");
    let chat_mode = arg(rest, "--chat-mode").unwrap_or_else(|| "rules".into());
    let model = arg(rest, "--model")
        .or_else(|| std::env::var("POLYBOT_CHAT_MODEL").ok())
        .unwrap_or_else(|| "tinyllama".into());
    let ticks_per_cmd = usize_arg(rest, "--ticks", 30);
    let pickup_steps = usize_arg(rest, "--steps", 800);
    let spec = match mobile_spec() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let mut hal = WorldHal::new(mode, WORLD_RATE_HZ, object_x);
    let mut dataset = Dataset::new();
    let mut source = LineSource::new();
    println!(
        "Polybot chat control ({} mode, intent={}). Type \"help\" for commands; Ctrl-D to exit.",
        mode.as_str(),
        chat_mode
    );
    println!(
        "{}",
        vision::describe_detections(&vision::detect(&hal, 3.0, None))
    );
    while let Some(line) = source.next_line() {
        println!("> {line}");
        let (cmd, via_llm) = resolve_intent(&line, &chat_mode, &model);
        if via_llm {
            println!("(via local LLM {model})");
        }
        match cmd {
            ChatCommand::Help => println!("{HELP_TEXT}"),
            ChatCommand::Look => {
                println!(
                    "{}",
                    vision::describe_detections(&vision::detect(&hal, 3.0, None))
                );
            }
            ChatCommand::Status => println!("{}", status_line(&hal)),
            ChatCommand::SetMode(m) => {
                hal.set_mode(m);
                println!("Switched to {} mode.", m.as_str());
            }
            ChatCommand::EnterTraining => {
                training_loop(
                    &mut source,
                    &mut hal,
                    &spec,
                    "blue",
                    object_x,
                    object_x + 0.15,
                    ticks_per_cmd,
                    show,
                    &mut dataset,
                );
                println!("Exited training mode ({} samples recorded).", dataset.len());
            }
            ChatCommand::Learn => {
                learn_and_test(&mut hal, &spec, &dataset, "blue", object_x + 0.15, show);
            }
            ChatCommand::Pickup { color } => {
                println!("Picking up the {color} object…");
                let show_every = if show { 40 } else { 0 };
                let out = run_pickup_cmd(&mut hal, &spec, &color, pickup_steps, show_every, None);
                if out.success {
                    println!("Done — I'm holding the {color} object.");
                } else if let Some(t) = &out.tripped {
                    println!("I had to stop: watchdog tripped ({t}).");
                } else {
                    println!(
                        "I couldn't pick up the {color} object (carrying={}).",
                        out.carrying.as_deref().unwrap_or("nothing")
                    );
                }
            }
            ChatCommand::GoTo { color } => {
                let mut pol = GoToPolicy::new(&spec, WORLD_RATE_HZ);
                run_world_episode(
                    &mut hal,
                    &spec,
                    &mut pol,
                    &color,
                    500,
                    None,
                    0,
                    &mut |l: &str| println!("{l}"),
                );
                println!("I'm at the {color} object (base_x={:.2}m).", hal.base_x);
            }
            ChatCommand::Drive { forward, dist_m } => {
                let prim = if forward {
                    Primitive::DriveForward
                } else {
                    Primitive::DriveBack
                };
                let ticks = dist_m
                    .map(|d| (((d / 0.25) * WORLD_RATE_HZ) as usize).clamp(1, 800))
                    .unwrap_or(ticks_per_cmd);
                run_primitive_cmd(&mut hal, &spec, prim, "blue", ticks, None);
                println!("Done driving (base_x={:.2}m).", hal.base_x);
            }
            ChatCommand::LowerArm => {
                run_primitive_cmd(
                    &mut hal,
                    &spec,
                    Primitive::LowerArm,
                    "blue",
                    ticks_per_cmd,
                    None,
                );
                println!("Arm lowered.");
            }
            ChatCommand::RaiseArm => {
                run_primitive_cmd(
                    &mut hal,
                    &spec,
                    Primitive::RaiseArm,
                    "blue",
                    ticks_per_cmd,
                    None,
                );
                println!("Arm raised.");
            }
            ChatCommand::PreGrasp { color } => {
                run_primitive_cmd(
                    &mut hal,
                    &spec,
                    Primitive::PreGrasp,
                    &color,
                    ticks_per_cmd,
                    None,
                );
                println!("Arm positioned above the {color} object.");
            }
            ChatCommand::GraspPoint { color } => {
                run_primitive_cmd(
                    &mut hal,
                    &spec,
                    Primitive::GraspPoint,
                    &color,
                    ticks_per_cmd,
                    None,
                );
                println!("Tool at the {color} object.");
            }
            ChatCommand::CloseGripper => {
                run_primitive_cmd(
                    &mut hal,
                    &spec,
                    Primitive::CloseGripper,
                    "blue",
                    ticks_per_cmd,
                    None,
                );
                println!(
                    "Gripper closed (carrying={}).",
                    hal.carrying_color().unwrap_or("nothing")
                );
            }
            ChatCommand::OpenGripper => {
                run_primitive_cmd(
                    &mut hal,
                    &spec,
                    Primitive::OpenGripper,
                    "blue",
                    ticks_per_cmd,
                    None,
                );
                println!("Gripper open.");
            }
            ChatCommand::Drop => {
                run_primitive_cmd(
                    &mut hal,
                    &spec,
                    Primitive::OpenGripper,
                    "blue",
                    ticks_per_cmd,
                    None,
                );
                println!(
                    "Dropped. (carrying={})",
                    hal.carrying_color().unwrap_or("nothing")
                );
            }
            ChatCommand::Stop => println!("Stopped. ({})", status_line(&hal)),
            ChatCommand::ExitTraining => {
                println!("Not in training mode. Say \"training mode\" first.")
            }
            ChatCommand::Unknown(ref x) => println!("I didn't understand \"{x}\". {HELP_TEXT}"),
        }
        if show {
            println!("{}", vision::render_ascii(&hal));
        }
    }
    println!("Bye. Final: {}", status_line(&hal));
    0
}

fn cmd_train(rest: &[String]) -> i32 {
    let mode = mode_arg(rest);
    let object_x = f64_arg(rest, "--object-x", 1.35);
    let learn_x = f64_arg(rest, "--learn-object-x", object_x + 0.15);
    let show = has_flag(rest, "--show");
    let ticks_per_cmd = usize_arg(rest, "--ticks", 30);
    let out_path = arg(rest, "--out");
    let spec = match mobile_spec() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let mut hal = WorldHal::new(mode, WORLD_RATE_HZ, object_x);
    let mut dataset = Dataset::new();
    let mut source = LineSource::new();
    println!(
        "Polybot TRAINING MODE ({} mode). I'll record every move you command, then learn it.",
        mode.as_str()
    );
    training_loop(
        &mut source,
        &mut hal,
        &spec,
        "blue",
        object_x,
        learn_x,
        ticks_per_cmd,
        show,
        &mut dataset,
    );
    if let Some(path) = &out_path {
        match dataset.save_json(path) {
            Ok(()) => println!("Saved {} recorded ticks to {path}.", dataset.len()),
            Err(e) => {
                eprintln!("error: {e}");
                return 1;
            }
        }
    }
    println!("Training session over: {} samples recorded.", dataset.len());
    0
}

fn cmd_demo(rest: &[String]) -> i32 {
    let mode = mode_arg(rest);
    let episodes = usize_arg(rest, "--episodes", 3);
    let out_path = arg(rest, "--out").unwrap_or_else(|| "dataset.json".into());
    let goal = arg(rest, "--goal").unwrap_or_else(|| "blue".into());
    let spec = match mobile_spec() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let mut dataset = Dataset::new();
    let mut all_ok = true;
    for ep in 0..episodes {
        let object_x = 1.05 + 0.30 * ep as f64;
        let mut hal = WorldHal::new(mode, WORLD_RATE_HZ, object_x);
        let out = run_pickup_cmd(&mut hal, &spec, &goal, 800, 0, Some(&mut dataset));
        println!(
            "demo episode {}: object_x={:.2} success={} ticks={} carrying={}",
            ep + 1,
            object_x,
            out.success,
            out.ticks,
            out.carrying.as_deref().unwrap_or("nothing")
        );
        all_ok &= out.success;
    }
    match dataset.save_json(&out_path) {
        Ok(()) => println!("Recorded {} ticks -> {out_path}", dataset.len()),
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    }
    if all_ok {
        0
    } else {
        3
    }
}

fn cmd_learn(rest: &[String]) -> i32 {
    let Some(path) = arg(rest, "--dataset").or_else(|| positional(rest)) else {
        eprintln!("usage: polybot learn --dataset <dataset.json> [--object-x M] [--mode rolling|walking] [--show]");
        return 1;
    };
    let dataset = match Dataset::load_json(&path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let spec = match mobile_spec() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let goal = arg(rest, "--goal").unwrap_or_else(|| "blue".into());
    let object_x = f64_arg(rest, "--object-x", 1.50);
    let show = has_flag(rest, "--show");
    let mut hal = WorldHal::new(mode_arg(rest), WORLD_RATE_HZ, object_x);
    println!("learn: {} recorded ticks from {path}; testing on fresh world (object_x={object_x:.2}m, goal={goal})", dataset.len());
    if learn_and_test(&mut hal, &spec, &dataset, &goal, object_x, show) {
        0
    } else {
        3
    }
}

fn main() {
    std::process::exit(run());
}

fn run() -> i32 {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_else(|| "help".to_string());
    let rest: Vec<String> = args.iter().skip(1).cloned().collect();

    let code = match cmd.as_str() {
        "help" | "-h" | "--help" => {
            usage();
            0
        }
        "--version" | "-V" | "version" => {
            println!("polybot {VERSION}");
            0
        }
        "inspect" => {
            let Some(path) = (arg(&rest, "--robot")).or_else(|| positional(&rest)) else {
                eprintln!("usage: polybot inspect <robot.urdf>");
                return 1;
            };
            match load_robot(&path) {
                Ok(spec) => {
                    println!("robot:       {}", spec.name);
                    println!("source:      {}", path);
                    println!(
                        "links:       {} ({:.2} kg total)",
                        spec.links.len(),
                        spec.total_mass()
                    );
                    match &spec.imu {
                        Some(i) => println!("imu:         {} @ {} Hz", i.name, i.rate_hz),
                        None => {
                            println!("imu:         (none declared -- runtime assumes 1 body IMU)")
                        }
                    }
                    println!("joints (policy order):");
                    for (i, j) in spec.controllable().iter().enumerate() {
                        println!(
                            "  [{i}] {:<14} {:?} [{:.3} .. {:.3}] neutral {:.3} effort {:.1} vel {:.1}",
                            j.name, j.kind, j.lower, j.upper, j.neutral(),
                            j.effort_limit, j.velocity_limit
                        );
                    }
                    println!(
                        "obs_dim:     {} (contract v1: 4*{} + 13)",
                        spec.obs_dim(),
                        spec.joint_count()
                    );
                    println!("act_dim:     {}", spec.act_dim());
                    0
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    1
                }
            }
        }
        "validate" => {
            let Some(path) = positional(&rest) else {
                eprintln!("usage: polybot validate <robot.urdf>");
                return 1;
            };
            match load_robot(&path) {
                Ok(spec) => {
                    let issues = spec.validate();
                    for i in &issues {
                        println!(
                            "{} {}",
                            if i.is_error { "ERROR" } else { "warn " },
                            i.message
                        );
                    }
                    if issues.iter().any(|i| i.is_error) {
                        println!(
                            "validation FAILED ({} errors)",
                            issues.iter().filter(|i| i.is_error).count()
                        );
                        2
                    } else {
                        println!("validation OK ({} warnings)", issues.len());
                        0
                    }
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    1
                }
            }
        }
        "spec" => {
            let Some(path) = (arg(&rest, "--robot")).or_else(|| positional(&rest)) else {
                eprintln!("usage: polybot spec <robot.urdf> [--out FILE]");
                return 1;
            };
            match load_robot(&path) {
                Ok(spec) => {
                    let json = serde_json::to_string_pretty(&spec.to_contract_json()).unwrap();
                    match arg(&rest, "--out") {
                        Some(out) => match std::fs::write(&out, &json) {
                            Ok(()) => {
                                println!(
                                    "wrote {out} (obs_dim={}, act_dim={})",
                                    spec.obs_dim(),
                                    spec.act_dim()
                                );
                                0
                            }
                            Err(e) => {
                                eprintln!("error: write {out}: {e}");
                                1
                            }
                        },
                        None => {
                            println!("{json}");
                            0
                        }
                    }
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    1
                }
            }
        }
        "sim" => {
            let robot = arg(&rest, "--robot").unwrap_or_else(|| "robots/biped_duck.urdf".into());
            let policy = arg(&rest, "--policy").unwrap_or_else(|| "heuristic".into());
            let steps: usize = arg(&rest, "--steps")
                .and_then(|v| v.parse().ok())
                .unwrap_or(500);
            let rate: f64 = arg(&rest, "--rate")
                .and_then(|v| v.parse().ok())
                .unwrap_or(50.0);
            let tilt: f64 = arg(&rest, "--tilt")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.15);
            let seed: u64 = arg(&rest, "--seed")
                .and_then(|v| v.parse().ok())
                .unwrap_or(1);
            let randomized = has_flag(&rest, "--randomized");
            let dump = arg(&rest, "--dump");
            match load_robot(&robot) {
                Ok(spec) => run_sim_loop(SimRun {
                    spec,
                    policy_desc: policy,
                    hal_kind: "sim".into(),
                    rate_hz: rate,
                    tilt,
                    seed,
                    randomized,
                    steps,
                    dump,
                    safety: SafetyConfig::default(),
                }),
                Err(e) => {
                    eprintln!("error: {e}");
                    1
                }
            }
        }
        "calibrate" => {
            let robot = arg(&rest, "--robot").unwrap_or_else(|| "robots/biped_duck.urdf".into());
            let amplitude: f64 = arg(&rest, "--amplitude")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.5);
            match load_robot(&robot) {
                Ok(spec) => {
                    let neutral = spec.neutral_positions();
                    let joint_name = arg(&rest, "--joint");
                    let joint = match &joint_name {
                        Some(n) => match spec.joint_index(n) {
                            Some(i) => i,
                            None => {
                                eprintln!("error: no controllable joint named '{n}'");
                                1
                            }
                        },
                        None => 0,
                    };
                    if joint >= neutral.len() && joint_name.is_some() {
                        1
                    } else {
                        let label = spec.controllable()[joint].name.clone();
                        let mut hal = SimHal::new(&spec, 50.0, 0.0);
                        match sweep_joint(&mut hal, joint, &neutral, amplitude, 0.02, 200) {
                            Ok((model, est)) => {
                                println!("calibration (SIMULATED sweep -- repeat on hardware HAL for real numbers)");
                                println!("joint: {}", label);
                                println!(
                                    "{}",
                                    serde_json::to_string_pretty(&serde_json::json!({
                                        "joint": label,
                                        "delay_s": model.delay_s,
                                        "tau_s": model.tau_s,
                                        "backlash_rad": model.backlash_rad,
                                        "gain": model.gain,
                                        "achieved_delta": est.achieved_delta,
                                        "commanded_delta": est.commanded_delta,
                                    }))
                                    .unwrap()
                                );
                                0
                            }
                            Err(e) => {
                                eprintln!("error: {e}");
                                1
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    1
                }
            }
        }
        "run-config" => {
            let Some(path) = positional(&rest) else {
                eprintln!("usage: polybot run-config <config.json> [--steps N]");
                return 1;
            };
            match PlatformConfig::load(&path).and_then(|c| {
                c.validate()?;
                Ok(c)
            }) {
                Ok(cfg) => {
                    let steps: usize = arg(&rest, "--steps")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(500);
                    let dump = arg(&rest, "--dump");
                    match load_robot(&cfg.robot) {
                        Ok(spec) => run_sim_loop(SimRun {
                            spec,
                            policy_desc: cfg.policy.clone(),
                            hal_kind: cfg.hal.clone(),
                            rate_hz: cfg.control_hz,
                            tilt: cfg.initial_tilt_rad,
                            seed: cfg.seed,
                            randomized: cfg.randomization.is_some(),
                            steps,
                            dump,
                            safety: cfg.safety.clone(),
                        }),
                        Err(e) => {
                            eprintln!("error: {e}");
                            1
                        }
                    }
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    1
                }
            }
        }
        "world" | "sim2d" => cmd_world(&rest),
        "chat" => cmd_chat(&rest),
        "train" => cmd_train(&rest),
        "demo" => cmd_demo(&rest),
        "learn" => cmd_learn(&rest),
        other => {
            eprintln!("unknown command '{other}'\n");
            usage();
            1
        }
    };
    code
}
