//! Polybot -- a standalone, hardware-agnostic robotics platform in Rust.
//!
//! Five architectural layers (see `docs/BLUEPRINT.md` for the full design):
//! 1. **Blueprint** -- URDF/MJCF -> [`spec::RobotSpec`] (joint limits, masses,
//!    sensors; auto-derives policy input/output dimensions).
//! 2. **Training** -- external (Python + Isaac Lab / MuJoCo). This crate
//!    defines the contract training must match ([`spec::RobotSpec::to_contract_json`])
//!    and provides the actuator plant + domain randomization used on the
//!    Rust side of sim-to-real.
//! 3. **HAL** -- [`hal::Hal`] trait + drivers: mock, simulator, Feetech
//!    STS3215 / Dynamixel wire protocols, CAN (ODrive) encoders.
//! 4. **Runtime** -- fixed-rate deterministic control loop
//!    ([`control::ControlLoop`]), Madgwick state estimation
//!    ([`estimator::Madgwick`]), safety watchdog ([`watchdog::Watchdog`]),
//!    policies ([`policy`]: heuristic / pure-Rust MLP / ONNX behind feature).
//! 5. **Middleware** -- JSONL telemetry flight recorder ([`telemetry`]);
//!    the sink trait is the seam where Zenoh pub/sub plugs in on hardware.
//!
//! Plus a basic 2D **world simulator** ([`world`]): rolling/walking
//! mobility modes, a 2-link arm with gripper, object grasping, `vision`
//! detections + ASCII view, `chat` command control, and `learn`
//! (imitation learning from manual demonstrations in training mode).

pub mod calibration;
pub mod chat;
pub mod config;
pub mod control;
pub mod drivers;
pub mod estimator;
pub mod hal;
pub mod learn;
pub mod onnx_policy;
pub mod planner;
pub mod policy;
pub mod spec;
pub mod telemetry;
pub mod urdf;
pub mod vision;
pub mod watchdog;
pub mod world;

pub use config::PlatformConfig;
pub use control::{ControlConfig, ControlLoop};
pub use drivers::sim::{ActuatorModel, DomainRandomization, PlanarSim, SimHal};
pub use spec::RobotSpec;
pub use urdf::load_robot;
pub use watchdog::{SafetyConfig, Watchdog};
