//! Layer 3: hardware abstraction layer.
//!
//! A driver is anything that can (a) report joint positions/velocities, IMU
//! accel/gyro, joint temperatures and battery, and (b) accept absolute joint
//! position targets. Everything above this trait -- estimator, watchdog,
//! policy, control loop -- is hardware-agnostic and unit-tested against
//! [`drivers::mock::MockHal`] and [`drivers::sim::SimHal`]. Real transports
//! (Feetech serial servos, SocketCAN brushless drives) implement the same
//! trait behind Cargo features; their wire-level encoding lives in
//! `drivers::feetech` / `drivers::can` as pure, tested functions.

use std::fmt;

#[derive(Debug, Clone)]
pub struct SensorFrame {
    /// Monotonic timestamp, seconds (driver clock).
    pub t_s: f64,
    /// Joint positions, rad, controllable-joint order.
    pub q: Vec<f64>,
    /// Joint velocities, rad/s.
    pub qd: Vec<f64>,
    /// Accelerometer, m/s^2, body frame (level+stationary reads ~[0,0,+g]).
    pub accel: [f64; 3],
    /// Gyroscope, rad/s, body frame.
    pub gyro: [f64; 3],
    /// Per-joint temperature in deg C, when the bus reports it.
    pub temps_c: Vec<Option<f64>>,
    pub battery_v: Option<f64>,
}

impl SensorFrame {
    pub fn new(t_s: f64, nj: usize) -> Self {
        SensorFrame {
            t_s,
            q: vec![0.0; nj],
            qd: vec![0.0; nj],
            accel: [0.0, 0.0, 9.81],
            gyro: [0.0, 0.0, 0.0],
            temps_c: vec![None; nj],
            battery_v: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct JointCommand {
    /// Absolute joint position targets, rad, controllable-joint order.
    pub position: Vec<f64>,
}

#[derive(Debug)]
pub enum HalError {
    Transport(String),
    Unsupported(String),
}

impl fmt::Display for HalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HalError::Transport(m) => write!(f, "HAL transport error: {m}"),
            HalError::Unsupported(m) => write!(f, "HAL unsupported: {m}"),
        }
    }
}

impl std::error::Error for HalError {}

pub type HalResult<T> = Result<T, HalError>;

/// The driver contract. Implementations must be `Send` (the realtime loop
/// may live on its own thread) and must never block indefinitely in `read`:
/// the watchdog treats stale frames as a trip condition, not a hang.
pub trait Hal: Send {
    fn read(&mut self) -> HalResult<SensorFrame>;
    fn write(&mut self, cmd: &JointCommand) -> HalResult<()>;
    fn joint_count(&self) -> usize;
    fn name(&self) -> &str;
}

/// Boxed HALs are HALs (the CLI selects drivers at runtime).
impl Hal for Box<dyn Hal> {
    fn read(&mut self) -> HalResult<SensorFrame> {
        (**self).read()
    }
    fn write(&mut self, cmd: &JointCommand) -> HalResult<()> {
        (**self).write(cmd)
    }
    fn joint_count(&self) -> usize {
        (**self).joint_count()
    }
    fn name(&self) -> &str {
        (**self).name()
    }
}
