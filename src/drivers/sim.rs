//! Simulated HAL: a deliberately small plant, NOT a physics engine.
//!
//! Two honest abstractions live here:
//! 1. **Actuator model** per joint: command delay + torque-level PD
//!    (stiffness/damping vs armature inertia, effort-clamped) +
//!    backlash deadband + gain — mirroring Isaac Lab's
//!    DelayedImplicitActuatorCfg so Isaac-trained policies transfer into
//!    this plant meaningfully. This is the sim-to-real gap in miniature:
//!    cheap servos do not teleport. Parameters come from
//!    [`crate::calibration`] sweeps of real hardware.
//! 2. **Planar pitch plant**: pitch dynamics `theta'' = (g/L) sin(theta)
//!    - coupling *(u_ankle/hip) - c*theta'` where `u` is the actuated joint
//!    deviation from neutral, weighted by joint role (ankle > hip > knee).
//!    Enough to prove the estimator -> policy -> watchdog -> driver loop
//!    stabilizes or falls over. Real walking physics belongs to MuJoCo /
//!    Isaac Lab on the training side (see `training/README.md`); policies
//!    trained there plug into the same [`crate::hal::Hal`] trait here.

use crate::hal::{Hal, HalResult, JointCommand, SensorFrame};
use crate::spec::RobotSpec;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Tiny deterministic LCG so simulations/domain-randomization are
/// reproducible from a seed without a rand dependency.
#[derive(Debug, Clone)]
pub struct SimpleRng(pub u64);

impl SimpleRng {
    pub fn new(seed: u64) -> Self {
        SimpleRng(seed.wrapping_add(0x9E37_79B9_7F4A_7C15).max(1))
    }
    pub fn next_f64(&mut self) -> f64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f64) / ((1u64 << 53) as f64)
    }
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
    /// Approx Gaussian in [-1, 1] (Irwin-Hall, 3 terms).
    pub fn gauss(&mut self) -> f64 {
        (self.next_f64() + self.next_f64() + self.next_f64() - 1.5) * 2.0 / 3.0
    }
}

fn default_stiffness() -> f64 {
    50.0
}
fn default_damping() -> f64 {
    3.0
}
fn default_armature() -> f64 {
    0.03
}
fn default_effort() -> f64 {
    4.0
}

/// Per-joint actuator behaviour (the "real servo" fingerprint).
///
/// Dynamics are torque-level PD with transport delay (mirroring Isaac
/// Lab's DelayedImplicitActuatorCfg used by the Polybot training tasks):
/// `tau = clamp(kp*(target_delayed - q) - kd*qd, ±effort) * gain`,
/// integrated against `inertia + armature`. `tau_s` is retained as the
/// first-order-equivalent lag used by calibration analysis and domain
/// randomization sampling (damping is derived as `stiffness * tau_s`
/// when sampling randomized instances, giving the same dominant pole).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActuatorModel {
    pub delay_s: f64,
    pub tau_s: f64,
    pub backlash_rad: f64,
    pub gain: f64,
    #[serde(default = "default_stiffness")]
    pub stiffness: f64,
    #[serde(default = "default_damping")]
    pub damping: f64,
    #[serde(default = "default_armature")]
    pub armature: f64,
    #[serde(default = "default_effort")]
    pub effort_limit: f64,
}

impl Default for ActuatorModel {
    /// Nominal hobby smart-servo (STS3215 class) fingerprint.
    fn default() -> Self {
        ActuatorModel {
            delay_s: 0.020,
            tau_s: 0.060,
            backlash_rad: 0.010,
            gain: 1.0,
            stiffness: 50.0,
            damping: 3.0,
            armature: 0.03,
            effort_limit: 4.0,
        }
    }
}

/// Domain-randomization ranges applied when sampling a simulated robot
/// instance (training/eval robustness). Mirrors the JSON in
/// `configs/domain_randomization.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainRandomization {
    pub gravity_scale: (f64, f64),
    pub actuator_gain: (f64, f64),
    pub delay_s: (f64, f64),
    pub tau_s: (f64, f64),
    pub backlash_rad: (f64, f64),
    pub initial_tilt_rad: (f64, f64),
}

impl Default for DomainRandomization {
    fn default() -> Self {
        DomainRandomization {
            gravity_scale: (0.95, 1.05),
            actuator_gain: (0.85, 1.15),
            delay_s: (0.010, 0.040),
            tau_s: (0.040, 0.090),
            backlash_rad: (0.002, 0.020),
            initial_tilt_rad: (-0.05, 0.05),
        }
    }
}

struct JointPlant {
    model: ActuatorModel,
    delay_line: VecDeque<f64>,
    /// Dynamic joint state (before the backlash output stage).
    q: f64,
    qd: f64,
    actuated: f64,
    prev_actuated: f64,
}

impl JointPlant {
    fn new(model: ActuatorModel, neutral: f64, dt: f64) -> Self {
        let steps = ((model.delay_s / dt).round() as usize).min(64);
        let mut delay_line = VecDeque::new();
        for _ in 0..steps {
            delay_line.push_back(neutral);
        }
        JointPlant {
            model,
            delay_line,
            q: neutral,
            qd: 0.0,
            actuated: neutral,
            prev_actuated: neutral,
        }
    }

    fn step(&mut self, cmd: f64, dt: f64) {
        self.delay_line.push_back(cmd);
        let delayed = self.delay_line.pop_front().unwrap_or(cmd);
        // Torque-level PD with effort clamp, integrated in substeps
        // (semi-implicit Euler; stable for these gains at control dt).
        let inertia = (self.model.armature + 0.002).max(1e-6);
        let effort = self.model.effort_limit.max(1e-6);
        let substeps = 4;
        let sdt = dt / substeps as f64;
        for _ in 0..substeps {
            let tau = (self.model.stiffness * (delayed - self.q) - self.model.damping * self.qd)
                .clamp(-effort, effort)
                * self.model.gain;
            self.qd += sdt * tau / inertia;
            self.q += sdt * self.qd;
        }
        // Backlash: output only follows once the shaft exits the deadband.
        let half = 0.5 * self.model.backlash_rad;
        let delta = self.q - self.actuated;
        self.prev_actuated = self.actuated;
        if delta > half {
            self.actuated = self.q - half;
        } else if delta < -half {
            self.actuated = self.q + half;
        }
    }

    fn velocity(&self, dt: f64) -> f64 {
        if dt > 0.0 {
            (self.actuated - self.prev_actuated) / dt
        } else {
            0.0
        }
    }
}

/// The planar balance plant + joint actuator plants.
pub struct PlanarSim {
    joints: Vec<JointPlant>,
    weights: Vec<f64>,
    neutrals: Vec<f64>,
    pub pitch: f64,
    pub pitch_dot: f64,
    gravity_scale: f64,
    coupling: f64,
    dt: f64,
}

const G_OVER_L: f64 = 28.0; // g / 0.35 m, inverted-pendulum instability rate^2
const COUPLING: f64 = 55.0;
const PITCH_DAMPING: f64 = 0.6;

fn role_weight(name: &str) -> f64 {
    let n = name.to_lowercase();
    if n.contains("ankle") {
        1.0
    } else if n.contains("hip") || n.contains("shoulder") {
        0.45
    } else if n.contains("wheel") {
        0.0
    } else {
        0.15
    }
}

impl PlanarSim {
    pub fn new(spec: &RobotSpec, dt: f64, initial_tilt: f64) -> Self {
        Self::with_models(
            spec,
            dt,
            initial_tilt,
            vec![ActuatorModel::default(); spec.joint_count()],
            1.0,
        )
    }

    pub fn with_models(
        spec: &RobotSpec,
        dt: f64,
        initial_tilt: f64,
        models: Vec<ActuatorModel>,
        gravity_scale: f64,
    ) -> Self {
        let joints_spec = spec.controllable();
        let neutrals = spec.neutral_positions();
        let joints = neutrals
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                let m = models.get(i).cloned().unwrap_or_default();
                JointPlant::new(m, n, dt)
            })
            .collect::<Vec<_>>();
        let weights = joints_spec.iter().map(|j| role_weight(&j.name)).collect();
        PlanarSim {
            joints,
            weights,
            neutrals,
            pitch: initial_tilt,
            pitch_dot: 0.0,
            gravity_scale,
            coupling: COUPLING,
            dt,
        }
    }

    /// Sample one randomized robot instance (same seed => same robot).
    pub fn randomized(spec: &RobotSpec, dt: f64, dr: &DomainRandomization, seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed);
        let models = (0..spec.joint_count())
            .map(|_| {
                let tau_s = rng.range(dr.tau_s.0, dr.tau_s.1);
                ActuatorModel {
                    delay_s: rng.range(dr.delay_s.0, dr.delay_s.1),
                    tau_s,
                    backlash_rad: rng.range(dr.backlash_rad.0, dr.backlash_rad.1),
                    gain: rng.range(dr.actuator_gain.0, dr.actuator_gain.1),
                    stiffness: 50.0,
                    // dominant-pole equivalence: tau ≈ damping/stiffness
                    damping: 50.0 * tau_s,
                    armature: 0.03,
                    effort_limit: 4.0,
                }
            })
            .collect();
        let tilt = rng.range(dr.initial_tilt_rad.0, dr.initial_tilt_rad.1);
        Self::with_models(
            spec,
            dt,
            tilt,
            models,
            rng.range(dr.gravity_scale.0, dr.gravity_scale.1),
        )
    }

    pub fn step(&mut self, cmd: &[f64]) {
        let dt = self.dt;
        let mut u = 0.0f64;
        for (i, jp) in self.joints.iter_mut().enumerate() {
            let c = cmd.get(i).copied().unwrap_or(self.neutrals[i]);
            jp.step(c, dt);
            u += self.weights[i] * (jp.actuated - self.neutrals[i]);
        }
        let pitch_ddot = G_OVER_L * self.gravity_scale * self.pitch.sin()
            - self.coupling * u
            - PITCH_DAMPING * self.pitch_dot;
        self.pitch_dot += pitch_ddot * dt;
        self.pitch += self.pitch_dot * dt;
    }

    /// The planted per-joint actuator models (diagnostics/calibration/tests).
    pub fn actuator_models(&self) -> Vec<ActuatorModel> {
        self.joints.iter().map(|j| j.model.clone()).collect()
    }

    pub fn joint_positions(&self) -> Vec<f64> {
        self.joints.iter().map(|j| j.actuated).collect()
    }

    pub fn joint_velocities(&self) -> Vec<f64> {
        self.joints.iter().map(|j| j.velocity(self.dt)).collect()
    }
}

/// [`Hal`] adapter over [`PlanarSim`]: `write()` advances the plant one
/// control step; `read()` synthesizes the sensor frame a real IMU +
/// encoder bus would report (including the gravity reaction in accel).
pub struct SimHal {
    sim: PlanarSim,
    nj: usize,
    dt: f64,
    t_s: f64,
    noise_sigma: f64,
    rng: SimpleRng,
}

impl SimHal {
    pub fn new(spec: &RobotSpec, rate_hz: f64, initial_tilt: f64) -> Self {
        let dt = 1.0 / rate_hz.max(1.0);
        SimHal {
            sim: PlanarSim::new(spec, dt, initial_tilt),
            nj: spec.joint_count(),
            dt,
            t_s: 0.0,
            noise_sigma: 0.0,
            rng: SimpleRng::new(42),
        }
    }

    pub fn randomized(spec: &RobotSpec, rate_hz: f64, dr: &DomainRandomization, seed: u64) -> Self {
        let dt = 1.0 / rate_hz.max(1.0);
        SimHal {
            sim: PlanarSim::randomized(spec, dt, dr, seed),
            nj: spec.joint_count(),
            dt,
            t_s: 0.0,
            noise_sigma: 0.0,
            rng: SimpleRng::new(seed ^ 0x5EED),
        }
    }

    pub fn with_noise(mut self, accel_sigma: f64) -> Self {
        self.noise_sigma = accel_sigma;
        self
    }

    pub fn actuator_models(&self) -> Vec<ActuatorModel> {
        self.sim.actuator_models()
    }

    pub fn truth_pitch(&self) -> f64 {
        self.sim.pitch
    }

    pub fn truth_state(&self) -> (f64, f64) {
        (self.sim.pitch, self.sim.pitch_dot)
    }
}

impl Hal for SimHal {
    fn read(&mut self) -> HalResult<SensorFrame> {
        let (pitch, pitch_dot) = (self.sim.pitch, self.sim.pitch_dot);
        let g = 9.81;
        let mut accel = [-g * pitch.sin(), 0.0, g * pitch.cos()];
        let mut gyro = [0.0, pitch_dot, 0.0];
        if self.noise_sigma > 0.0 {
            for v in accel.iter_mut() {
                *v += self.noise_sigma * self.rng.gauss();
            }
            for v in gyro.iter_mut() {
                *v += 0.01 * self.rng.gauss() * self.noise_sigma.max(0.01);
            }
        }
        Ok(SensorFrame {
            t_s: self.t_s,
            q: self.sim.joint_positions(),
            qd: self.sim.joint_velocities(),
            accel,
            gyro,
            temps_c: vec![None; self.nj],
            battery_v: Some(11.1),
        })
    }

    fn write(&mut self, cmd: &JointCommand) -> HalResult<()> {
        if cmd.position.len() != self.nj {
            return Err(crate::hal::HalError::Transport(format!(
                "sim: command has {} joints, expected {}",
                cmd.position.len(),
                self.nj
            )));
        }
        self.sim.step(&cmd.position);
        self.t_s += self.dt;
        Ok(())
    }

    fn joint_count(&self) -> usize {
        self.nj
    }

    fn name(&self) -> &str {
        "sim"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{JointKind, JointSpec, LinkSpec};

    fn biped_like() -> RobotSpec {
        let j = |name: &str| JointSpec {
            name: name.into(),
            kind: JointKind::Revolute,
            parent: "base".into(),
            child: name.into(),
            axis: [0.0, 1.0, 0.0],
            lower: -1.5,
            upper: 1.5,
            effort_limit: 4.0,
            velocity_limit: 4.0,
        };
        RobotSpec {
            name: "t".into(),
            links: vec![LinkSpec {
                name: "base".into(),
                mass_kg: 1.0,
            }],
            joints: vec![j("hip_l"), j("ankle_l"), j("hip_r"), j("ankle_r")],
            imu: None,
            source: String::new(),
        }
    }

    #[test]
    fn zero_command_falls_over() {
        let spec = biped_like();
        let mut sim = PlanarSim::new(&spec, 0.02, 0.15);
        let neutral = spec.neutral_positions();
        for _ in 0..250 {
            sim.step(&neutral);
        }
        assert!(
            sim.pitch.abs() > 1.0,
            "pitch should diverge, got {}",
            sim.pitch
        );
    }

    #[test]
    fn ankle_pd_stabilizes_pitch() {
        let spec = biped_like();
        let mut sim = PlanarSim::new(&spec, 0.02, 0.15);
        let neutral = spec.neutral_positions();
        for _ in 0..500 {
            // Ideal PD on true pitch (upper bound; real loop uses estimator).
            // Gains retuned for the PD plant (kp=0.7, kd=0.18): the old
            // lag-plant gains (1.0/0.22) resonate with the faster actuator
            // + transport delay (measured: kd>=0.3 diverges in replica).
            let mut cmd = neutral.clone();
            for (i, j) in spec.controllable().iter().enumerate() {
                if j.name.contains("ankle") {
                    cmd[i] = neutral[i] + 0.7 * sim.pitch + 0.18 * sim.pitch_dot;
                } else if j.name.contains("hip") {
                    cmd[i] = neutral[i] + 0.5 * (0.7 * sim.pitch + 0.18 * sim.pitch_dot);
                }
            }
            sim.step(&cmd);
        }
        assert!(sim.pitch.abs() < 0.05, "pitch {} after 10s", sim.pitch);
    }

    #[test]
    fn pd_plant_is_stable_under_large_step() {
        // Effort-clamped PD + armature must not explode (the failure mode
        // that motivated the implicit-PD plant upgrade).
        let spec = biped_like();
        let mut sim = PlanarSim::new(&spec, 0.02, 0.0);
        let mut cmd = spec.neutral_positions();
        cmd[1] = 1.4; // ankle_l large step
        for _ in 0..100 {
            sim.step(&cmd);
            for (i, v) in sim.joint_positions().iter().enumerate() {
                assert!(v.is_finite() && v.abs() < 2.0, "joint {i} exploded: {v}");
            }
            for v in sim.joint_velocities() {
                assert!(v.is_finite() && v.abs() < 30.0, "velocity exploded: {v}");
            }
        }
        assert!(sim.joint_positions()[1] > 1.2, "should settle near target");
    }

    #[test]
    fn rng_is_deterministic() {
        let mut a = SimpleRng::new(7);
        let mut b = SimpleRng::new(7);
        for _ in 0..5 {
            assert_eq!(a.next_f64(), b.next_f64());
        }
        let mut c = SimpleRng::new(8);
        assert_ne!(c.next_f64(), SimpleRng::new(7).next_f64());
    }

    #[test]
    fn actuator_lag_delays_motion() {
        let spec = biped_like();
        let mut sim = PlanarSim::new(&spec, 0.02, 0.0);
        let mut cmd = spec.neutral_positions();
        cmd[1] = 0.5; // ankle_l step (neutral 0)
        sim.step(&cmd);
        let q1 = sim.joint_positions()[1];
        // delay (>=1 step) + lag + backlash: barely moved after 1 tick
        assert!(q1.abs() < 0.05, "q after 1 tick = {q1}");
        for _ in 0..50 {
            sim.step(&cmd);
        }
        let q_end = sim.joint_positions()[1];
        assert!(q_end > 0.4, "q should approach 0.5, got {q_end}");
    }

    #[test]
    fn randomization_is_seeded_and_bounded() {
        let spec = biped_like();
        let dr = DomainRandomization::default();
        let a = PlanarSim::randomized(&spec, 0.02, &dr, 99);
        let b = PlanarSim::randomized(&spec, 0.02, &dr, 99);
        assert_eq!(a.pitch, b.pitch);
        assert!(a.pitch.abs() <= 0.05 + 1e-12);
    }
}
