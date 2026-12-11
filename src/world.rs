//! Basic 2D world simulator: a mobile base + one arm + graspable objects.
//!
//! This is the "standard robot basics" sandbox: the base drives along the
//! floor in **rolling** mode (smooth differential-drive) or **walking**
//! mode (stepped gait with bob/pitch sway — a locomotion *profile* over
//! the same body), the 2-link arm reaches with analytic IK, and the
//! prismatic gripper grasps/releases coloured blocks. Vision detections
//! and an ASCII camera view live in [`crate::vision`]; task policies
//! (expert planner / manual primitives / learned imitation) in
//! [`crate::planner`] and [`crate::learn`]; chat control in
//! [`crate::chat`].
//!
//! World coordinates: x forward (m), y up (m), floor at y=0. The arm works
//! in the sagittal (x-y) plane: shoulder angle from forward-horizontal,
//! positive up; elbow angle relative to the upper arm (negative = forearm
//! bent down/forward, elbow-up posture).

use crate::drivers::sim::SimpleRng;
use crate::estimator::Madgwick;
use crate::hal::{Hal, HalResult, JointCommand, SensorFrame};
use crate::spec::RobotSpec;
use crate::watchdog::Watchdog;

// Arm geometry (matches robots/mobile_manipulator.urdf origins).
pub const L1: f64 = 0.30; // upper arm
pub const L2: f64 = 0.26; // forearm
pub const TOOL: f64 = 0.10; // wrist->tool tip along forearm
pub const L2T: f64 = L2 + TOOL; // effective second link for tip targeting
pub const SHOULDER_DX: f64 = 0.05;
pub const SHOULDER_Y: f64 = 0.35;
pub const WHEEL_R: f64 = 0.09;
pub const GRIP_OPEN: f64 = 0.04;

/// Tip position relative to the shoulder for joint angles (q1, q2).
pub fn fk_rel(q1: f64, q2: f64) -> (f64, f64) {
    (
        L1 * q1.cos() + L2T * (q1 + q2).cos(),
        L1 * q1.sin() + L2T * (q1 + q2).sin(),
    )
}

/// Analytic 2-link IK for a tool-tip target relative to the shoulder.
/// Elbow-up branch (q2 <= 0). Targets beyond reach are clamped along the
/// same direction so callers always get a usable pose.
pub fn ik(dx: f64, dy: f64) -> (f64, f64) {
    let r = (dx * dx + dy * dy).sqrt();
    let max_r = L1 + L2T - 1e-6;
    let min_r = (L1 - L2T).abs() + 1e-6;
    let (dx, dy) = if r > max_r {
        (dx * max_r / r, dy * max_r / r)
    } else if r < min_r && r > 1e-9 {
        (dx * min_r / r, dy * min_r / r)
    } else {
        (dx, dy)
    };
    let cos2 = (((dx * dx + dy * dy) - L1 * L1 - L2T * L2T) / (2.0 * L1 * L2T)).clamp(-1.0, 1.0);
    let q2 = -cos2.acos();
    let q1 = dy.atan2(dx) - (L2T * q2.sin()).atan2(L1 + L2T * q2.cos());
    (q1, q2)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MobilityMode {
    Rolling,
    Walking,
}

impl MobilityMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            MobilityMode::Rolling => "rolling",
            MobilityMode::Walking => "walking",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "rolling" | "roll" | "wheels" | "wheeled" => Some(MobilityMode::Rolling),
            "walking" | "walk" | "legs" | "biped" => Some(MobilityMode::Walking),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WorldObject {
    pub color: String,
    pub x: f64,
    /// Centre height (m). On the floor: size/2.
    pub y: f64,
    pub size: f64,
}

impl WorldObject {
    pub fn on_floor(color: &str, x: f64, size: f64) -> Self {
        WorldObject {
            color: color.to_string(),
            x,
            y: size / 2.0,
            size,
        }
    }
}

/// Extra (sim-native) observation features appended after the contract
/// observation in world episodes. Indices are absolute from the end of
/// the contract block; see `vision_features`.
pub const EXTRA_DIM: usize = 7;
pub const EX_TOOL_DX: usize = 0; // target centre - tool tip, x
pub const EX_TOOL_DY: usize = 1; // target centre - tool tip, y
pub const EX_BASE_DX: usize = 2; // target centre - base x
pub const EX_CARRYING: usize = 3; // 1 if carrying the goal object
pub const EX_GRIP_CLOSED: usize = 4; // 0 open .. 1 closed
pub const EX_VISIBLE: usize = 5; // 1 if target detected by vision
pub const EX_VX: usize = 6; // base forward velocity

pub struct WorldHal {
    dt: f64,
    t_s: f64,
    mode: MobilityMode,
    pub base_x: f64,
    vx: f64,
    prev_vx: f64,
    accel_smooth: f64,
    step_phase: f64,
    sway_pitch: f64,
    prev_sway: f64,
    bob_accel: f64,
    // actuated joints: [wheel_l, wheel_r, shoulder, elbow, gripper]
    q: [f64; 5],
    q_prev: [f64; 5],
    pub objects: Vec<WorldObject>,
    carrying: Option<usize>,
    noise_sigma: f64,
    rng: SimpleRng,
}

impl WorldHal {
    /// Standard scene: blue block at `blue_x`, red distractor beyond it.
    pub fn new(mode: MobilityMode, rate_hz: f64, blue_x: f64) -> Self {
        Self::with_objects(
            mode,
            rate_hz,
            vec![
                WorldObject::on_floor("blue", blue_x, 0.12),
                WorldObject::on_floor("red", blue_x + 0.75, 0.12),
            ],
        )
    }

    pub fn with_objects(mode: MobilityMode, rate_hz: f64, objects: Vec<WorldObject>) -> Self {
        WorldHal {
            dt: 1.0 / rate_hz.max(1.0),
            t_s: 0.0,
            mode,
            base_x: 0.0,
            vx: 0.0,
            prev_vx: 0.0,
            accel_smooth: 0.0,
            step_phase: 0.0,
            sway_pitch: 0.0,
            prev_sway: 0.0,
            bob_accel: 0.0,
            // stowed arm: upper arm up-forward, forearm folded down-forward
            q: [0.0, 0.0, 0.9, -1.5, GRIP_OPEN],
            q_prev: [0.0, 0.0, 0.9, -1.5, GRIP_OPEN],
            objects,
            carrying: None,
            noise_sigma: 0.0,
            rng: SimpleRng::new(7),
        }
    }

    pub fn with_noise(mut self, sigma: f64) -> Self {
        self.noise_sigma = sigma;
        self
    }

    pub fn dt(&self) -> f64 {
        self.dt
    }
    pub fn mode(&self) -> MobilityMode {
        self.mode
    }
    pub fn set_mode(&mut self, mode: MobilityMode) {
        self.mode = mode;
    }
    pub fn vx(&self) -> f64 {
        self.vx
    }
    pub fn carrying(&self) -> Option<&WorldObject> {
        self.carrying.map(|i| &self.objects[i])
    }
    pub fn carrying_color(&self) -> Option<&str> {
        self.carrying().map(|o| o.color.as_str())
    }
    pub fn is_carrying_goal_lifted(&self, goal: &str) -> bool {
        match self.carrying() {
            Some(o) => o.color == goal && o.y > 0.16,
            None => false,
        }
    }
    pub fn object_by_color(&self, color: &str) -> Option<&WorldObject> {
        self.objects.iter().find(|o| o.color == color)
    }
    pub fn shoulder_pos(&self) -> (f64, f64) {
        (self.base_x + SHOULDER_DX, SHOULDER_Y)
    }
    /// Absolute tool-tip position.
    pub fn tool_tip(&self) -> (f64, f64) {
        let (sx, sy) = self.shoulder_pos();
        let (dx, dy) = fk_rel(self.q[2], self.q[3]);
        (sx + dx, sy + dy)
    }
    pub fn joints(&self) -> [f64; 5] {
        self.q
    }

    /// Sim-native extra features for `goal` (see EX_* constants).
    pub fn vision_features(&self, goal: &str) -> [f64; EXTRA_DIM] {
        let (tx, ty) = self.tool_tip();
        let grip_closed = (1.0 - self.q[4] / GRIP_OPEN).clamp(0.0, 1.0);
        match self.object_by_color(goal) {
            Some(o) => {
                let dx_base = o.x - self.base_x;
                let dist = ((o.x - tx).powi(2) + (o.y - ty).powi(2)).sqrt();
                let visible = if dx_base > -0.1 && dist < 3.0 {
                    1.0
                } else {
                    0.0
                };
                [
                    o.x - tx,
                    o.y - ty,
                    dx_base,
                    if self.carrying_color() == Some(goal) {
                        1.0
                    } else {
                        0.0
                    },
                    grip_closed,
                    visible,
                    self.vx,
                ]
            }
            None => [0.0, 0.0, 0.0, 0.0, grip_closed, 0.0, self.vx],
        }
    }

    fn step_physics(&mut self, cmd: &[f64]) {
        let dt = self.dt;
        self.q_prev = self.q;
        // First-order actuator lags (wheels faster than arm joints).
        let a_wheel = 1.0 - (-dt / 0.05).exp();
        let a_arm = 1.0 - (-dt / 0.07).exp();
        let a_grip = 1.0 - (-dt / 0.04).exp();
        for i in 0..2 {
            self.q[i] += (cmd[i] - self.q[i]) * a_wheel;
        }
        for i in 2..4 {
            self.q[i] += (cmd[i] - self.q[i]) * a_arm;
        }
        self.q[4] += (cmd[4].clamp(0.0, GRIP_OPEN) - self.q[4]) * a_grip;

        // Base motion from wheel velocity.
        let wheel_v = ((self.q[0] - self.q_prev[0]) + (self.q[1] - self.q_prev[1])) / (2.0 * dt);
        let vx_meas = wheel_v * WHEEL_R;
        self.prev_vx = self.vx;
        self.vx += (vx_meas - self.vx) * (1.0 - (-dt / 0.08).exp());
        let a_inst = (self.vx - self.prev_vx) / dt;
        self.accel_smooth += (a_inst - self.accel_smooth) * 0.3;

        let speed_factor = (self.vx.abs() / 0.3).clamp(0.0, 1.0);
        let vx_eff = match self.mode {
            MobilityMode::Rolling => self.vx,
            MobilityMode::Walking => {
                self.step_phase += self.vx * dt * 9.0;
                self.vx * (0.82 + 0.18 * self.step_phase.sin())
            }
        };
        self.prev_sway = self.sway_pitch;
        self.sway_pitch = match self.mode {
            MobilityMode::Rolling => 0.0,
            MobilityMode::Walking => 0.045 * self.step_phase.sin() * speed_factor,
        };
        self.bob_accel = match self.mode {
            MobilityMode::Rolling => 0.0,
            MobilityMode::Walking => 0.9 * (2.0 * self.step_phase).sin() * speed_factor,
        };
        self.base_x = (self.base_x + vx_eff * dt).clamp(-0.6, 3.2);

        // Grasp / carry / release.
        let (tx, ty) = self.tool_tip();
        if self.carrying.is_none() && self.q[4] < 0.01 {
            for (i, o) in self.objects.iter().enumerate() {
                let d = ((o.x - tx).powi(2) + (o.y - ty).powi(2)).sqrt();
                if d < 0.08 {
                    self.carrying = Some(i);
                    break;
                }
            }
        }
        if let Some(i) = self.carrying {
            if self.q[4] > 0.025 {
                // Release: object drops to the floor under the tool.
                self.objects[i].x = tx;
                self.objects[i].y = self.objects[i].size / 2.0;
                self.carrying = None;
            } else {
                self.objects[i].x = tx;
                self.objects[i].y = (ty - 0.02).max(self.objects[i].size / 2.0);
            }
        }
        self.t_s += dt;
    }
}

impl Hal for WorldHal {
    fn read(&mut self) -> HalResult<SensorFrame> {
        let dt = self.dt;
        let mut qd = [0.0f64; 5];
        for i in 0..5 {
            qd[i] = (self.q[i] - self.q_prev[i]) / dt;
        }
        let pitch_rate = (self.sway_pitch - self.prev_sway) / dt;
        let mut accel = [self.accel_smooth, 0.0, 9.81 + self.bob_accel];
        let mut gyro = [0.0, pitch_rate, 0.0];
        if self.noise_sigma > 0.0 {
            for v in accel.iter_mut() {
                *v += self.noise_sigma * self.rng.gauss();
            }
            for v in gyro.iter_mut() {
                *v += 0.02 * self.rng.gauss() * self.noise_sigma;
            }
        }
        Ok(SensorFrame {
            t_s: self.t_s,
            q: self.q.to_vec(),
            qd: qd.to_vec(),
            accel,
            gyro,
            temps_c: vec![None; 5],
            battery_v: Some((11.6 - 0.004 * self.t_s).max(10.4)),
        })
    }

    fn write(&mut self, cmd: &JointCommand) -> HalResult<()> {
        if cmd.position.len() != 5 {
            return Err(crate::hal::HalError::Transport(format!(
                "world: command has {} joints, expected 5",
                cmd.position.len()
            )));
        }
        self.step_physics(&cmd.position);
        Ok(())
    }

    fn joint_count(&self) -> usize {
        5
    }

    fn name(&self) -> &str {
        "world-sim"
    }
}

#[derive(Debug, Clone)]
pub struct EpisodeOutcome {
    pub ticks: usize,
    pub tripped: Option<String>,
    pub success: bool,
    pub carrying: Option<String>,
    pub base_x: f64,
}

/// Run one world episode through estimator → contract obs + vision extras →
/// policy → watchdog → HAL. `log` receives phase/social lines and optional
/// ASCII frames. `record`, when given, captures (features, sent-action)
/// pairs every tick for imitation learning.
#[allow(clippy::too_many_arguments)]
pub fn run_world_episode(
    hal: &mut WorldHal,
    spec: &RobotSpec,
    policy: &mut dyn crate::policy::Policy,
    goal_color: &str,
    max_ticks: usize,
    mut record: Option<&mut crate::learn::Dataset>,
    show_every: usize,
    log: &mut dyn FnMut(&str),
) -> EpisodeOutcome {
    let mut estimator = Madgwick::default();
    let mut watchdog = Watchdog::new(crate::watchdog::SafetyConfig::default());
    let mut prev_action = spec.neutral_positions();
    let wheel_idx = crate::planner::role_indices(spec)
        .map(|(w, _, _, _)| w)
        .unwrap_or([usize::MAX, usize::MAX]);
    let mut last_t: Option<f64> = None;
    let mut last_phase = String::new();
    let dt = hal.dt();
    let mut outcome = EpisodeOutcome {
        ticks: 0,
        tripped: None,
        success: false,
        carrying: None,
        base_x: hal.base_x,
    };

    for tick in 0..max_ticks {
        if tick > 0 && policy.is_done() {
            break;
        }
        let frame = match hal.read() {
            Ok(f) => f,
            Err(e) => {
                outcome.tripped = Some(format!("read failure: {e}"));
                break;
            }
        };
        let now_s = tick as f64 * dt;
        let frame_dt = last_t.map(|t| (frame.t_s - t).max(1e-6)).unwrap_or(dt);
        let sensor_age = match last_t {
            Some(t) => (now_s - t).max(0.0),
            None => 0.0,
        };
        if last_t.is_none() {
            estimator.init_from_gravity(frame.accel);
        }
        last_t = Some(frame.t_s);
        estimator.update(frame.gyro, frame.accel, frame_dt);

        let quat = estimator.quaternion();
        let mut obs = spec.build_observation(
            &frame.q,
            &frame.qd,
            frame.accel,
            frame.gyro,
            quat,
            &prev_action,
            [0.0, 0.0, 0.0],
        );
        let extras = hal.vision_features(goal_color);
        obs.extend(extras.iter().map(|v| *v as f32));

        let phase = policy.phase().to_string();
        if phase != last_phase && !phase.is_empty() {
            log(&format!("  [{phase}]"));
            last_phase = phase;
        }

        let raw = policy.act(&obs);
        let cmd = watchdog.sanitize(
            &raw,
            spec,
            &frame.q,
            &frame.qd,
            &frame.temps_c,
            estimator.tilt(),
            sensor_age,
        );
        if let Some(ds) = record.as_deref_mut() {
            // Record wheel actions as per-tick deltas (cmd - current q):
            // absolute wheel targets accumulate over an episode, so
            // averaging them across demonstrations is meaningless. Arm /
            // gripper targets are poses and stay absolute. KnnPolicy adds
            // the predicted wheel delta back onto the current angle.
            let mut rec = cmd.clone();
            for w in wheel_idx {
                if w < rec.len() {
                    rec[w] = cmd[w] - frame.q[w];
                }
            }
            ds.push(crate::learn::extract_features(&obs, spec), rec);
        }
        if let Err(e) = hal.write(&JointCommand {
            position: cmd.clone(),
        }) {
            outcome.tripped = Some(format!("write failure: {e}"));
            break;
        }
        prev_action = cmd;
        outcome.ticks = tick + 1;
        if show_every > 0 && (tick + 1) % show_every == 0 {
            let view = crate::vision::render_ascii(hal);
            log(&view);
        }
        if watchdog.is_tripped() {
            outcome.tripped = watchdog.tripped().map(|t| t.to_string());
            log(&format!(
                "  watchdog tripped: {:?}",
                outcome.tripped.as_deref().unwrap_or("")
            ));
            break;
        }
    }
    outcome.success = hal.is_carrying_goal_lifted(goal_color);
    outcome.carrying = hal.carrying_color().map(|s| s.to_string());
    outcome.base_x = hal.base_x;
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ik_fk_round_trip() {
        for (dx, dy) in [
            (0.4, -0.27),
            (0.2, 0.25),
            (0.55, -0.1),
            (0.1, -0.3),
            (-0.1, 0.3),
        ] {
            let (q1, q2) = ik(dx, dy);
            let (fx, fy) = fk_rel(q1, q2);
            assert!(
                (fx - dx).abs() < 1e-6 && (fy - dy).abs() < 1e-6,
                "target ({dx},{dy}) -> fk ({fx:.3},{fy:.3})"
            );
        }
        // unreachable target clamps to max reach along the direction
        let (q1, q2) = ik(2.0, 0.0);
        let (fx, fy) = fk_rel(q1, q2);
        assert!((fx.hypot(fy) - (L1 + L2T)).abs() < 1e-6);
    }

    #[test]
    fn rolling_base_moves_walking_sways() {
        let mk = |mode: MobilityMode| WorldHal::new(mode, 20.0, 1.35);
        let mut roll = mk(MobilityMode::Rolling);
        let mut walk = mk(MobilityMode::Walking);
        // ramp wheel targets: 3 rad/s * r=0.09 => ~0.27 m/s
        let mut wheel = 0.0;
        for _ in 0..60 {
            wheel += 3.0 * 0.05;
            let cmd = JointCommand {
                position: vec![wheel, wheel, 0.9, -1.5, GRIP_OPEN],
            };
            roll.write(&cmd).unwrap();
            walk.write(&cmd).unwrap();
        }
        assert!(roll.base_x > 0.4, "rolling travelled {}", roll.base_x);
        assert!(walk.base_x > 0.3, "walking travelled {}", walk.base_x);
        let fr = roll.read().unwrap();
        let fw = walk.read().unwrap();
        assert!(
            fr.gyro[1].abs() < 1e-9,
            "rolling gyro_y ~ 0, got {}",
            fr.gyro[1]
        );
        assert!(
            fw.accel[2] != 9.81 || fw.gyro[1].abs() > 0.0,
            "walking shows gait sway"
        );
    }

    #[test]
    fn grasp_and_release_by_closing_gripper_at_object() {
        let mut hal = WorldHal::new(MobilityMode::Rolling, 20.0, 0.35);
        // place tip at blue block centre (0.35, 0.06): shoulder rel (0.30, -0.29)
        let (q1, q2) = ik(0.30, -0.29);
        assert!(hal.carrying().is_none());
        for _ in 0..40 {
            hal.write(&JointCommand {
                position: vec![0.0, 0.0, q1, q2, 0.0],
            })
            .unwrap();
        }
        assert_eq!(
            hal.carrying_color(),
            Some("blue"),
            "closed gripper at block grasps it"
        );
        // lift: move tip up 0.25 while holding
        let (lq1, lq2) = ik(0.30, -0.04);
        for _ in 0..40 {
            hal.write(&JointCommand {
                position: vec![0.0, 0.0, lq1, lq2, 0.0],
            })
            .unwrap();
        }
        assert!(hal.is_carrying_goal_lifted("blue"));
        // open gripper: drops to floor
        for _ in 0..20 {
            hal.write(&JointCommand {
                position: vec![0.0, 0.0, lq1, lq2, GRIP_OPEN],
            })
            .unwrap();
        }
        assert!(hal.carrying().is_none());
        let o = hal.object_by_color("blue").unwrap();
        assert!(
            (o.y - 0.06).abs() < 1e-9,
            "dropped object rests on floor, y={}",
            o.y
        );
    }

    #[test]
    fn vision_features_point_at_target() {
        let hal = WorldHal::new(MobilityMode::Rolling, 20.0, 1.35);
        let ex = hal.vision_features("blue");
        assert!((ex[EX_BASE_DX] - 1.35).abs() < 1e-9);
        assert_eq!(ex[EX_VISIBLE], 1.0);
        assert_eq!(ex[EX_CARRYING], 0.0);
        let exr = hal.vision_features("red");
        assert!((exr[EX_BASE_DX] - 2.10).abs() < 1e-9);
    }
}
