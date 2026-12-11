//! Layer 1 output: the hardware-agnostic robot description.
//!
//! A [`RobotSpec`] is derived from a URDF (or MJCF) file at startup. It is the
//! single source of truth for "how many inputs/outputs does the policy need":
//! joint order is document order, and the observation layout is fixed by
//! contract v1 (below). Training code consumes exactly this layout via
//! `polybot spec <robot.urdf>`, so a policy trained in Isaac Lab / MuJoCo and
//! the Rust runtime can never silently disagree about vector ordering.

use serde::Serialize;

/// Observation/action contract version. Bump only with a layout change.
pub const OBS_SPEC_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum JointKind {
    Revolute,
    Continuous,
    Prismatic,
    Fixed,
}

impl JointKind {
    /// Fixed joints are structure, not actuators: no policy dimension.
    pub fn controllable(self) -> bool {
        self != JointKind::Fixed
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct JointSpec {
    pub name: String,
    pub kind: JointKind,
    pub parent: String,
    pub child: String,
    pub axis: [f64; 3],
    pub lower: f64,
    pub upper: f64,
    pub effort_limit: f64,
    pub velocity_limit: f64,
}

impl JointSpec {
    /// Centre of the travel range (neutral standing pose for revolute joints).
    pub fn neutral(&self) -> f64 {
        match self.kind {
            JointKind::Continuous | JointKind::Fixed => 0.0,
            _ => {
                if self.upper > self.lower {
                    0.5 * (self.lower + self.upper)
                } else {
                    0.0
                }
            }
        }
    }

    pub fn range(&self) -> f64 {
        if self.kind == JointKind::Continuous {
            0.0
        } else {
            (self.upper - self.lower).abs()
        }
    }

    /// Normalized position in [-0.5, 0.5]-ish (0 for continuous joints, whose
    /// angle wraps and therefore carries no absolute information).
    pub fn normalized(&self, q: f64) -> f64 {
        let r = self.range();
        if r > 1e-9 {
            (q - self.neutral()) / r
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LinkSpec {
    pub name: String,
    pub mass_kg: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImuSpec {
    pub name: String,
    pub rate_hz: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RobotSpec {
    pub name: String,
    pub links: Vec<LinkSpec>,
    /// All joints in document order.
    pub joints: Vec<JointSpec>,
    pub imu: Option<ImuSpec>,
    /// Path the spec was loaded from ("" when built in memory / tests).
    pub source: String,
}

/// Half-open index ranges of each observation block (contract v1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObsLayout {
    pub q: (usize, usize),
    pub qd: (usize, usize),
    pub q_norm: (usize, usize),
    pub accel: (usize, usize), // 3, m/s^2, body frame
    pub gyro: (usize, usize),  // 3, rad/s, body frame
    pub quat: (usize, usize),  // 4, wxyz, body->world
    pub prev_action: (usize, usize),
    pub cmd: (usize, usize), // 3: command vx, vy, yaw_rate
}

#[derive(Debug, Clone, PartialEq)]
pub struct Issue {
    pub is_error: bool,
    pub message: String,
}

impl Issue {
    pub fn error(message: impl Into<String>) -> Self {
        Issue {
            is_error: true,
            message: message.into(),
        }
    }
    pub fn warning(message: impl Into<String>) -> Self {
        Issue {
            is_error: false,
            message: message.into(),
        }
    }
}

impl RobotSpec {
    /// Controllable (non-fixed) joints in document order = action order.
    pub fn controllable(&self) -> Vec<&JointSpec> {
        self.joints
            .iter()
            .filter(|j| j.kind.controllable())
            .collect()
    }

    pub fn joint_count(&self) -> usize {
        self.controllable().len()
    }

    pub fn joint_index(&self, name: &str) -> Option<usize> {
        self.controllable().iter().position(|j| j.name == name)
    }

    pub fn total_mass(&self) -> f64 {
        self.links.iter().map(|l| l.mass_kg).sum()
    }

    /// Contract v1: [q(n) | qd(n) | q_norm(n) | accel(3) | gyro(3) |
    /// quat(4) | prev_action(n) | cmd(3)] = 4n + 13.
    pub fn obs_dim(&self) -> usize {
        4 * self.joint_count() + 13
    }

    pub fn act_dim(&self) -> usize {
        self.joint_count()
    }

    pub fn obs_layout(&self) -> ObsLayout {
        let n = self.joint_count();
        let q = (0, n);
        let qd = (n, 2 * n);
        let q_norm = (2 * n, 3 * n);
        let accel = (3 * n, 3 * n + 3);
        let gyro = (3 * n + 3, 3 * n + 6);
        let quat = (3 * n + 6, 3 * n + 10);
        let prev_action = (3 * n + 10, 4 * n + 10);
        let cmd = (4 * n + 10, 4 * n + 13);
        ObsLayout {
            q,
            qd,
            q_norm,
            accel,
            gyro,
            quat,
            prev_action,
            cmd,
        }
    }

    /// Human-readable field name per observation index (for training export).
    pub fn obs_field_names(&self) -> Vec<String> {
        let l = self.obs_layout();
        let mut names = Vec::with_capacity(self.obs_dim());
        let joints = self.controllable();
        for j in &joints {
            names.push(format!("q:{}", j.name));
        }
        for j in &joints {
            names.push(format!("qd:{}", j.name));
        }
        for j in &joints {
            names.push(format!("q_norm:{}", j.name));
        }
        let _ = l;
        for a in ["accel_x", "accel_y", "accel_z"] {
            names.push(a.to_string());
        }
        for a in ["gyro_x", "gyro_y", "gyro_z"] {
            names.push(a.to_string());
        }
        for a in ["quat_w", "quat_x", "quat_y", "quat_z"] {
            names.push(a.to_string());
        }
        for j in &joints {
            names.push(format!("prev_action:{}", j.name));
        }
        for a in ["cmd_vx", "cmd_vy", "cmd_yaw_rate"] {
            names.push(a.to_string());
        }
        names
    }

    /// Neutral (mid-range) position for every controllable joint.
    pub fn neutral_positions(&self) -> Vec<f64> {
        self.controllable().iter().map(|j| j.neutral()).collect()
    }

    /// Assemble one contract-v1 observation vector. Missing/short inputs are
    /// zero-padded so a miswired sensor degrades the observation instead of
    /// crashing the control loop (the watchdog handles hard failures).
    // One parameter per contract-v1 block, mirroring the layout 1:1.
    #[allow(clippy::too_many_arguments)]
    pub fn build_observation(
        &self,
        q: &[f64],
        qd: &[f64],
        accel: [f64; 3],
        gyro: [f64; 3],
        quat_wxyz: [f64; 4],
        prev_action: &[f64],
        cmd: [f64; 3],
    ) -> Vec<f32> {
        let n = self.joint_count();
        let mut obs = vec![0f32; self.obs_dim()];
        let joints = self.controllable();
        for i in 0..n {
            obs[i] = q.get(i).copied().unwrap_or(0.0) as f32;
            obs[n + i] = qd.get(i).copied().unwrap_or(0.0) as f32;
            obs[2 * n + i] = joints[i].normalized(q.get(i).copied().unwrap_or(0.0)) as f32;
            obs[3 * n + 10 + i] = prev_action.get(i).copied().unwrap_or(0.0) as f32;
        }
        obs[3 * n] = accel[0] as f32;
        obs[3 * n + 1] = accel[1] as f32;
        obs[3 * n + 2] = accel[2] as f32;
        obs[3 * n + 3] = gyro[0] as f32;
        obs[3 * n + 4] = gyro[1] as f32;
        obs[3 * n + 5] = gyro[2] as f32;
        obs[3 * n + 6] = quat_wxyz[0] as f32;
        obs[3 * n + 7] = quat_wxyz[1] as f32;
        obs[3 * n + 8] = quat_wxyz[2] as f32;
        obs[3 * n + 9] = quat_wxyz[3] as f32;
        obs[4 * n + 10] = cmd[0] as f32;
        obs[4 * n + 11] = cmd[1] as f32;
        obs[4 * n + 12] = cmd[2] as f32;
        obs
    }

    /// The contract document handed to the training pipeline
    /// (`polybot spec robot.urdf`). Training must match this exactly.
    pub fn to_contract_json(&self) -> serde_json::Value {
        let l = self.obs_layout();
        serde_json::json!({
            "contract_version": OBS_SPEC_VERSION,
            "robot": self.name,
            "source": self.source,
            "joint_count": self.joint_count(),
            "obs_dim": self.obs_dim(),
            "act_dim": self.act_dim(),
            "total_mass_kg": self.total_mass(),
            "joints": self.controllable().iter().map(|j| serde_json::json!({
                "name": j.name,
                "kind": format!("{:?}", j.kind).to_lowercase(),
                "lower": j.lower, "upper": j.upper,
                "effort_limit": j.effort_limit,
                "velocity_limit": j.velocity_limit,
                "neutral": j.neutral(),
            })).collect::<Vec<_>>(),
            "imu": self.imu.as_ref().map(|i| serde_json::json!({
                "name": i.name, "rate_hz": i.rate_hz
            })),
            "obs_layout": {
                "q": l.q, "qd": l.qd, "q_norm": l.q_norm,
                "accel": l.accel, "gyro": l.gyro, "quat_wxyz": l.quat,
                "prev_action": l.prev_action, "cmd": l.cmd,
            },
            "obs_fields": self.obs_field_names(),
            "quat_convention": "wxyz, body->world, world z up",
            "action_convention": "absolute joint position targets (rad), controllable-joint order",
        })
    }

    /// Lint the description. Errors block bring-up; warnings are advisory.
    pub fn validate(&self) -> Vec<Issue> {
        let mut issues = Vec::new();
        if self.joints.is_empty() {
            issues.push(Issue::error("robot has no joints"));
        }
        let mut seen: Vec<&str> = Vec::new();
        for j in &self.joints {
            if seen.contains(&j.name.as_str()) {
                issues.push(Issue::error(format!("duplicate joint name '{}'", j.name)));
            }
            seen.push(&j.name);
            if j.kind.controllable() && j.kind != JointKind::Continuous {
                if j.upper <= j.lower {
                    issues.push(Issue::error(format!(
                        "joint '{}': upper ({}) <= lower ({})",
                        j.name, j.upper, j.lower
                    )));
                }
                if (j.upper - j.lower) < 0.05 {
                    issues.push(Issue::warning(format!(
                        "joint '{}': travel range is only {:.3} rad",
                        j.name,
                        j.upper - j.lower
                    )));
                }
            }
            if j.effort_limit <= 0.0 {
                issues.push(Issue::warning(format!(
                    "joint '{}': no positive effort limit in URDF",
                    j.name
                )));
            }
            if j.velocity_limit <= 0.0 {
                issues.push(Issue::warning(format!(
                    "joint '{}': no positive velocity limit in URDF",
                    j.name
                )));
            }
        }
        let mut seen_links: Vec<&str> = Vec::new();
        for l in &self.links {
            if seen_links.contains(&l.name.as_str()) {
                issues.push(Issue::error(format!("duplicate link name '{}'", l.name)));
            }
            seen_links.push(&l.name);
            if l.mass_kg < 0.0 {
                issues.push(Issue::error(format!("link '{}': negative mass", l.name)));
            }
        }
        if self.imu.is_none() {
            issues.push(Issue::warning(
                "no <sensor type=\"imu\"> declared; runtime assumes one body IMU",
            ));
        }
        if self.joint_count() == 0 {
            issues.push(Issue::error("robot has no controllable joints"));
        }
        issues
    }
}

/// Pitch (rotation about body Y) from a wxyz quaternion, radians.
pub fn pitch_from_quat(q: [f64; 4]) -> f64 {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    (2.0 * (w * y - z * x)).clamp(-1.0, 1.0).asin()
}

/// Roll (rotation about body X) from a wxyz quaternion, radians.
pub fn roll_from_quat(q: [f64; 4]) -> f64 {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    (2.0 * (w * x + y * z)).clamp(-1.0, 1.0).asin()
}

/// Tilt angle between body +Z and world +Z: 0 when level, pi when upside down.
pub fn tilt_from_quat(q: [f64; 4]) -> f64 {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    // world-up expressed in body frame is R^T * (0,0,1); its z component:
    let cos_tilt = 1.0 - 2.0 * (x * x + y * y);
    // (equivalently w^2+z^2-x^2-y^2 for a unit quaternion)
    let c = (w * w + z * z - x * x - y * y).clamp(-1.0, 1.0);
    let _ = cos_tilt;
    c.acos()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joint(name: &str, lo: f64, hi: f64) -> JointSpec {
        JointSpec {
            name: name.into(),
            kind: JointKind::Revolute,
            parent: "base".into(),
            child: name.into(),
            axis: [0.0, 1.0, 0.0],
            lower: lo,
            upper: hi,
            effort_limit: 4.0,
            velocity_limit: 4.0,
        }
    }

    fn two_joint_spec() -> RobotSpec {
        RobotSpec {
            name: "testbot".into(),
            links: vec![LinkSpec {
                name: "base".into(),
                mass_kg: 1.0,
            }],
            joints: vec![joint("hip", -1.0, 1.0), joint("knee", -2.0, 0.0)],
            imu: Some(ImuSpec {
                name: "imu".into(),
                rate_hz: 200.0,
            }),
            source: String::new(),
        }
    }

    #[test]
    fn obs_and_action_dims_follow_contract() {
        let s = two_joint_spec();
        assert_eq!(s.act_dim(), 2);
        assert_eq!(s.obs_dim(), 4 * 2 + 13);
        assert_eq!(s.obs_field_names().len(), s.obs_dim());
        assert_eq!(s.obs_field_names()[0], "q:hip");
        assert_eq!(s.obs_field_names()[2], "qd:hip");
        assert_eq!(s.obs_field_names()[6], "accel_x");
        assert_eq!(s.obs_field_names()[8], "accel_z");
        assert_eq!(s.obs_field_names()[20], "cmd_yaw_rate");
    }

    #[test]
    fn fixed_joints_do_not_get_policy_dimensions() {
        let mut s = two_joint_spec();
        let mut fixed = joint("mount", -1.0, 1.0);
        fixed.kind = JointKind::Fixed;
        s.joints.push(fixed);
        assert_eq!(s.joint_count(), 2);
        assert_eq!(s.act_dim(), 2);
    }

    #[test]
    fn build_observation_places_blocks() {
        let s = two_joint_spec();
        let obs = s.build_observation(
            &[0.5, -1.0],
            &[0.1, 0.2],
            [0.0, 0.0, 9.81],
            [0.0, 0.03, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            &[0.4, -0.9],
            [0.2, 0.0, -0.1],
        );
        assert_eq!(obs.len(), s.obs_dim());
        assert!((obs[0] - 0.5).abs() < 1e-6); // q hip
        assert!((obs[2] - 0.1).abs() < 1e-6); // qd hip
                                              // q_norm hip: (0.5-0)/2 = 0.25; knee: (-1-(-1))/2 = 0
        assert!((obs[4] - 0.25).abs() < 1e-6);
        assert!((obs[5]).abs() < 1e-6);
        assert!((obs[8] - 9.81).abs() < 1e-4); // accel_z
        assert!((obs[12] - 1.0).abs() < 1e-6); // quat_w
        assert!((obs[16] - 0.4).abs() < 1e-6); // prev_action hip
        assert!((obs[18] - 0.2).abs() < 1e-6); // cmd_vx
        assert!((obs[20] + 0.1).abs() < 1e-6); // cmd_yaw_rate
    }

    #[test]
    fn validate_flags_bad_limits_and_duplicates() {
        let mut s = two_joint_spec();
        s.joints.push(joint("hip", 1.0, -1.0)); // duplicate + inverted
        let issues = s.validate();
        assert!(issues
            .iter()
            .any(|i| i.is_error && i.message.contains("duplicate")));
        assert!(issues
            .iter()
            .any(|i| i.is_error && i.message.contains("upper")));
    }

    #[test]
    fn tilt_and_pitch_of_known_quaternions() {
        // level
        assert!(tilt_from_quat([1.0, 0.0, 0.0, 0.0]).abs() < 1e-9);
        assert!(pitch_from_quat([1.0, 0.0, 0.0, 0.0]).abs() < 1e-9);
        // 90 deg pitch about Y: w=cos45, y=sin45
        let s = (std::f64::consts::FRAC_PI_4).sin();
        let c = (std::f64::consts::FRAC_PI_4).cos();
        assert!((pitch_from_quat([c, 0.0, s, 0.0]) - std::f64::consts::FRAC_PI_2).abs() < 1e-9);
        assert!((tilt_from_quat([c, 0.0, s, 0.0]) - std::f64::consts::FRAC_PI_2).abs() < 1e-9);
        // upside down about X
        assert!((tilt_from_quat([0.0, 1.0, 0.0, 0.0]) - std::f64::consts::PI).abs() < 1e-9);
    }

    #[test]
    fn neutral_and_normalized() {
        let j = joint("knee", -2.0, 0.0);
        assert!((j.neutral() + 1.0).abs() < 1e-12);
        assert!((j.normalized(-1.0)).abs() < 1e-12);
        assert!((j.normalized(-2.0) + 0.5).abs() < 1e-12);
    }
}
