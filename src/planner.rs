//! Task policies for the world simulator.
//!
//! [`ExpertPickupPolicy`] is a hand-built state machine — approach the
//! target block, align the tool above it, descend, close the gripper,
//! lift — using analytic IK ([`crate::world::ik`]) on the vision extras.
//! It is the "competent robot" baseline: chat pickup commands run it, and
//! `polybot demo` records it as training data.
//!
//! [`ManualPolicy`] executes one primitive at a time (drive, raise/lower
//! arm, gripper…) — this is what a human drives in **training mode**;
//! its motions get recorded and imitated by [`crate::learn`].

use crate::policy::Policy;
use crate::spec::RobotSpec;
use crate::world::{
    fk_rel, ik, MobilityMode, EX_BASE_DX, EX_CARRYING, EX_TOOL_DX, EX_TOOL_DY, GRIP_OPEN, WHEEL_R,
};

/// Joint indices by role for mobile_manipulator-like specs.
pub fn role_indices(spec: &RobotSpec) -> Option<([usize; 2], usize, usize, usize)> {
    let wheels: Vec<usize> = spec
        .controllable()
        .iter()
        .enumerate()
        .filter(|(_, j)| j.name.to_lowercase().contains("wheel"))
        .map(|(i, _)| i)
        .collect();
    let find = |needle: &str| {
        spec.controllable()
            .iter()
            .position(|j| j.name.to_lowercase().contains(needle))
    };
    Some((
        [wheels[0], wheels.get(1).copied().unwrap_or(wheels[0])],
        find("shoulder")?,
        find("elbow")?,
        find("gripper")?,
    ))
}

struct Roles {
    wheels: [usize; 2],
    shoulder: usize,
    elbow: usize,
    gripper: usize,
    extras_base: usize,
    dt: f64,
}

impl Roles {
    fn new(spec: &RobotSpec, rate_hz: f64) -> Self {
        let (wheels, shoulder, elbow, gripper) = role_indices(spec)
            .expect("mobile_manipulator-like spec (wheels/shoulder/elbow/gripper)");
        Roles {
            wheels,
            shoulder,
            elbow,
            gripper,
            extras_base: spec.obs_dim(),
            dt: 1.0 / rate_hz.max(1.0),
        }
    }
    fn ex(&self, obs: &[f32], i: usize) -> f64 {
        obs.get(self.extras_base + i).copied().unwrap_or(0.0) as f64
    }
    fn q(&self, obs: &[f32], idx: usize) -> f64 {
        obs.get(idx).copied().unwrap_or(0.0) as f64
    }
    fn base_cmd(&self, obs: &[f32], n: usize) -> Vec<f64> {
        (0..n).map(|i| self.q(obs, i)).collect()
    }
    fn drive(&self, cmd: &mut [f64], wheel_targets: &mut [f64; 2], vx: f64) {
        for w in wheel_targets.iter_mut() {
            *w += vx / WHEEL_R * self.dt;
        }
        cmd[self.wheels[0]] = wheel_targets[0];
        cmd[self.wheels[1]] = wheel_targets[1];
    }
    /// Wheel targets are absolute angles: anchor them to the current wheel
    /// positions on first use. (Policies are recreated per primitive
    /// command in chat/train mode; starting targets at 0 would command
    /// the wheels backwards toward zero!)
    fn init_wheels(&self, obs: &[f32], wheel_targets: &mut [f64; 2], init: &mut bool) {
        if !*init {
            *wheel_targets = [self.q(obs, self.wheels[0]), self.q(obs, self.wheels[1])];
            *init = true;
        }
    }
    fn arm_to(&self, cmd: &mut [f64], rel_dx: f64, rel_dy: f64) {
        let (q1, q2) = ik(rel_dx, rel_dy);
        cmd[self.shoulder] = q1;
        cmd[self.elbow] = q2;
    }
    fn tool_rel(&self, obs: &[f32]) -> (f64, f64) {
        fk_rel(self.q(obs, self.shoulder), self.q(obs, self.elbow))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Approach,
    Align,
    Descend,
    Close,
    Lift,
    Done,
    Failed,
}

impl Phase {
    fn name(&self) -> &'static str {
        match self {
            Phase::Approach => "approach",
            Phase::Align => "align arm",
            Phase::Descend => "lower arm",
            Phase::Close => "close gripper",
            Phase::Lift => "lift",
            Phase::Done => "done",
            Phase::Failed => "failed",
        }
    }
}

/// Expert pick-and-lift state machine for a coloured block.
pub struct ExpertPickupPolicy {
    roles: Roles,
    n: usize,
    goal: String,
    phase: Phase,
    phase_ticks: u32,
    retries: u32,
    wheel_targets: [f64; 2],
    wheels_init: bool,
    lift_target: (f64, f64),
    #[allow(dead_code)]
    mode: MobilityMode,
}

impl ExpertPickupPolicy {
    pub fn new(spec: &RobotSpec, goal_color: &str, rate_hz: f64, mode: MobilityMode) -> Self {
        let roles = Roles::new(spec, rate_hz);
        ExpertPickupPolicy {
            n: spec.act_dim(),
            roles,
            goal: goal_color.to_string(),
            phase: Phase::Approach,
            phase_ticks: 0,
            retries: 0,
            wheel_targets: [0.0, 0.0],
            wheels_init: false,
            lift_target: (0.0, 0.0),
            mode,
        }
    }

    fn goto(&mut self, p: Phase) {
        self.phase = p;
        self.phase_ticks = 0;
    }
}

impl Policy for ExpertPickupPolicy {
    fn act(&mut self, obs: &[f32]) -> Vec<f64> {
        let r = &self.roles;
        r.init_wheels(obs, &mut self.wheel_targets, &mut self.wheels_init);
        self.phase_ticks += 1;
        let mut cmd = r.base_cmd(obs, self.n);
        let (tdx, tdy) = r.tool_rel(obs);
        let ex0 = r.ex(obs, EX_TOOL_DX);
        let ex1 = r.ex(obs, EX_TOOL_DY);
        let gap = r.ex(obs, EX_BASE_DX);
        let carrying = r.ex(obs, EX_CARRYING) > 0.5;
        let grip_q = r.q(obs, r.gripper);
        match self.phase {
            Phase::Approach => {
                let vx = (1.5 * (gap - 0.42)).clamp(-0.15, 0.35);
                r.drive(&mut cmd, &mut self.wheel_targets, vx);
                cmd[r.shoulder] = 0.9;
                cmd[r.elbow] = -1.5;
                cmd[r.gripper] = GRIP_OPEN;
                if gap.abs() > 0.0 && (gap - 0.42).abs() < 0.035 && vx.abs() < 0.03 {
                    self.goto(Phase::Align);
                } else if self.phase_ticks > 400 {
                    self.goto(Phase::Failed);
                }
            }
            Phase::Align => {
                let vx = (1.5 * (gap - 0.42)).clamp(-0.1, 0.1);
                r.drive(&mut cmd, &mut self.wheel_targets, vx);
                r.arm_to(&mut cmd, tdx + ex0, tdy + ex1 + 0.16);
                cmd[r.gripper] = GRIP_OPEN;
                let err = (ex0 * ex0 + (ex1 + 0.16).powi(2)).sqrt();
                if err < 0.035 || self.phase_ticks > 150 {
                    self.goto(Phase::Descend);
                }
            }
            Phase::Descend => {
                r.arm_to(&mut cmd, tdx + ex0, tdy + ex1 + 0.01);
                cmd[r.gripper] = GRIP_OPEN;
                let err = (ex0 * ex0 + (ex1 + 0.01).powi(2)).sqrt();
                if err < 0.03 || self.phase_ticks > 150 {
                    self.goto(Phase::Close);
                }
            }
            Phase::Close => {
                r.arm_to(&mut cmd, tdx + ex0, tdy + ex1 + 0.01);
                cmd[r.gripper] = 0.0;
                if (grip_q < 0.008 && self.phase_ticks > 10) || self.phase_ticks > 40 {
                    self.lift_target = (tdx, tdy + 0.25);
                    self.goto(Phase::Lift);
                }
            }
            Phase::Lift => {
                r.arm_to(&mut cmd, self.lift_target.0, self.lift_target.1);
                cmd[r.gripper] = 0.0;
                if carrying && tdy >= self.lift_target.1 - 0.03 {
                    self.goto(Phase::Done);
                } else if !carrying && self.phase_ticks > 50 && self.retries < 2 {
                    self.retries += 1;
                    self.goto(Phase::Descend);
                } else if self.phase_ticks > 120 {
                    self.goto(if carrying { Phase::Done } else { Phase::Failed });
                }
            }
            Phase::Done => {
                cmd[r.gripper] = 0.0;
            }
            Phase::Failed => {
                cmd[r.gripper] = GRIP_OPEN;
            }
        }
        let _ = &self.goal;
        cmd
    }

    fn name(&self) -> &str {
        "expert"
    }
    fn phase(&self) -> &str {
        self.phase.name()
    }
    fn is_done(&self) -> bool {
        matches!(self.phase, Phase::Done | Phase::Failed)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Primitive {
    DriveForward,
    DriveBack,
    Hold,
    PreGrasp,
    GraspPoint,
    LowerArm,
    RaiseArm,
    CloseGripper,
    OpenGripper,
}

impl Primitive {
    pub fn name(&self) -> &'static str {
        match self {
            Primitive::DriveForward => "drive forward",
            Primitive::DriveBack => "drive back",
            Primitive::Hold => "hold",
            Primitive::PreGrasp => "arm to pre-grasp",
            Primitive::GraspPoint => "arm to grasp point",
            Primitive::LowerArm => "lower arm",
            Primitive::RaiseArm => "raise arm",
            Primitive::CloseGripper => "close gripper",
            Primitive::OpenGripper => "open gripper",
        }
    }
}

/// One manual primitive — the teleoperation building block for training mode.
pub struct ManualPolicy {
    roles: Roles,
    n: usize,
    primitive: Primitive,
    wheel_targets: [f64; 2],
    wheels_init: bool,
}

impl ManualPolicy {
    pub fn new(spec: &RobotSpec, primitive: Primitive, rate_hz: f64) -> Self {
        let roles = Roles::new(spec, rate_hz);
        ManualPolicy {
            n: spec.act_dim(),
            roles,
            primitive,
            wheel_targets: [0.0, 0.0],
            wheels_init: false,
        }
    }
    pub fn primitive(&self) -> Primitive {
        self.primitive
    }
}

impl Policy for ManualPolicy {
    fn act(&mut self, obs: &[f32]) -> Vec<f64> {
        let r = &self.roles;
        r.init_wheels(obs, &mut self.wheel_targets, &mut self.wheels_init);
        let mut cmd = r.base_cmd(obs, self.n);
        let (tdx, tdy) = r.tool_rel(obs);
        match self.primitive {
            Primitive::DriveForward => r.drive(&mut cmd, &mut self.wheel_targets, 0.25),
            Primitive::DriveBack => r.drive(&mut cmd, &mut self.wheel_targets, -0.20),
            Primitive::Hold => {}
            Primitive::PreGrasp => r.arm_to(
                &mut cmd,
                tdx + r.ex(obs, EX_TOOL_DX),
                tdy + r.ex(obs, EX_TOOL_DY) + 0.16,
            ),
            Primitive::GraspPoint => r.arm_to(
                &mut cmd,
                tdx + r.ex(obs, EX_TOOL_DX),
                tdy + r.ex(obs, EX_TOOL_DY) + 0.01,
            ),
            Primitive::LowerArm => r.arm_to(&mut cmd, 0.40, -0.27),
            Primitive::RaiseArm => r.arm_to(&mut cmd, 0.22, 0.28),
            Primitive::CloseGripper => cmd[r.gripper] = 0.0,
            Primitive::OpenGripper => cmd[r.gripper] = GRIP_OPEN,
        }
        cmd
    }
    fn name(&self) -> &str {
        "manual"
    }
    fn phase(&self) -> &str {
        self.primitive.name()
    }
}

/// Drive up to the target block and stop at grasping distance (no grasp).
pub struct GoToPolicy {
    roles: Roles,
    n: usize,
    wheel_targets: [f64; 2],
    wheels_init: bool,
    ticks: u32,
    done: bool,
}

impl GoToPolicy {
    pub fn new(spec: &RobotSpec, rate_hz: f64) -> Self {
        GoToPolicy {
            roles: Roles::new(spec, rate_hz),
            n: spec.act_dim(),
            wheel_targets: [0.0, 0.0],
            wheels_init: false,
            ticks: 0,
            done: false,
        }
    }
}

impl Policy for GoToPolicy {
    fn act(&mut self, obs: &[f32]) -> Vec<f64> {
        let r = &self.roles;
        r.init_wheels(obs, &mut self.wheel_targets, &mut self.wheels_init);
        self.ticks += 1;
        let mut cmd = r.base_cmd(obs, self.n);
        let gap = r.ex(obs, EX_BASE_DX);
        let vx = (1.5 * (gap - 0.42)).clamp(-0.15, 0.35);
        r.drive(&mut cmd, &mut self.wheel_targets, vx);
        cmd[r.shoulder] = 0.9;
        cmd[r.elbow] = -1.5;
        cmd[r.gripper] = GRIP_OPEN;
        if ((gap - 0.42).abs() < 0.035 && vx.abs() < 0.03) || self.ticks > 400 {
            self.done = true;
        }
        cmd
    }
    fn name(&self) -> &str {
        "goto"
    }
    fn phase(&self) -> &str {
        "approach"
    }
    fn is_done(&self) -> bool {
        self.done
    }
}
