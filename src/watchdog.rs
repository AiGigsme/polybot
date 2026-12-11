//! Safety watchdog: the last line of defence between a policy and hardware.
//!
//! Every command passes through [`Watchdog::sanitize`] before reaching a
//! driver. It (a) clamps joint targets to URDF limits, (b) rate-limits the
//! per-tick step, and (c) *trips* -- latching a fault and substituting a
//! hold-current-position command -- on excessive tilt, joint over-speed,
//! over-temperature, stale sensors, NaN policy output, or manual e-stop.
//! A trip never clears itself: [`Watchdog::reset`] is an explicit operator
//! action, mirroring real robot safety practice.

use crate::spec::RobotSpec;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafetyConfig {
    /// Trip when body tilt from vertical exceeds this (rad). Default 1.0.
    pub max_tilt_rad: f64,
    /// Trip when any measured joint velocity exceeds this (rad/s).
    pub max_joint_vel_rad_s: f64,
    /// Max target change per tick (rad). Limits command jerk.
    pub max_cmd_step_rad: f64,
    /// Trip when any reported joint temperature exceeds this (deg C).
    /// Set to 0.0 to disable the check (temperatures not reported).
    pub temp_limit_c: f64,
    /// Trip when the newest sensor frame is older than this (s).
    pub sensor_timeout_s: f64,
}

impl Default for SafetyConfig {
    fn default() -> Self {
        SafetyConfig {
            max_tilt_rad: 1.0,
            max_joint_vel_rad_s: 12.0,
            max_cmd_step_rad: 0.35,
            temp_limit_c: 75.0,
            sensor_timeout_s: 0.25,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TripReason {
    Tilt { tilt_rad: f64, limit_rad: f64 },
    OverSpeed { joint: usize, value_rad_s: f64 },
    OverTemp { joint: usize, temp_c: f64 },
    SensorStale { age_s: f64 },
    PolicyNaN { joint: usize },
    Estop,
    DimensionMismatch { expected: usize, got: usize },
}

impl std::fmt::Display for TripReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TripReason::Tilt {
                tilt_rad,
                limit_rad,
            } => {
                write!(f, "tilt {tilt_rad:.3} rad exceeds limit {limit_rad:.3}")
            }
            TripReason::OverSpeed { joint, value_rad_s } => {
                write!(f, "joint {joint} over-speed {value_rad_s:.2} rad/s")
            }
            TripReason::OverTemp { joint, temp_c } => {
                write!(f, "joint {joint} over-temperature {temp_c:.1} C")
            }
            TripReason::SensorStale { age_s } => {
                write!(f, "sensor frame stale by {age_s:.3} s")
            }
            TripReason::PolicyNaN { joint } => write!(f, "policy output NaN at joint {joint}"),
            TripReason::Estop => write!(f, "e-stop asserted"),
            TripReason::DimensionMismatch { expected, got } => {
                write!(f, "command has {got} joints, robot expects {expected}")
            }
        }
    }
}

pub struct Watchdog {
    pub cfg: SafetyConfig,
    tripped: Option<TripReason>,
    last_cmd: Vec<f64>,
}

impl Watchdog {
    pub fn new(cfg: SafetyConfig) -> Self {
        Watchdog {
            cfg,
            tripped: None,
            last_cmd: Vec::new(),
        }
    }

    pub fn tripped(&self) -> Option<&TripReason> {
        self.tripped.as_ref()
    }

    pub fn is_tripped(&self) -> bool {
        self.tripped.is_some()
    }

    /// Latch an e-stop. Cleared only by [`Watchdog::reset`].
    pub fn estop(&mut self, reason: TripReason) {
        if self.tripped.is_none() {
            self.tripped = Some(reason);
        }
    }

    pub fn reset(&mut self) {
        self.tripped = None;
        self.last_cmd.clear();
    }

    fn trip(&mut self, reason: TripReason, hold: &[f64]) -> Vec<f64> {
        if self.tripped.is_none() {
            self.tripped = Some(reason);
        }
        self.last_cmd = hold.to_vec();
        hold.to_vec()
    }

    /// Sanitize a policy command.
    ///
    /// Returns the (possibly clamped) command to send. On any trip this
    /// returns `hold_positions` (the measured joint positions: freeze in
    /// place) and latches the fault in [`Watchdog::tripped`].
    #[allow(clippy::too_many_arguments)]
    pub fn sanitize(
        &mut self,
        cmd: &[f64],
        spec: &RobotSpec,
        measured_q: &[f64],
        measured_qd: &[f64],
        temps_c: &[Option<f64>],
        tilt_rad: f64,
        sensor_age_s: f64,
    ) -> Vec<f64> {
        let joints = spec.controllable();
        let n = joints.len();
        let hold: Vec<f64> = (0..n)
            .map(|i| measured_q.get(i).copied().unwrap_or(0.0))
            .collect();

        if let Some(reason) = &self.tripped {
            let r = reason.clone();
            return self.trip(r, &hold);
        }
        if cmd.len() != n {
            return self.trip(
                TripReason::DimensionMismatch {
                    expected: n,
                    got: cmd.len(),
                },
                &hold,
            );
        }
        if sensor_age_s > self.cfg.sensor_timeout_s {
            return self.trip(
                TripReason::SensorStale {
                    age_s: sensor_age_s,
                },
                &hold,
            );
        }
        if tilt_rad > self.cfg.max_tilt_rad {
            return self.trip(
                TripReason::Tilt {
                    tilt_rad,
                    limit_rad: self.cfg.max_tilt_rad,
                },
                &hold,
            );
        }
        for (i, &qd) in measured_qd.iter().enumerate().take(n) {
            if qd.abs() > self.cfg.max_joint_vel_rad_s {
                return self.trip(
                    TripReason::OverSpeed {
                        joint: i,
                        value_rad_s: qd,
                    },
                    &hold,
                );
            }
        }
        if self.cfg.temp_limit_c > 0.0 {
            for (i, t) in temps_c.iter().enumerate() {
                if let Some(tc) = t {
                    if *tc > self.cfg.temp_limit_c {
                        return self.trip(
                            TripReason::OverTemp {
                                joint: i,
                                temp_c: *tc,
                            },
                            &hold,
                        );
                    }
                }
            }
        }
        for (i, &c) in cmd.iter().enumerate() {
            if !c.is_finite() {
                return self.trip(TripReason::PolicyNaN { joint: i }, &hold);
            }
        }

        // Clamp to limits, then rate-limit the step from the last command.
        let prev: Vec<f64> = if self.last_cmd.len() == n {
            self.last_cmd.clone()
        } else {
            hold.clone()
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let (lo, hi) = if joints[i].kind == crate::spec::JointKind::Continuous {
                (f64::NEG_INFINITY, f64::INFINITY)
            } else {
                (joints[i].lower, joints[i].upper)
            };
            let mut v = cmd[i].clamp(lo, hi);
            let step = self.cfg.max_cmd_step_rad;
            v = v.clamp(prev[i] - step, prev[i] + step);
            // Limits win over the rate limiter at the boundary:
            v = v.clamp(lo, hi);
            out.push(v);
        }
        self.last_cmd = out.clone();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{JointKind, JointSpec, RobotSpec};

    fn spec() -> RobotSpec {
        RobotSpec {
            name: "t".into(),
            links: vec![],
            joints: vec![JointSpec {
                name: "hip".into(),
                kind: JointKind::Revolute,
                parent: "base".into(),
                child: "l".into(),
                axis: [0.0, 1.0, 0.0],
                lower: -1.0,
                upper: 1.0,
                effort_limit: 4.0,
                velocity_limit: 4.0,
            }],
            imu: None,
            source: String::new(),
        }
    }

    fn run(w: &mut Watchdog, cmd: &[f64]) -> Vec<f64> {
        w.sanitize(cmd, &spec(), &[0.0], &[0.0], &[None], 0.1, 0.0)
    }

    #[test]
    fn clamps_to_urdf_limits() {
        let mut w = Watchdog::new(SafetyConfig {
            max_cmd_step_rad: 10.0,
            ..Default::default()
        });
        let out = run(&mut w, &[5.0]);
        assert!((out[0] - 1.0).abs() < 1e-12);
        assert!(!w.is_tripped());
    }

    #[test]
    fn rate_limits_step() {
        let mut w = Watchdog::new(SafetyConfig::default());
        let out = run(&mut w, &[1.0]);
        // prev = hold (0.0), step limit 0.35
        assert!(out[0] <= 0.35 + 1e-12, "got {}", out[0]);
    }

    #[test]
    fn tilt_trips_and_holds_and_latches() {
        let mut w = Watchdog::new(SafetyConfig::default());
        let out = w.sanitize(&[0.5], &spec(), &[0.25], &[0.0], &[None], 2.0, 0.0);
        assert_eq!(out, vec![0.25]); // hold measured position
        assert!(matches!(w.tripped(), Some(TripReason::Tilt { .. })));
        // latched: even a benign command keeps holding until reset
        let out2 = run(&mut w, &[0.0]);
        assert_eq!(out2, vec![0.0]); // measured q in run() is 0.0
        assert!(w.is_tripped());
        w.reset();
        assert!(!w.is_tripped());
    }

    #[test]
    fn nan_temp_speed_and_stale_all_trip() {
        let mut w = Watchdog::new(SafetyConfig::default());
        w.sanitize(&[f64::NAN], &spec(), &[0.0], &[0.0], &[None], 0.0, 0.0);
        assert!(matches!(w.tripped(), Some(TripReason::PolicyNaN { .. })));

        let mut w = Watchdog::new(SafetyConfig::default());
        w.sanitize(&[0.0], &spec(), &[0.0], &[0.0], &[Some(90.0)], 0.0, 0.0);
        assert!(matches!(w.tripped(), Some(TripReason::OverTemp { .. })));

        let mut w = Watchdog::new(SafetyConfig::default());
        w.sanitize(&[0.0], &spec(), &[0.0], &[99.0], &[None], 0.0, 0.0);
        assert!(matches!(w.tripped(), Some(TripReason::OverSpeed { .. })));

        let mut w = Watchdog::new(SafetyConfig::default());
        w.sanitize(&[0.0], &spec(), &[0.0], &[0.0], &[None], 0.0, 5.0);
        assert!(matches!(w.tripped(), Some(TripReason::SensorStale { .. })));

        let mut w = Watchdog::new(SafetyConfig::default());
        let out = w.sanitize(&[0.0, 0.0], &spec(), &[0.0], &[0.0], &[None], 0.0, 0.0);
        assert_eq!(out.len(), 1);
        assert!(matches!(
            w.tripped(),
            Some(TripReason::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn continuous_joint_is_not_limit_clamped() {
        let mut s = spec();
        s.joints[0].kind = JointKind::Continuous;
        let mut w = Watchdog::new(SafetyConfig {
            max_cmd_step_rad: 100.0,
            ..Default::default()
        });
        let out = w.sanitize(&[42.0], &s, &[0.0], &[0.0], &[None], 0.0, 0.0);
        assert_eq!(out[0], 42.0);
    }
}
