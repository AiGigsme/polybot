//! Actuator identification (the sim-to-real gap, measured).
//!
//! Procedure, automated against any [`Hal`]: hold all joints neutral, step
//! one joint's target by a known amplitude, record (t, q) at the control
//! rate, then estimate:
//! * **delay** -- time for q to exit 10% of the step (transport + bus lag),
//! * **tau** -- additional time to reach 63.2% of the step (first-order lag),
//! * **steady-state gain / final error** -- q_final vs. commanded (backlash
//!   and offset show up here).
//!
//! Feed the JSON result back into the simulator's [`ActuatorModel`] and into
//! training domain randomization so policies learn on *your* servos'
//! behaviour, not an idealization.

use crate::drivers::sim::ActuatorModel;
use crate::hal::{Hal, JointCommand};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct StepEstimate {
    pub delay_s: f64,
    pub tau_s: f64,
    pub q0: f64,
    pub q_final: f64,
    pub commanded_delta: f64,
    pub achieved_delta: f64,
}

/// Analyze one step-response trace. `t`/`q` are equal-length, `cmd` is the
/// commanded target after the step (step issued at trace start, t[0]).
pub fn analyze_step_response(t: &[f64], q: &[f64], cmd_final: f64) -> Option<StepEstimate> {
    if t.len() < 4 || q.len() != t.len() {
        return None;
    }
    let q0 = q[0];
    let delta_cmd = cmd_final - q0;
    if delta_cmd.abs() < 1e-9 {
        return None;
    }
    let frac = |i: usize| (q[i] - q0) / delta_cmd;
    let t_cross = |level: f64| -> Option<f64> {
        for i in 1..q.len() {
            if frac(i) >= level {
                // linear interpolation between samples
                let (f0, f1) = (frac(i - 1), frac(i));
                let w = if (f1 - f0).abs() > 1e-12 {
                    (level - f0) / (f1 - f0)
                } else {
                    0.0
                };
                return Some(t[i - 1] + w * (t[i] - t[i - 1]) - t[0]);
            }
        }
        None
    };
    let t10 = t_cross(0.10);
    let t63 = t_cross(0.632);
    // For y = 1-exp(-(t-delay)/tau): t10 = delay + 0.1053605*tau and
    // t63 = delay + tau. Solve the pair jointly for (delay, tau).
    let (delay_s, tau_s) = match (t10, t63) {
        (Some(a), Some(b)) => {
            let tau = ((b - a) / (1.0 - 0.105_360_5)).max(0.0);
            let delay = (a - tau * 0.105_360_5).max(0.0);
            (delay, tau)
        }
        _ => return None,
    };
    let q_final = *q.last().unwrap();
    Some(StepEstimate {
        delay_s,
        tau_s,
        q0,
        q_final,
        commanded_delta: delta_cmd,
        achieved_delta: q_final - q0,
    })
}

/// Drive a step sweep on `joint` through any HAL and identify its actuator.
pub fn sweep_joint(
    hal: &mut dyn Hal,
    joint: usize,
    neutral: &[f64],
    amplitude: f64,
    dt: f64,
    steps: usize,
) -> Result<(ActuatorModel, StepEstimate), String> {
    if joint >= neutral.len() {
        return Err(format!(
            "joint {joint} out of range ({} joints)",
            neutral.len()
        ));
    }
    let mut t = Vec::with_capacity(steps);
    let mut q = Vec::with_capacity(steps);
    let mut cmd = neutral.to_vec();
    // settle at neutral for a couple of ticks
    for _ in 0..3 {
        hal.write(&JointCommand {
            position: cmd.clone(),
        })
        .map_err(|e| e.to_string())?;
    }
    cmd[joint] += amplitude;
    for i in 0..steps {
        let frame = hal.read().map_err(|e| e.to_string())?;
        q.push(frame.q[joint]);
        t.push(i as f64 * dt);
        hal.write(&JointCommand {
            position: cmd.clone(),
        })
        .map_err(|e| e.to_string())?;
    }
    let est = analyze_step_response(&t, &q, cmd[joint])
        .ok_or("step response never crossed thresholds (servo stuck? too-large tau?)")?;
    let tau_s = est.tau_s.max(0.001);
    let model = ActuatorModel {
        delay_s: est.delay_s,
        tau_s,
        // residual steady-state error is a practical backlash proxy
        backlash_rad: (est.commanded_delta - est.achieved_delta).abs(),
        gain: if est.commanded_delta.abs() > 1e-9 {
            est.achieved_delta / est.commanded_delta
        } else {
            1.0
        },
        stiffness: 50.0,
        // first-order-equivalent damping for the measured lag (tau ≈ kd/kp)
        damping: (50.0 * tau_s).clamp(0.5, 8.0),
        armature: 0.03,
        effort_limit: 4.0,
    };
    Ok((model, est))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::sim::SimHal;
    use crate::spec::{JointKind, JointSpec, RobotSpec};

    fn spec() -> RobotSpec {
        RobotSpec {
            name: "t".into(),
            links: vec![],
            joints: vec![JointSpec {
                name: "ankle_l".into(),
                kind: JointKind::Revolute,
                parent: "b".into(),
                child: "f".into(),
                axis: [0.0, 1.0, 0.0],
                lower: -1.5,
                upper: 1.5,
                effort_limit: 4.0,
                velocity_limit: 4.0,
            }],
            imu: None,
            source: String::new(),
        }
    }

    #[test]
    fn synthetic_trace_recovers_delay_and_tau() {
        // ideal first-order + 30ms delay, tau=80ms, dt=5ms
        let dt = 0.005;
        let (delay, tau) = (0.030, 0.080);
        let mut t = Vec::new();
        let mut q = Vec::new();
        for i in 0..400 {
            let ti = i as f64 * dt;
            let qi = if ti <= delay {
                0.0
            } else {
                1.0 - (-(ti - delay) / tau).exp()
            };
            t.push(ti);
            q.push(qi);
        }
        let est = analyze_step_response(&t, &q, 1.0).unwrap();
        assert!(
            (est.delay_s - delay).abs() < 0.01,
            "delay {} vs {delay}",
            est.delay_s
        );
        assert!((est.tau_s - tau).abs() < 0.02, "tau {} vs {tau}", est.tau_s);
        assert!((est.achieved_delta - 1.0).abs() < 0.02);
    }

    #[test]
    fn sweep_against_sim_recovers_planted_model() {
        let s = spec();
        // planted: delay 40ms (2 ticks @50Hz), tau 60ms -- the default plant.
        let mut hal = SimHal::new(&s, 50.0, 0.0);
        let neutral = s.neutral_positions();
        let (model, est) = sweep_joint(&mut hal, 0, &neutral, 0.5, 0.02, 200).unwrap();
        assert!(model.delay_s < 0.09, "delay {}", model.delay_s);
        assert!(
            model.tau_s > 0.02 && model.tau_s < 0.20,
            "tau {}",
            model.tau_s
        );
        assert!(est.achieved_delta > 0.35, "achieved {}", est.achieved_delta);
    }

    #[test]
    fn bad_traces_rejected() {
        assert!(analyze_step_response(&[0.0], &[0.0], 1.0).is_none());
        let t: Vec<f64> = (0..20).map(|i| i as f64 * 0.01).collect();
        let q = vec![0.0; 20]; // never moves
        assert!(analyze_step_response(&t, &q, 1.0).is_none());
    }
}
