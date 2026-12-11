//! Layer 2/4 interface: policies map observations -> joint targets.
//!
//! Three implementations ship, all behind the same trait so the control
//! loop never changes when the "brain" does:
//! * [`HeuristicBalancePolicy`] -- classical PD on estimator pitch. Works
//!   today, no training; proves the whole loop end-to-end (and is the
//!   safe bring-up controller before any learned policy is trusted).
//! * [`MlpPolicy`] -- pure-Rust MLP forward pass over JSON weights.
//!   `training/export` writes this format alongside ONNX so the identical
//!   network can run with zero native dependencies (laptop/CI) or via
//!   ONNX Runtime/TensorRT on the Jetson (feature `onnx`).
//! * [`ZeroPolicy`] -- holds neutral. Deliberately falls over in sim:
//!   the negative control that proves the watchdog/sim are honest.

use crate::spec::{pitch_from_quat, RobotSpec};

pub trait Policy: Send {
    /// `obs` is a contract-v1 vector from [`RobotSpec::build_observation`]
    /// (world-sim policies additionally receive the sim-native vision
    /// extras appended after it — see `world::vision_features`).
    /// Returns absolute joint position targets (rad), controllable order.
    fn act(&mut self, obs: &[f32]) -> Vec<f64>;
    fn name(&self) -> &str;
    /// Human-readable currentsub-task label for logging (default: none).
    fn phase(&self) -> &str {
        ""
    }
    /// True when a task policy considers its episode complete.
    fn is_done(&self) -> bool {
        false
    }
}

/// Load a policy by CLI/config descriptor:
/// `zero` | `heuristic` | `mlp:<weights.json>` | `onnx:<model.onnx>` (feature).
pub fn load_policy(spec: &RobotSpec, descriptor: &str) -> Result<Box<dyn Policy>, String> {
    if descriptor == "zero" {
        Ok(Box::new(ZeroPolicy::new(spec)))
    } else if descriptor == "heuristic" {
        Ok(Box::new(HeuristicBalancePolicy::new(spec)))
    } else if let Some(path) = descriptor.strip_prefix("mlp:") {
        Ok(Box::new(
            MlpPolicy::load_json(path, spec.obs_dim(), spec.act_dim())?
                .with_neutral(spec.neutral_positions()),
        ))
    } else if let Some(path) = descriptor.strip_prefix("onnx:") {
        #[cfg(feature = "onnx")]
        {
            Ok(Box::new(crate::onnx_policy::OnnxPolicy::load_with_neutral(
                path,
                spec.obs_dim(),
                spec.act_dim(),
                spec.neutral_positions(),
                1.0,
            )?))
        }
        #[cfg(not(feature = "onnx"))]
        {
            let _ = path;
            Err("policy 'onnx:...' needs the `onnx` Cargo feature \
                 (cargo build --features onnx); a pure-Rust 'mlp:<weights.json>' \
                 export of the same network works without it"
                .to_string())
        }
    } else {
        Err(format!(
            "unknown policy descriptor '{descriptor}' (use zero | heuristic | mlp:<path> | onnx:<path>)"
        ))
    }
}

/// Holds every joint at its neutral (mid-range) position, always.
#[derive(Debug, Clone)]
pub struct ZeroPolicy {
    neutral: Vec<f64>,
}

impl ZeroPolicy {
    pub fn new(spec: &RobotSpec) -> Self {
        ZeroPolicy {
            neutral: spec.neutral_positions(),
        }
    }
}

impl Policy for ZeroPolicy {
    fn act(&mut self, _obs: &[f32]) -> Vec<f64> {
        self.neutral.clone()
    }
    fn name(&self) -> &str {
        "zero"
    }
}

/// Classical balance controller: PD on estimated pitch, distributed to
/// ankles (full gain) and hips (half gain) by joint-name role. This is the
/// "standing still" controller every trained policy must beat, and the
/// fallback used while real policies are being validated on hardware.
pub struct HeuristicBalancePolicy {
    neutral: Vec<f64>,
    ankle_idx: Vec<usize>,
    hip_idx: Vec<usize>,
    pub kp: f64,
    pub kd: f64,
    quat_off: usize,
    gyro_y_off: usize,
}

impl HeuristicBalancePolicy {
    pub fn new(spec: &RobotSpec) -> Self {
        let l = spec.obs_layout();
        let (mut ankle_idx, mut hip_idx) = (Vec::new(), Vec::new());
        for (i, j) in spec.controllable().iter().enumerate() {
            let n = j.name.to_lowercase();
            if n.contains("ankle") {
                ankle_idx.push(i);
            } else if n.contains("hip") || n.contains("shoulder") {
                hip_idx.push(i);
            }
        }
        HeuristicBalancePolicy {
            neutral: spec.neutral_positions(),
            ankle_idx,
            hip_idx,
            // Gains from an empirical sweep over domain-randomized plants
            // (seeds 1..=10, delay<=40ms, tau<=90ms, gain 0.85..=1.15):
            // kp=1.0/kd=0.22 limit-cycles at +-0.28 rad and kd>=0.24 trips
            // over-speed on several seeds (derivative lead goes negative
            // through actuator lag at the oscillation frequency), while
            // kp=0.50/kd=0.15 settles every seed to |pitch| < 0.05 rad.
            // See tests/platform.rs robustness sweep.
            kp: 0.50,
            kd: 0.15,
            quat_off: l.quat.0,
            gyro_y_off: l.gyro.0 + 1,
        }
    }

    fn pitch_and_rate(&self, obs: &[f32]) -> (f64, f64) {
        let q = [
            obs.get(self.quat_off).copied().unwrap_or(1.0) as f64,
            obs.get(self.quat_off + 1).copied().unwrap_or(0.0) as f64,
            obs.get(self.quat_off + 2).copied().unwrap_or(0.0) as f64,
            obs.get(self.quat_off + 3).copied().unwrap_or(0.0) as f64,
        ];
        let pitch = pitch_from_quat(q);
        let rate = obs.get(self.gyro_y_off).copied().unwrap_or(0.0) as f64;
        (pitch, rate)
    }
}

impl Policy for HeuristicBalancePolicy {
    fn act(&mut self, obs: &[f32]) -> Vec<f64> {
        let (pitch, rate) = self.pitch_and_rate(obs);
        let drive = self.kp * pitch + self.kd * rate;
        let mut cmd = self.neutral.clone();
        for &i in &self.ankle_idx {
            cmd[i] = self.neutral[i] + drive;
        }
        for &i in &self.hip_idx {
            cmd[i] = self.neutral[i] + 0.5 * drive;
        }
        cmd
    }

    fn name(&self) -> &str {
        "heuristic"
    }
}

/// Pure-Rust MLP. Weights JSON format (written by training/export):
/// ```json
/// { "obs_dim": N, "act_dim": M, "output_scale": 1.0,
///   "layers": [ {"weights": [[...]], "bias": [...], "activation": "tanh"},
///               {"weights": [[...]], "bias": [...], "activation": "linear"} ] }
/// ```
/// `weights` is row-major [out][in]. Hidden layers tanh, output linear in
/// every exported policy to date; per-layer activation is honoured anyway.
#[derive(Debug, Clone)]
pub struct MlpPolicy {
    layers: Vec<MlpLayer>,
    obs_dim: usize,
    act_dim: usize,
    output_scale: f64,
    neutral: Vec<f64>,
}

#[derive(Debug, Clone)]
struct MlpLayer {
    weights: Vec<Vec<f64>>, // [out][in]
    bias: Vec<f64>,
    tanh: bool,
}

impl MlpPolicy {
    pub fn load_json(path: &str, expect_obs: usize, expect_act: usize) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read policy weights {path}: {e}"))?;
        Self::from_json(&text, expect_obs, expect_act).map_err(|e| format!("{path}: {e}"))
    }

    pub fn from_json(text: &str, expect_obs: usize, expect_act: usize) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("policy JSON: {e}"))?;
        let obs_dim = v.get("obs_dim").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let act_dim = v.get("act_dim").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        if obs_dim != expect_obs || act_dim != expect_act {
            return Err(format!(
                "policy dims obs={obs_dim} act={act_dim} do not match robot obs={expect_obs} act={expect_act} -- retrain/re-export for this robot"
            ));
        }
        let layers_v = v
            .get("layers")
            .and_then(|x| x.as_array())
            .ok_or("policy JSON missing \"layers\" array")?;
        if layers_v.is_empty() {
            return Err("policy JSON has no layers".into());
        }
        let mut layers = Vec::new();
        let mut prev_out = obs_dim;
        for (li, lv) in layers_v.iter().enumerate() {
            let tanh = lv.get("activation").and_then(|x| x.as_str()) != Some("linear");
            let weights_v = lv
                .get("weights")
                .and_then(|x| x.as_array())
                .ok_or_else(|| format!("layer {li} missing weights"))?;
            let bias: Vec<f64> = lv
                .get("bias")
                .and_then(|x| x.as_array())
                .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())
                .unwrap_or_default();
            let mut weights = Vec::new();
            for row in weights_v {
                let r: Vec<f64> = row
                    .as_array()
                    .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())
                    .unwrap_or_default();
                if r.len() != prev_out {
                    return Err(format!(
                        "layer {li}: weight row has {} inputs, expected {prev_out}",
                        r.len()
                    ));
                }
                weights.push(r);
            }
            if bias.len() != weights.len() {
                return Err(format!(
                    "layer {li}: bias len {} != weight rows {}",
                    bias.len(),
                    weights.len()
                ));
            }
            prev_out = weights.len();
            layers.push(MlpLayer {
                weights,
                bias,
                tanh,
            });
        }
        if prev_out != act_dim {
            return Err(format!(
                "final layer outputs {prev_out}, expected act_dim {act_dim}"
            ));
        }
        let output_scale = v
            .get("output_scale")
            .and_then(|x| x.as_f64())
            .unwrap_or(1.0);
        Ok(MlpPolicy {
            layers,
            obs_dim,
            act_dim,
            output_scale,
            // neutral filled by caller via with_neutral when built through
            // load_policy; default zeros here are replaced there. See
            // load_policy_with_neutral.
            neutral: Vec::new(),
        })
    }

    pub fn with_neutral(mut self, neutral: Vec<f64>) -> Self {
        if neutral.len() == self.act_dim {
            self.neutral = neutral;
        }
        self
    }

    pub fn forward(&self, obs: &[f32]) -> Vec<f64> {
        let mut x: Vec<f64> = (0..self.obs_dim)
            .map(|i| obs.get(i).copied().unwrap_or(0.0) as f64)
            .collect();
        for layer in &self.layers {
            let mut y = Vec::with_capacity(layer.weights.len());
            for (row, b) in layer.weights.iter().zip(layer.bias.iter()) {
                let mut s = *b;
                for (w, xi) in row.iter().zip(x.iter()) {
                    s += w * xi;
                }
                y.push(if layer.tanh { s.tanh() } else { s });
            }
            x = y;
        }
        // Policy outputs are deviations from neutral (training convention),
        // scaled by output_scale (e.g. 0.5 rad max excursion).
        x.iter()
            .enumerate()
            .map(|(i, v)| {
                let n = self.neutral.get(i).copied().unwrap_or(0.0);
                n + self.output_scale * v
            })
            .collect()
    }
}

impl Policy for MlpPolicy {
    fn act(&mut self, obs: &[f32]) -> Vec<f64> {
        self.forward(obs)
    }
    fn name(&self) -> &str {
        "mlp"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{JointKind, JointSpec};

    fn spec() -> RobotSpec {
        let j = |name: &str| JointSpec {
            name: name.into(),
            kind: JointKind::Revolute,
            parent: "b".into(),
            child: name.into(),
            axis: [0.0, 1.0, 0.0],
            lower: -1.5,
            upper: 1.5,
            effort_limit: 4.0,
            velocity_limit: 4.0,
        };
        RobotSpec {
            name: "t".into(),
            links: vec![],
            joints: vec![j("hip_l"), j("knee_l"), j("ankle_l")],
            imu: None,
            source: String::new(),
        }
    }

    #[test]
    fn heuristic_responds_to_pitch() {
        let s = spec();
        let mut p = HeuristicBalancePolicy::new(&s);
        // level obs
        let lvl = s.build_observation(
            &[0.0; 3],
            &[0.0; 3],
            [0.0, 0.0, 9.81],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            &[0.0; 3],
            [0.0; 3],
        );
        let cmd = p.act(&lvl);
        assert!(
            cmd.iter().all(|v| v.abs() < 1e-9),
            "level => neutral {cmd:?}"
        );
        // pitched +0.2 rad about Y
        let h = 0.1f64;
        let q = [(h).cos(), 0.0, (h).sin(), 0.0];
        let tilted = s.build_observation(
            &[0.0; 3],
            &[0.0; 3],
            [0.0, 0.0, 9.81],
            [0.0; 3],
            q,
            &[0.0; 3],
            [0.0; 3],
        );
        let cmd = p.act(&tilted);
        // ankle (idx2) gets full drive kp*0.2 = 0.10, hip (idx0) half, knee neutral
        assert!((cmd[2] - 0.10).abs() < 1e-3, "ankle cmd {}", cmd[2]);
        assert!((cmd[0] - 0.05).abs() < 1e-3, "hip cmd {}", cmd[0]);
        assert!(cmd[1].abs() < 1e-9);
    }

    #[test]
    fn mlp_forward_and_dim_check() {
        let s = spec();
        // 1-layer linear identity-ish: obs_dim=25 -> tanh 4 -> linear 3
        // Build a tiny JSON by hand: hidden = tanh(obs[quat_w]) etc. Simpler:
        // a single linear layer summing obs[0] into joint0.
        let obs_dim = s.obs_dim();
        let act_dim = s.act_dim();
        let mut w = vec![vec![0.0; obs_dim]; act_dim];
        w[0][0] = 1.0; // joint0 <- q[hip]
        w[2][s.obs_layout().quat.0] = 2.0; // joint2 <- 2*quat_w
        let json = serde_json::json!({
            "obs_dim": obs_dim, "act_dim": act_dim, "output_scale": 1.0,
            "layers": [{"weights": w, "bias": [0.0,0.0,0.0], "activation": "linear"}]
        })
        .to_string();
        let mut p = MlpPolicy::from_json(&json, obs_dim, act_dim)
            .unwrap()
            .with_neutral(vec![0.1, 0.2, 0.3]);
        let obs = s.build_observation(
            &[0.5, 0.0, 0.0],
            &[0.0; 3],
            [0.0, 0.0, 9.81],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            &[0.0; 3],
            [0.0; 3],
        );
        let out = p.act(&obs);
        assert!((out[0] - 0.6).abs() < 1e-9);
        assert!((out[2] - 2.3).abs() < 1e-9);
        // wrong dims are rejected at load
        assert!(MlpPolicy::from_json(&json, 999, act_dim).is_err());
    }

    #[test]
    fn zero_policy_holds_neutral() {
        let s = spec();
        let mut p = ZeroPolicy::new(&s);
        assert_eq!(p.act(&[]).len(), 3);
        assert!(load_policy(&s, "bogus").is_err());
        assert!(load_policy(&s, "zero").is_ok());
        assert!(load_policy(&s, "heuristic").is_ok());
        // onnx without the feature must fail with an actionable message
        #[cfg(not(feature = "onnx"))]
        match load_policy(&s, "onnx:model.onnx") {
            Err(e) => assert!(e.contains("onnx"), "msg: {e}"),
            Ok(_) => panic!("onnx policy must not load without the feature"),
        }
    }
}
