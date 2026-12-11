//! Imitation learning for training mode: record what a human (or the
//! expert) did — (features → action) per tick — then replay it with a
//! k-nearest-neighbour policy. Deliberately the simplest thing that can
//! honestly be called "it learns the movement": no gradient training, no
//! framework, fully inspectable dataset JSON on disk. A trained MLP
//! policy ([`crate::policy::MlpPolicy`]) is the upgrade path once demos
//! accumulate: same features/actions, better generalization.

use crate::planner::role_indices;
use crate::policy::Policy;
use crate::spec::RobotSpec;
use crate::world::{EX_BASE_DX, EX_CARRYING, EX_GRIP_CLOSED, EX_TOOL_DX, EX_TOOL_DY, EX_VISIBLE};
use serde::{Deserialize, Serialize};

/// Per-feature distance scales for kNN (roughly: 0.3 m of tool error
/// matters as much as 0.5 rad of shoulder error, etc.).
pub const FEATURE_SCALES: [f64; 9] = [0.3, 0.3, 0.5, 1.0, 1.0, 1.0, 0.5, 0.5, 0.04];

/// Features the imitation policy sees: vision extras + arm joint state.
/// (Wheels and base velocity are consequences of the recorded actions,
/// not causes a demonstrator reacts to.)
pub fn extract_features(obs: &[f32], spec: &RobotSpec) -> Vec<f64> {
    let (wheels, shoulder, elbow, gripper) =
        role_indices(spec).expect("mobile_manipulator-like spec");
    let _ = wheels;
    let b = spec.obs_dim();
    let g = |i: usize| obs.get(i).copied().unwrap_or(0.0) as f64;
    vec![
        g(b + EX_TOOL_DX),
        g(b + EX_TOOL_DY),
        g(b + EX_BASE_DX),
        g(b + EX_CARRYING),
        g(b + EX_GRIP_CLOSED),
        g(b + EX_VISIBLE),
        g(shoulder),
        g(elbow),
        g(gripper),
    ]
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Dataset {
    pub features: Vec<Vec<f64>>,
    pub actions: Vec<Vec<f64>>,
}

impl Dataset {
    pub fn new() -> Self {
        Dataset {
            features: Vec::new(),
            actions: Vec::new(),
        }
    }
    pub fn push(&mut self, features: Vec<f64>, action: Vec<f64>) {
        debug_assert_eq!(features.len(), FEATURE_SCALES.len());
        self.features.push(features);
        self.actions.push(action);
    }
    pub fn len(&self) -> usize {
        self.features.len()
    }
    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }
    pub fn save_json(&self, path: &str) -> Result<(), String> {
        let s = serde_json::to_string(self).map_err(|e| format!("serialize dataset: {e}"))?;
        std::fs::write(path, s).map_err(|e| format!("write dataset {path}: {e}"))
    }
    pub fn load_json(path: &str) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("read dataset {path}: {e}"))?;
        let ds: Dataset =
            serde_json::from_str(&s).map_err(|e| format!("parse dataset {path}: {e}"))?;
        if ds.features.len() != ds.actions.len() {
            return Err(format!(
                "dataset corrupted: {} features vs {} actions",
                ds.features.len(),
                ds.actions.len()
            ));
        }
        Ok(ds)
    }
    /// Collapse consecutive near-identical feature runs, keeping the LAST
    /// action of each run. Recordings contain plateaus where the features
    /// barely change while the demonstrator's phase advances (e.g. holding
    /// still during gripper-close, then lifting): without this, the many
    /// "hold" samples outvote the single "lift" sample at identical
    /// features and the learned policy freezes. Last-wins keeps the action
    /// that eventually fires at that state.
    pub fn deduplicated(&self) -> Dataset {
        fn scaled_dist(a: &[f64], b: &[f64]) -> f64 {
            a.iter()
                .zip(b.iter())
                .zip(FEATURE_SCALES.iter())
                .map(|((x, y), s)| ((x - y) / s).powi(2))
                .sum::<f64>()
                .sqrt()
        }
        let mut out = Dataset::new();
        for (f, a) in self.features.iter().zip(self.actions.iter()) {
            if let Some(last_f) = out.features.last() {
                if scaled_dist(last_f, f) < 0.02 {
                    if let Some(last_a) = out.actions.last_mut() {
                        *last_a = a.clone();
                    }
                    continue;
                }
            }
            out.push(f.clone(), a.clone());
        }
        out
    }

    fn distances(&self, f: &[f64]) -> Vec<(f64, usize)> {
        let mut d: Vec<(f64, usize)> = self
            .features
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let dist = s
                    .iter()
                    .zip(f.iter())
                    .zip(FEATURE_SCALES.iter())
                    .map(|((a, b), sc)| ((a - b) / sc).powi(2))
                    .sum::<f64>()
                    .sqrt();
                (dist, i)
            })
            .collect();
        d.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
        d
    }
}

/// kNN imitation policy: weighted average of the k nearest recorded actions.
/// Wheel dims in the dataset are per-tick deltas (see `world` recorder);
/// they are added back onto the current wheel angles here. All other dims
/// are absolute pose targets, reproduced as recorded.
pub struct KnnPolicy {
    dataset: Dataset,
    k: usize,
    n_act: usize,
    prev_off: usize,
    wheels: [usize; 2],
    spec: RobotSpec,
}

impl KnnPolicy {
    pub fn new(dataset: Dataset, spec: &RobotSpec, k: usize) -> Self {
        let wheels = role_indices(spec)
            .map(|(w, _, _, _)| w)
            .unwrap_or([usize::MAX, usize::MAX]);
        KnnPolicy {
            prev_off: spec.obs_layout().prev_action.0,
            wheels,
            dataset: dataset.deduplicated(),
            k: k.max(1),
            n_act: spec.act_dim(),
            spec: spec.clone(),
        }
    }
    pub fn dataset_len(&self) -> usize {
        self.dataset.len()
    }
}

impl Policy for KnnPolicy {
    fn act(&mut self, obs: &[f32]) -> Vec<f64> {
        if self.dataset.is_empty() {
            // Nothing learned yet: hold the previous action blocks.
            return (0..self.n_act)
                .map(|i| obs.get(self.prev_off + i).copied().unwrap_or(0.0) as f64)
                .collect();
        }
        let f = extract_features(obs, &self.spec);
        let nearest = self.dataset.distances(&f);
        let mut cmd = vec![0.0f64; self.n_act];
        let mut wsum = 0.0;
        for (d, idx) in nearest.iter().take(self.k) {
            let w = 1.0 / (d + 0.05);
            wsum += w;
            for (j, v) in self.dataset.actions[*idx]
                .iter()
                .enumerate()
                .take(self.n_act)
            {
                cmd[j] += w * v;
            }
        }
        for v in cmd.iter_mut() {
            *v /= wsum;
        }
        // Wheel dims were recorded as deltas: re-anchor on current angles.
        for w in self.wheels {
            if w < cmd.len() {
                let q_now = obs.get(w).copied().unwrap_or(0.0) as f64;
                cmd[w] += q_now;
            }
        }
        cmd
    }
    fn name(&self) -> &str {
        "learned-knn"
    }
    fn phase(&self) -> &str {
        "learned movement"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> RobotSpec {
        crate::urdf::load_robot(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/robots/mobile_manipulator.urdf"
        ))
        .unwrap()
    }

    #[test]
    fn knn_replays_nearest_action() {
        let s = spec();
        let mut ds = Dataset::new();
        let mut f1 = vec![0.0; 9];
        f1[0] = 1.0; // tool far from target in x
        ds.push(f1.clone(), vec![0.1, 0.1, 0.9, -1.5, 0.04]);
        let mut f2 = vec![0.0; 9];
        f2[0] = 0.01; // tool at target
        ds.push(f2, vec![0.0, 0.0, 0.3, -0.4, 0.0]);
        let mut p = KnnPolicy::new(ds, &s, 1);
        // obs with extras: tool_dx ~0.01 (near f2)
        let mut obs = vec![0f32; s.obs_dim() + 7];
        obs[s.obs_dim() + EX_TOOL_DX] = 0.02;
        let cmd = p.act(&obs);
        assert!(
            (cmd[4] - 0.0).abs() < 1e-9,
            "should replay f2 gripper action: {cmd:?}"
        );
        assert!((cmd[2] - 0.3).abs() < 1e-6);
    }

    #[test]
    fn dedup_plateau_keeps_last_action() {
        // Plateau: identical features, hold/hold/lift actions. The learned
        // policy must predict "lift", not the majority "hold".
        let s = spec();
        let mut ds = Dataset::new();
        let f = vec![0.0; 9];
        ds.push(f.clone(), vec![0.0, 0.0, 0.23, -1.55, 0.0]);
        ds.push(f.clone(), vec![0.0, 0.0, 0.23, -1.55, 0.0]);
        ds.push(f.clone(), vec![0.0, 0.0, 1.01, -1.92, 0.0]); // lift fires
        let mut p = KnnPolicy::new(ds.clone(), &s, 1);
        let obs = vec![0f32; s.obs_dim() + 7];
        let cmd = p.act(&obs);
        assert!(
            (cmd[2] - 1.01).abs() < 1e-9,
            "lift action should win after dedup: {cmd:?}"
        );
        assert_eq!(p.dataset_len(), 1, "plateau collapsed to one sample");
        // a genuinely different feature is kept separate
        let mut f2 = f.clone();
        f2[2] = 1.0;
        ds.push(f2, vec![0.0, 0.0, 0.5, -1.0, 0.04]);
        assert_eq!(ds.clone().deduplicated().len(), 2);
    }

    #[test]
    fn dataset_json_round_trip_and_corruption() {
        let mut ds = Dataset::new();
        ds.push(vec![0.0; 9], vec![1.0, 2.0]);
        let dir = std::env::temp_dir();
        let path = dir.join("polybot_ds_test.json");
        ds.save_json(path.to_str().unwrap()).unwrap();
        let back = Dataset::load_json(path.to_str().unwrap()).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back.actions[0], vec![1.0, 2.0]);
        let bad = dir.join("polybot_ds_bad.json");
        std::fs::write(&bad, r#"{"features":[[0.0]],"actions":[]}"#).unwrap();
        assert!(Dataset::load_json(bad.to_str().unwrap()).is_err());
    }

    #[test]
    fn mobile_manipulator_spec_dims() {
        let s = spec();
        assert_eq!(s.joint_count(), 5); // wheels + shoulder + elbow + gripper (fixed excluded)
        assert_eq!(s.obs_dim(), 4 * 5 + 13);
        let errors: Vec<_> = s.validate().into_iter().filter(|i| i.is_error).collect();
        assert!(errors.is_empty(), "{errors:?}");
    }
}
