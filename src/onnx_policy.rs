//! ONNX Runtime policy (feature `onnx`).
//!
//! This is the Jetson deployment path: a policy trained in Isaac Lab /
//! MuJoCo, exported to ONNX, runs here at control rate. Locomotion policies
//! are small MLPs (<1 ms inference on an Orin Nano even on CPU; TensorRT/CUDA
//! execution providers can be enabled in the session builder below -- see
//! BLUEPRINT "Layer 4" -- leaving GPU headroom for vision/LLM workloads).
//!
//! Without the feature, the identical network runs through the pure-Rust
//! [`crate::policy::MlpPolicy`] from its JSON export, which is how the
//! laptop/CI path (and every test in this repo) exercises the same math.

#[cfg(feature = "onnx")]
use crate::policy::Policy;

#[cfg(feature = "onnx")]
pub struct OnnxPolicy {
    session: ort::session::Session,
    obs_dim: usize,
    act_dim: usize,
    // Actions out of the network are deviations from neutral, matching the
    // MlpPolicy convention; the training export must use the same contract.
    neutral: Vec<f64>,
    output_scale: f64,
}

#[cfg(feature = "onnx")]
type R<T> = Result<T, String>;

/// ort 2.x allows exactly one `Environment` per process; share it.
#[cfg(feature = "onnx")]
fn shared_env() -> R<&'static ort::environment::Environment> {
    static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();
    Ok(ENV.get_or_init(|| {
        ort::environment::init()
            .with_name("polybot")
            .with_telemetry(false)
            .build()
            .expect("polybot: failed to create the single ONNX Runtime environment")
    }))
}

#[cfg(feature = "onnx")]
impl OnnxPolicy {
    pub fn load(path: &str, obs_dim: usize, act_dim: usize) -> R<Self> {
        Self::load_with_neutral(path, obs_dim, act_dim, vec![0.0; act_dim], 1.0)
    }

    pub fn load_with_neutral(
        path: &str,
        obs_dim: usize,
        act_dim: usize,
        neutral: Vec<f64>,
        output_scale: f64,
    ) -> R<Self> {
        // Jetson note: to use TensorRT/CUDA, add before commit_from_file:
        //   .with_execution_providers([
        //       ort::execution_providers::TensorRT::default().build(),
        //       ort::execution_providers::CUDA::default().build(),
        //   ])
        // CPUExecutionProvider (the default) is already far faster than a
        // 50-100 Hz control budget for locomotion-sized networks.
        let env = shared_env()?;
        let session = ort::session::Session::builder(env)
            .map_err(|e| format!("ONNX session builder: {e}"))?
            .commit_from_file(path)
            .map_err(|e| format!("load ONNX policy {path}: {e}"))?;
        Ok(OnnxPolicy {
            session,
            obs_dim,
            act_dim,
            neutral,
            output_scale,
        })
    }
}

#[cfg(feature = "onnx")]
impl Policy for OnnxPolicy {
    fn act(&mut self, obs: &[f32]) -> Vec<f64> {
        let mut input = vec![0f32; self.obs_dim];
        for (i, v) in obs.iter().take(self.obs_dim).enumerate() {
            input[i] = *v;
        }
        let tensor =
            match ort::value::TensorRef::from_array_view(([1usize, self.obs_dim], &input[..])) {
                Ok(t) => t,
                Err(_) => return self.neutral.clone(),
            };
        let outputs = match self.session.run(ort::inputs![tensor]) {
            Ok(o) => o,
            Err(_) => return self.neutral.clone(),
        };
        let arr = match outputs[0].try_extract_array::<f32>() {
            Ok(a) => a,
            Err(_) => return self.neutral.clone(),
        };
        let flat: Vec<f32> = arr.iter().copied().collect();
        (0..self.act_dim)
            .map(|i| {
                let n = self.neutral.get(i).copied().unwrap_or(0.0);
                n + self.output_scale * flat.get(i).copied().unwrap_or(0.0) as f64
            })
            .collect()
    }

    fn name(&self) -> &str {
        "onnx"
    }
}

// The module is compiled (empty) without the feature so `crate::onnx_policy`
// paths in load_policy stay uniform; the cfg arms there handle selection.
#[cfg(not(feature = "onnx"))]
pub(crate) fn _feature_note() {}
