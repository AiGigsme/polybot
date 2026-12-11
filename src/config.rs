//! Platform configuration (JSON): which robot, which policy, which HAL,
//! what rate, what safety limits, what randomization. One file describes a
//! runnable system (see `configs/biped_duck.json`); CLI flags override
//! individual fields for bench work.

use crate::drivers::sim::DomainRandomization;
use crate::watchdog::SafetyConfig;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlatformConfig {
    /// URDF/MJCF path.
    pub robot: String,
    /// zero | heuristic | mlp:<weights.json> | onnx:<model.onnx>
    pub policy: String,
    /// sim | mock | feetech:<serial-port> | can:<interface> (linux+features)
    pub hal: String,
    #[serde(default = "default_rate")]
    pub control_hz: f64,
    #[serde(default)]
    pub command: [f64; 3],
    #[serde(default)]
    pub safety: SafetyConfig,
    #[serde(default)]
    pub randomization: Option<DomainRandomization>,
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Initial pitch in the simulator (rad). Hardware ignores this.
    #[serde(default)]
    pub initial_tilt_rad: f64,
}

fn default_rate() -> f64 {
    50.0
}
fn default_seed() -> u64 {
    1
}

impl PlatformConfig {
    pub fn biped_duck_defaults() -> Self {
        PlatformConfig {
            robot: "robots/biped_duck.urdf".to_string(),
            policy: "heuristic".to_string(),
            hal: "sim".to_string(),
            control_hz: 50.0,
            command: [0.0, 0.0, 0.0],
            safety: SafetyConfig::default(),
            randomization: None,
            seed: 1,
            initial_tilt_rad: 0.15,
        }
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("cannot read config {path}: {e}"))?;
        serde_json::from_str(&text).map_err(|e| format!("config {path}: {e}"))
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.robot.is_empty() {
            return Err("config.robot is empty".into());
        }
        if !(1.0..=1000.0).contains(&self.control_hz) {
            return Err(format!(
                "control_hz {} out of range 1..=1000",
                self.control_hz
            ));
        }
        if self.safety.max_tilt_rad <= 0.0 || self.safety.max_tilt_rad > std::f64::consts::PI {
            return Err(format!(
                "safety.max_tilt_rad {} invalid",
                self.safety.max_tilt_rad
            ));
        }
        if self.safety.max_cmd_step_rad <= 0.0 {
            return Err("safety.max_cmd_step_rad must be > 0".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_validate_and_round_trip() {
        let c = PlatformConfig::biped_duck_defaults();
        c.validate().unwrap();
        let s = serde_json::to_string(&c).unwrap();
        let back: PlatformConfig = serde_json::from_str(&s).unwrap();
        assert_eq!(back.robot, c.robot);
        assert_eq!(back.control_hz, 50.0);
    }

    #[test]
    fn bundled_config_loads() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/configs/biped_duck.json");
        let c = PlatformConfig::load(p).unwrap();
        c.validate().unwrap();
        assert_eq!(c.policy, "heuristic");
    }

    #[test]
    fn bad_config_rejected() {
        let mut c = PlatformConfig::biped_duck_defaults();
        c.control_hz = 0.0;
        assert!(c.validate().is_err());
        c.control_hz = 50.0;
        c.safety.max_tilt_rad = -1.0;
        assert!(c.validate().is_err());
    }
}
