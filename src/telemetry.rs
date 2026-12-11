//! Telemetry: one JSON object per control tick (JSONL flight recorder).
//!
//! The sink trait is the integration seam for heavier middleware: the
//! blueprint's Zenoh publisher implements this same trait (zero-copy pub/sub
//! between the control process, cameras, gamepad and logger), while the
//! shipped [`JsonlSink`] needs nothing but std -- it is what you tail while
//! a robot is standing on a bench.

use std::io::Write;

pub trait TelemetrySink: Send {
    fn record(&mut self, tick: &serde_json::Value);
}

pub struct NullSink;

impl TelemetrySink for NullSink {
    fn record(&mut self, _tick: &serde_json::Value) {}
}

/// In-memory sink for tests/dashboards.
#[derive(Default)]
pub struct VecSink(pub Vec<serde_json::Value>);

impl TelemetrySink for VecSink {
    fn record(&mut self, tick: &serde_json::Value) {
        self.0.push(tick.clone());
    }
}

/// Append-only JSONL file sink (buffered; flush on drop).
pub struct JsonlSink {
    file: std::io::BufWriter<std::fs::File>,
}

impl JsonlSink {
    pub fn create(path: &str) -> Result<Self, String> {
        let file = std::fs::File::create(path)
            .map_err(|e| format!("create telemetry file {path}: {e}"))?;
        Ok(JsonlSink {
            file: std::io::BufWriter::new(file),
        })
    }
}

impl TelemetrySink for JsonlSink {
    fn record(&mut self, tick: &serde_json::Value) {
        let _ = writeln!(self.file, "{tick}");
    }
}

impl Drop for JsonlSink {
    fn drop(&mut self) {
        let _ = self.file.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec_sink_collects() {
        let mut s = VecSink::default();
        s.record(&serde_json::json!({"t": 1}));
        assert_eq!(s.0.len(), 1);
    }
}
