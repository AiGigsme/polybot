//! In-memory mock HAL: programmable sensor frames + command recording.
//! This is what the control loop, watchdog and estimator tests run against,
//! and what you use for bring-up before any motor is wired up.

use crate::hal::{Hal, HalError, HalResult, JointCommand, SensorFrame};

pub struct MockHal {
    nj: usize,
    /// Frame returned by the next `read()` calls (tests mutate this).
    pub frame: SensorFrame,
    /// Every command ever written, in order.
    pub written: Vec<Vec<f64>>,
    /// When true, `read()` fails (comms-loss testing).
    pub fail_reads: bool,
}

impl MockHal {
    pub fn new(nj: usize) -> Self {
        MockHal {
            nj,
            frame: SensorFrame::new(0.0, nj),
            written: Vec::new(),
            fail_reads: false,
        }
    }
}

impl Hal for MockHal {
    fn read(&mut self) -> HalResult<SensorFrame> {
        if self.fail_reads {
            return Err(HalError::Transport("mock: injected read failure".into()));
        }
        Ok(self.frame.clone())
    }

    fn write(&mut self, cmd: &JointCommand) -> HalResult<()> {
        if cmd.position.len() != self.nj {
            return Err(HalError::Transport(format!(
                "mock: command has {} joints, expected {}",
                cmd.position.len(),
                self.nj
            )));
        }
        self.written.push(cmd.position.clone());
        Ok(())
    }

    fn joint_count(&self) -> usize {
        self.nj
    }

    fn name(&self) -> &str {
        "mock"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_records_and_can_fail() {
        let mut m = MockHal::new(2);
        m.frame.q = vec![0.1, -0.2];
        let f = m.read().unwrap();
        assert_eq!(f.q, vec![0.1, -0.2]);
        m.write(&JointCommand {
            position: vec![0.0, 0.0],
        })
        .unwrap();
        assert_eq!(m.written.len(), 1);
        assert!(m
            .write(&JointCommand {
                position: vec![0.0]
            })
            .is_err());
        m.fail_reads = true;
        assert!(m.read().is_err());
    }
}
