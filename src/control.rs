//! Layer 4: the deterministic real-time control loop.
//!
//! One tick is pure and clock-free ([`ControlLoop::step`] takes `now_s`):
//! read sensors -> estimator -> observation -> policy -> watchdog ->
//! write actuators. Timing policy lives outside the tick:
//! * [`ControlLoop::run_steps`] -- fixed-dt stepping for sim/tests (the
//!   same code path, just no wall clock), and
//! * [`ControlLoop::run_realtime`] -- deadline scheduling
//!   (`next_deadline += period`, sleep until) so jitter does not accumulate
//!   the way `sleep(period + work)` would. Overruns are counted, not hidden.
//!
//! On a Jetson, run this thread at `SCHED_FIFO` priority (see BLUEPRINT
//! "bring-up"); Rust's lack of GC pauses is necessary but not sufficient --
//! the deadline scheduler + overrun accounting here is the other half.

use crate::estimator::Madgwick;
use crate::hal::{Hal, JointCommand};
use crate::policy::Policy;
use crate::spec::RobotSpec;
use crate::telemetry::TelemetrySink;
use crate::watchdog::Watchdog;

#[derive(Debug, Clone)]
pub struct ControlConfig {
    pub rate_hz: f64,
    /// Operator velocity command fed to the policy as obs cmd block.
    pub command: [f64; 3],
}

impl Default for ControlConfig {
    fn default() -> Self {
        ControlConfig {
            rate_hz: 50.0,
            command: [0.0, 0.0, 0.0],
        }
    }
}

impl ControlConfig {
    pub fn dt(&self) -> f64 {
        1.0 / self.rate_hz.max(1.0)
    }
}

#[derive(Debug, Clone, Default)]
pub struct LoopStats {
    pub ticks: u64,
    pub trips: u64,
    pub overruns: u64,
    pub max_infer_ms: f64,
    pub infer_ms_total: f64,
    pub max_abs_pitch: f64,
}

impl LoopStats {
    pub fn mean_infer_ms(&self) -> f64 {
        if self.ticks > 0 {
            self.infer_ms_total / self.ticks as f64
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone)]
pub struct TickReport {
    pub t_s: f64,
    pub pitch_rad: f64,
    pub tilt_rad: f64,
    pub cmd: Vec<f64>,
    pub tripped: Option<String>,
}

pub struct ControlLoop<H: Hal> {
    pub hal: H,
    pub spec: RobotSpec,
    pub cfg: ControlConfig,
    estimator: Madgwick,
    pub watchdog: Watchdog,
    policy: Box<dyn Policy>,
    telemetry: Option<Box<dyn TelemetrySink>>,
    prev_action: Vec<f64>,
    last_sensor_t: f64,
    have_sensor: bool,
    pub stats: LoopStats,
}

impl<H: Hal> ControlLoop<H> {
    pub fn new(
        hal: H,
        spec: RobotSpec,
        cfg: ControlConfig,
        watchdog: Watchdog,
        policy: Box<dyn Policy>,
    ) -> Self {
        let prev = spec.neutral_positions();
        ControlLoop {
            hal,
            spec,
            cfg,
            estimator: Madgwick::default(),
            watchdog,
            policy,
            telemetry: None,
            prev_action: prev,
            last_sensor_t: 0.0,
            have_sensor: false,
            stats: LoopStats::default(),
        }
    }

    pub fn with_telemetry(mut self, sink: Box<dyn TelemetrySink>) -> Self {
        self.telemetry = Some(sink);
        self
    }

    pub fn estimator(&self) -> &Madgwick {
        &self.estimator
    }

    /// Execute one tick at logical time `now_s`. Returns the tick report
    /// (trip included as data -- callers decide whether to stop; the
    /// watchdog has already substituted the safe hold command).
    pub fn step(&mut self, now_s: f64) -> Result<TickReport, String> {
        let frame = self.hal.read().map_err(|e| e.to_string())?;
        let dt = if self.have_sensor {
            (frame.t_s - self.last_sensor_t).max(1e-6)
        } else {
            self.cfg.dt()
        };
        let sensor_age = if self.have_sensor {
            (now_s - self.last_sensor_t).max(0.0)
        } else {
            0.0
        };
        self.last_sensor_t = frame.t_s;
        let first_frame = !self.have_sensor;
        self.have_sensor = true;
        if first_frame {
            // Boot posture initialization: robot is (near-)static and
            // possibly already tilted -- seed pitch/roll from gravity now,
            // not seconds later (see estimator::init_from_gravity).
            self.estimator.init_from_gravity(frame.accel);
        }

        self.estimator.update(frame.gyro, frame.accel, dt);
        let quat = self.estimator.quaternion();
        let pitch = self.estimator.pitch();
        let tilt = self.estimator.tilt();

        let obs = self.spec.build_observation(
            &frame.q,
            &frame.qd,
            frame.accel,
            frame.gyro,
            quat,
            &self.prev_action,
            self.cfg.command,
        );

        let t0 = std::time::Instant::now();
        let raw_cmd = self.policy.act(&obs);
        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let was_tripped = self.watchdog.is_tripped();
        let cmd = self.watchdog.sanitize(
            &raw_cmd,
            &self.spec,
            &frame.q,
            &frame.qd,
            &frame.temps_c,
            tilt,
            sensor_age,
        );
        let tripped_now = self.watchdog.is_tripped() && !was_tripped;
        if tripped_now {
            self.stats.trips += 1;
        }

        self.hal
            .write(&JointCommand {
                position: cmd.clone(),
            })
            .map_err(|e| e.to_string())?;
        self.prev_action = cmd.clone();

        self.stats.ticks += 1;
        self.stats.infer_ms_total += infer_ms;
        if infer_ms > self.stats.max_infer_ms {
            self.stats.max_infer_ms = infer_ms;
        }
        if pitch.abs() > self.stats.max_abs_pitch {
            self.stats.max_abs_pitch = pitch.abs();
        }

        let trip_msg = self.watchdog.tripped().map(|t| t.to_string());
        if let Some(sink) = self.telemetry.as_mut() {
            sink.record(&serde_json::json!({
                "t": now_s,
                "pitch": pitch,
                "tilt": tilt,
                "q": frame.q,
                "qd": frame.qd,
                "cmd": cmd,
                "infer_ms": infer_ms,
                "trip": trip_msg,
                "battery_v": frame.battery_v,
            }));
        }
        Ok(TickReport {
            t_s: now_s,
            pitch_rad: pitch,
            tilt_rad: tilt,
            cmd,
            tripped: trip_msg,
        })
    }

    /// Run `steps` ticks at the configured fixed dt (sim/tests/headless).
    /// Stops early once the watchdog has tripped and `stop_on_trip`.
    pub fn run_steps(
        &mut self,
        steps: usize,
        stop_on_trip: bool,
    ) -> Result<Vec<TickReport>, String> {
        let mut reports = Vec::with_capacity(steps);
        let dt = self.cfg.dt();
        for i in 0..steps {
            let r = self.step(i as f64 * dt)?;
            let tripped = r.tripped.is_some();
            reports.push(r);
            if tripped && stop_on_trip {
                break;
            }
        }
        Ok(reports)
    }

    /// Deadline-scheduled realtime run (hardware). Runs until `max_steps`
    /// ticks or the watchdog trips. A tick later than its deadline counts
    /// as an overrun and the schedule re-bases instead of spiralling.
    pub fn run_realtime(&mut self, max_steps: usize) -> Result<(), String> {
        let period = std::time::Duration::from_secs_f64(self.cfg.dt());
        let mut deadline = std::time::Instant::now() + period;
        for _ in 0..max_steps {
            let now = std::time::Instant::now();
            if now < deadline {
                std::thread::sleep(deadline - now);
            } else if now > deadline + period {
                self.stats.overruns += 1;
                deadline = now;
            }
            let t = self.stats.ticks as f64 * self.cfg.dt();
            let r = self.step(t)?;
            deadline += period;
            if r.tripped.is_some() {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::mock::MockHal;
    use crate::drivers::sim::SimHal;
    use crate::policy::load_policy;
    use crate::urdf::load_robot;
    use crate::watchdog::SafetyConfig;

    fn biped() -> RobotSpec {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/robots/biped_duck.urdf");
        load_robot(p).unwrap()
    }

    #[test]
    fn heuristic_stands_up_in_sim() {
        let spec = biped();
        let hal = SimHal::new(&spec, 50.0, 0.15);
        let policy = load_policy(&spec, "heuristic").unwrap();
        let mut lp = ControlLoop::new(
            hal,
            spec,
            ControlConfig::default(),
            Watchdog::new(SafetyConfig::default()),
            policy,
        );
        let reports = lp.run_steps(500, true).unwrap(); // 10 s
        assert_eq!(reports.len(), 500, "must not trip");
        assert!(lp.watchdog.tripped().is_none());
        let last = reports.last().unwrap();
        assert!(
            last.pitch_rad.abs() < 0.06,
            "final pitch {}",
            last.pitch_rad
        );
        assert!(
            lp.stats.max_abs_pitch < 0.35,
            "max pitch {}",
            lp.stats.max_abs_pitch
        );
    }

    #[test]
    fn zero_policy_falls_and_watchdog_trips() {
        let spec = biped();
        let hal = SimHal::new(&spec, 50.0, 0.15);
        let policy = load_policy(&spec, "zero").unwrap();
        let mut lp = ControlLoop::new(
            hal,
            spec,
            ControlConfig::default(),
            Watchdog::new(SafetyConfig::default()),
            policy,
        );
        let reports = lp.run_steps(500, true).unwrap();
        assert!(
            reports.len() < 500,
            "should trip early, ran {}",
            reports.len()
        );
        let trip = lp.watchdog.tripped().expect("watchdog latched");
        assert!(trip.to_string().contains("tilt"), "trip reason: {trip}");
        assert_eq!(lp.stats.trips, 1);
    }

    #[test]
    fn mock_hal_end_to_end_and_telemetry() {
        use crate::telemetry::VecSink;
        let spec = biped();
        let mut mock = MockHal::new(spec.joint_count());
        mock.frame.q = spec.neutral_positions();
        let policy = load_policy(&spec, "heuristic").unwrap();
        let mut lp = ControlLoop::new(
            mock,
            spec,
            ControlConfig::default(),
            Watchdog::new(SafetyConfig::default()),
            policy,
        )
        .with_telemetry(Box::new(VecSink::default()));
        let reports = lp.run_steps(10, true).unwrap();
        assert_eq!(reports.len(), 10);
        assert_eq!(lp.hal.written.len(), 10);
        assert!(lp.hal.written.iter().all(|c| c.len() == 6));
    }

    #[test]
    fn estimator_initializes_from_first_frames_in_sim() {
        // From a tilted start, the estimator must not read "level" forever:
        // after 1 s of static-ish tilted accel its pitch is in the right ballpark.
        let spec = biped();
        let hal = SimHal::new(&spec, 50.0, 0.3);
        let policy = load_policy(&spec, "heuristic").unwrap();
        let mut lp = ControlLoop::new(
            hal,
            spec,
            ControlConfig::default(),
            Watchdog::new(SafetyConfig::default()),
            policy,
        );
        lp.run_steps(50, true).unwrap();
        let est_pitch = lp.estimator().pitch();
        let true_pitch = lp.hal.truth_pitch();
        assert!(
            (est_pitch - true_pitch).abs() < 0.15,
            "est {est_pitch} vs true {true_pitch}"
        );
    }
}
