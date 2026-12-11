//! State estimation: Madgwick AHRS (gyro + accelerometer).
//!
//! Cheap MEMS IMUs drift and are noisy; the policy needs a stable "which way
//! is down" + orientation quaternion every tick. Madgwick's gradient-descent
//! filter fuses gyro integration with accelerometer gravity correction in
//! O(1) per sample and no matrix library -- appropriate for a 50-100 Hz loop
//! on a Jetson-class CPU. `beta` trades gyro trust vs. accel trust
//! (0.1 is the paper's typical value for ~100-200 Hz IMUs).

#[derive(Debug, Clone)]
pub struct Madgwick {
    /// Quaternion wxyz, body -> world.
    q: [f64; 4],
    pub beta: f64,
}

impl Default for Madgwick {
    fn default() -> Self {
        Madgwick {
            q: [1.0, 0.0, 0.0, 0.0],
            beta: 0.1,
        }
    }
}

fn normalize4(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n < 1e-12 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    }
}

impl Madgwick {
    pub fn new(beta: f64) -> Self {
        Madgwick {
            q: [1.0, 0.0, 0.0, 0.0],
            beta,
        }
    }

    pub fn with_quat(quat_wxyz: [f64; 4], beta: f64) -> Self {
        Madgwick {
            q: normalize4(quat_wxyz),
            beta,
        }
    }

    pub fn quaternion(&self) -> [f64; 4] {
        self.q
    }

    pub fn reset(&mut self) {
        self.q = [1.0, 0.0, 0.0, 0.0];
    }

    /// Static initialization from one accelerometer sample (robot held
    /// still at boot, the normal bring-up posture): solve pitch/roll from
    /// the gravity direction, yaw = 0. Without this a level-default filter
    /// takes seconds to converge while an unbalanced robot falls in
    /// fractions of a second. Calling again re-initializes.
    pub fn init_from_gravity(&mut self, accel: [f64; 3]) {
        let n = (accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]).sqrt();
        if n < 1e-6 {
            return;
        }
        let (ax, ay, az) = (accel[0] / n, accel[1] / n, accel[2] / n);
        let pitch = (-ax).atan2((ay * ay + az * az).sqrt());
        let roll = ay.atan2(az);
        // q = q_pitch(Y) (x) q_roll(X), Hamilton wxyz.
        let (cp, sp) = ((pitch / 2.0).cos(), (pitch / 2.0).sin());
        let (cr, sr) = ((roll / 2.0).cos(), (roll / 2.0).sin());
        let qp = [cp, 0.0, sp, 0.0];
        let qr = [cr, sr, 0.0, 0.0];
        self.q = normalize4([
            qp[0] * qr[0] - qp[1] * qr[1] - qp[2] * qr[2] - qp[3] * qr[3],
            qp[0] * qr[1] + qp[1] * qr[0] + qp[2] * qr[3] - qp[3] * qr[2],
            qp[0] * qr[2] - qp[1] * qr[3] + qp[2] * qr[0] + qp[3] * qr[1],
            qp[0] * qr[3] + qp[1] * qr[2] - qp[2] * qr[1] + qp[3] * qr[0],
        ]);
    }

    /// One filter step. `gyro` rad/s (body), `accel` m/s^2 (body, gravity
    /// reaction: a level stationary IMU reads ~[0,0,+9.81]), `dt` seconds.
    /// A zero/tiny accel sample (free-fall glitch) falls back to gyro-only.
    pub fn update(&mut self, gyro: [f64; 3], accel: [f64; 3], dt: f64) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        let (gx, gy, gz) = (gyro[0], gyro[1], gyro[2]);
        let (w, x, y, z) = (self.q[0], self.q[1], self.q[2], self.q[3]);

        // Quaternion derivative from gyro.
        let mut qd = [
            0.5 * (-x * gx - y * gy - z * gz),
            0.5 * (w * gx + y * gz - z * gy),
            0.5 * (w * gy - x * gz + z * gx),
            0.5 * (w * gz + x * gy - y * gx),
        ];

        let an = (accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]).sqrt();
        if an > 1e-6 && self.beta > 0.0 {
            let (ax, ay, az) = (accel[0] / an, accel[1] / an, accel[2] / an);
            // Standard Madgwick gradient: predicted body gravity
            // g(q) = [2(xz-wy), 2(wx+yz), w^2-x^2-y^2+z^2], error f = g - a_meas,
            // correction = J^T f normalized, J = dg/dq:
            let g0 = 2.0 * (x * z - w * y);
            let g1 = 2.0 * (w * x + y * z);
            let g2 = w * w - x * x - y * y + z * z;
            let f1 = g0 - ax;
            let f2 = g1 - ay;
            let f3 = g2 - az;
            // J = dg/d(w,x,y,z), rows for (g0,g1,g2):
            //   g0=2(xz-wy):        [-2y,  2z, -2w,  2x]
            //   g1=2(wx+yz):        [ 2x,  2w,  2z,  2y]
            //   g2=w2-x2-y2+z2:     [ 2w, -2x, -2y,  2z]
            let mut s = [
                -2.0 * y * f1 + 2.0 * x * f2 + 2.0 * w * f3, // d/dw
                2.0 * z * f1 + 2.0 * w * f2 - 2.0 * x * f3,  // d/dx
                -2.0 * w * f1 + 2.0 * z * f2 - 2.0 * y * f3, // d/dy
                2.0 * x * f1 + 2.0 * y * f2 + 2.0 * z * f3,  // d/dz
            ];
            let sn = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + s[3] * s[3]).sqrt();
            if sn > 1e-12 {
                for v in s.iter_mut() {
                    *v /= sn;
                }
                for i in 0..4 {
                    qd[i] -= self.beta * s[i];
                }
            }
        }

        let mut q = self.q;
        for i in 0..4 {
            q[i] += qd[i] * dt;
        }
        self.q = normalize4(q);
    }

    /// Gravity direction in body frame implied by the current estimate
    /// (unit vector pointing world-up expressed in body coordinates).
    pub fn gravity_body(&self) -> [f64; 3] {
        let (w, x, y, z) = (self.q[0], self.q[1], self.q[2], self.q[3]);
        [
            2.0 * (x * z - w * y),
            2.0 * (w * x + y * z),
            w * w - x * x - y * y + z * z,
        ]
    }

    pub fn pitch(&self) -> f64 {
        crate::spec::pitch_from_quat(self.q)
    }

    pub fn roll(&self) -> f64 {
        crate::spec::roll_from_quat(self.q)
    }

    pub fn tilt(&self) -> f64 {
        crate::spec::tilt_from_quat(self.q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: f64 = 9.81;

    #[test]
    fn stationary_level_stays_identity() {
        let mut m = Madgwick::default();
        for _ in 0..500 {
            m.update([0.0, 0.0, 0.0], [0.0, 0.0, G], 0.01);
        }
        assert!(m.tilt() < 1e-3, "tilt {}", m.tilt());
        assert!(m.pitch().abs() < 1e-3);
    }

    #[test]
    fn converges_to_static_tilt() {
        // Body pitched +30deg about Y: gravity in body frame is
        // R_y(-30deg) applied to world-up reaction [0,0,g]... measured accel
        // = rotate world [0,0,g] into body = [-g sin30, 0, g cos30] with the
        // wxyz body->world convention used here (verified by tilt recovery).
        // We assert on recovered tilt magnitude rather than sign conventions
        // beyond pitch sign consistency with gravity_body().
        let theta = 30f64.to_radians();
        let accel = [-G * theta.sin(), 0.0, G * theta.cos()];
        let mut m = Madgwick::new(0.5);
        for _ in 0..2000 {
            m.update([0.0, 0.0, 0.0], accel, 0.005);
        }
        assert!(
            (m.tilt() - theta).abs() < 0.02,
            "tilt {} vs {}",
            m.tilt(),
            theta
        );
    }

    #[test]
    fn gyro_integration_rotates_about_y() {
        // Rotate +0.5 rad/s about Y for 1 s, no accel correction (beta=0):
        // pitch should approach +0.5 rad.
        let mut m = Madgwick::new(0.0);
        for _ in 0..1000 {
            m.update([0.0, 0.5, 0.0], [0.0, 0.0, G], 0.001);
        }
        assert!((m.pitch() - 0.5).abs() < 0.02, "pitch {} vs 0.5", m.pitch());
    }

    #[test]
    fn zero_accel_does_not_nan() {
        let mut m = Madgwick::default();
        for _ in 0..100 {
            m.update([0.1, 0.0, 0.0], [0.0, 0.0, 0.0], 0.01);
        }
        assert!(m.quaternion().iter().all(|v| v.is_finite()));
        let n: f64 = m.quaternion().iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((n - 1.0).abs() < 1e-9);
    }

    #[test]
    fn init_from_gravity_recovers_pitch_and_roll() {
        // pitched +30deg about Y
        let th = 30f64.to_radians();
        let mut m = Madgwick::default();
        m.init_from_gravity([-G * th.sin(), 0.0, G * th.cos()]);
        assert!((m.pitch() - th).abs() < 1e-9, "pitch {}", m.pitch());
        assert!((m.tilt() - th).abs() < 1e-9);
        // rolled +20deg about X: accel = [0, g sin20, g cos20] in body here
        let ph = 20f64.to_radians();
        let mut m2 = Madgwick::default();
        m2.init_from_gravity([0.0, G * ph.sin(), G * ph.cos()]);
        assert!((m2.tilt() - ph).abs() < 1e-6, "tilt {}", m2.tilt());
        // combined: gravity_body must reproduce the sample direction
        let mut m3 = Madgwick::default();
        m3.init_from_gravity([1.0, 2.0, 9.0]);
        let g = m3.gravity_body();
        let n = (1.0f64 + 4.0 + 81.0).sqrt();
        assert!(
            (g[0] - 1.0 / n).abs() < 1e-9
                && (g[1] - 2.0 / n).abs() < 1e-9
                && (g[2] - 9.0 / n).abs() < 1e-9
        );
    }

    #[test]
    fn bad_dt_is_ignored() {
        let mut m = Madgwick::default();
        m.update([1.0, 1.0, 1.0], [0.0, 0.0, G], 0.0);
        m.update([1.0, 1.0, 1.0], [0.0, 0.0, G], f64::NAN);
        assert_eq!(m.quaternion(), [1.0, 0.0, 0.0, 0.0]);
    }
}
