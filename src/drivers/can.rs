//! CAN transport encoders for brushless drives (ODrive command set).
//!
//! Pure encoders (tested byte-for-byte on every platform). The SocketCAN
//! transport is behind the `can` feature and Linux-only: it is written for
//! the Jetson (`can0`, 500 kbit/s-1 Mbit/s). It is cross-compile-checked
//! for `aarch64-unknown-linux-gnu` but bench-verification on a real bus
//! (vcan loopback first) is still pending — see docs/JETSON.md.
//!
//! ODrive CAN protocol (classic CAN, 11-bit ID):
//!   id = (axis_id << 5) | command
//!   0x0C set input position: float32 pos (rad), float32 vel_ff, float32 tq_ff
//!   0x0D set input velocity: float32 vel (rad/s), float32 tq_ff
//!   0x0E set input torque:   float32 torque (N*m)
//! All floats little-endian IEEE-754.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanFrame {
    pub id: u32,
    pub data: Vec<u8>,
}

pub const CMD_SET_POSITION: u32 = 0x0C;
pub const CMD_SET_VELOCITY: u32 = 0x0D;
pub const CMD_SET_TORQUE: u32 = 0x0E;

fn odrive_frame(axis: u8, cmd: u32, floats: &[f32]) -> CanFrame {
    let mut data = Vec::with_capacity(4 * floats.len());
    for f in floats {
        data.extend_from_slice(&f.to_le_bytes());
    }
    CanFrame {
        id: ((axis as u32) << 5) | cmd,
        data,
    }
}

pub fn odrive_position(axis: u8, pos_rad: f32, vel_ff: f32, torque_ff: f32) -> CanFrame {
    odrive_frame(axis, CMD_SET_POSITION, &[pos_rad, vel_ff, torque_ff])
}

pub fn odrive_velocity(axis: u8, vel_rad_s: f32, torque_ff: f32) -> CanFrame {
    odrive_frame(axis, CMD_SET_VELOCITY, &[vel_rad_s, torque_ff])
}

pub fn odrive_torque(axis: u8, torque_nm: f32) -> CanFrame {
    odrive_frame(axis, CMD_SET_TORQUE, &[torque_nm])
}

/// SocketCAN transport (Linux/Jetson only, feature `can`).
/// Cross-compile-checked for `aarch64-unknown-linux-gnu` (see
/// scripts/jetson_setup.sh) but NOT bench-verified on a real bus --
/// verify with a CAN analyser / loopback (vcan) before trusting it
/// near a robot.
#[cfg(all(feature = "can", target_os = "linux"))]
pub struct SocketCanBus {
    socket: socketcan::CanSocket,
}

#[cfg(all(feature = "can", target_os = "linux"))]
impl SocketCanBus {
    pub fn open(interface: &str) -> Result<Self, String> {
        use socketcan::Socket as _;
        let socket = socketcan::CanSocket::open(interface)
            .map_err(|e| format!("open CAN interface {interface}: {e}"))?;
        Ok(SocketCanBus { socket })
    }

    pub fn send(&mut self, frame: &CanFrame) -> Result<(), String> {
        use socketcan::EmbeddedFrame as _;
        use socketcan::Socket as _;
        let std_id = socketcan::StandardId::new(frame.id as u16)
            .ok_or_else(|| format!("CAN id {} is not an 11-bit standard id", frame.id))?;
        let f = socketcan::CanFrame::new(std_id, &frame.data)
            .ok_or_else(|| format!("invalid CAN frame len {}", frame.data.len()))?;
        self.socket
            .write_frame(&f)
            .map_err(|e| format!("CAN write: {e}"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_frame_layout() {
        let f = odrive_position(3, 1.5, 0.25, -0.5);
        assert_eq!(f.id, (3 << 5) | 0x0C);
        assert_eq!(f.data.len(), 12);
        assert_eq!(&f.data[0..4], &1.5f32.to_le_bytes());
        assert_eq!(&f.data[4..8], &0.25f32.to_le_bytes());
        assert_eq!(&f.data[8..12], &(-0.5f32).to_le_bytes());
    }

    #[test]
    fn velocity_and_torque_frames() {
        let v = odrive_velocity(0, -2.0, 0.0);
        assert_eq!(v.id, 0x0D);
        assert_eq!(&v.data[0..4], &(-2.0f32).to_le_bytes());
        let t = odrive_torque(63, 0.75);
        assert_eq!(t.id, (63 << 5) | 0x0E);
        assert_eq!(t.data.len(), 4);
    }
}
