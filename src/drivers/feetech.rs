//! Feetech STS3215 smart-servo wire protocol (Protocol-1.0 style packet),
//! plus Dynamixel Protocol 2.0 framing. Encoders/decoders here are pure
//! functions (tested byte-for-byte); the optional `serial` feature adds the
//! actual UART transport used on hardware.
//!
//! STS3215 packet: `FF FF ID LEN INSTR PARAM... CHK`
//! with `LEN = n_params + 2` (instruction byte + checksum byte -- the
//! canonical ping is `FF FF 01 02 01 FB`), and
//! `CHK = ~(ID + LEN + INSTR + sum(params)) & 0xFF`.
//! Goal-position register is 0x2A (116), 2 bytes little-endian,
//! 0..=4095 counts over 0..360 degrees.

pub const INSTR_PING: u8 = 0x01;
pub const INSTR_READ: u8 = 0x02;
pub const INSTR_WRITE: u8 = 0x03;
pub const INSTR_REG_WRITE: u8 = 0x04;
pub const INSTR_ACTION: u8 = 0x05;
pub const INSTR_SYNC_WRITE: u8 = 0x83;

pub const STS_REG_GOAL_POSITION: u8 = 0x2A;
pub const STS_COUNTS_PER_REV: f64 = 4096.0;

pub fn sts_packet(id: u8, instr: u8, params: &[u8]) -> Vec<u8> {
    let len = (params.len() + 2) as u8; // instr + checksum
    let mut sum = id.wrapping_add(len).wrapping_add(instr);
    for p in params {
        sum = sum.wrapping_add(*p);
    }
    let chk = !sum;
    let mut out = Vec::with_capacity(4 + params.len() + 1);
    out.push(0xFF);
    out.push(0xFF);
    out.push(id);
    out.push(len);
    out.push(instr);
    out.extend_from_slice(params);
    out.push(chk);
    out
}

/// Write goal position (raw counts) to one servo.
pub fn sts_write_position(id: u8, raw_counts: u16) -> Vec<u8> {
    sts_packet(
        id,
        INSTR_WRITE,
        &[
            STS_REG_GOAL_POSITION,
            (raw_counts & 0xFF) as u8,
            (raw_counts >> 8) as u8,
        ],
    )
}

/// Sync-write goal positions to many servos at once (the low-jitter way to
/// command a whole robot: one packet, one broadcast).
/// Packet: FF FF FE LEN SYNC_WRITE REG LEN_EACH (ID POS_L POS_H)* CHK
pub fn sts_sync_write_positions(targets: &[(u8, u16)]) -> Vec<u8> {
    let mut params = vec![STS_REG_GOAL_POSITION, 2u8];
    for (id, raw) in targets {
        params.push(*id);
        params.push((raw & 0xFF) as u8);
        params.push((raw >> 8) as u8);
    }
    sts_packet(0xFE, INSTR_SYNC_WRITE, &params)
}

/// Joint angle (rad, -pi..pi about the servo centre) -> raw counts.
pub fn rad_to_sts_raw(rad: f64) -> u16 {
    let turns = rad / (2.0 * std::f64::consts::PI);
    let v = (turns + 0.5) * STS_COUNTS_PER_REV;
    v.round().clamp(0.0, STS_COUNTS_PER_REV - 1.0) as u16
}

/// Raw counts -> joint angle (rad, -pi..pi).
pub fn sts_raw_to_rad(raw: u16) -> f64 {
    (raw as f64 / STS_COUNTS_PER_REV - 0.5) * 2.0 * std::f64::consts::PI
}

/// Offset-aware conversion used when a servo's mechanical centre is not at
/// raw count 2048: `rad = center_rad + counts_to_rad(raw - center_raw)`.
pub fn sts_raw_to_rad_centered(raw: u16, center_raw: u16, center_rad: f64) -> f64 {
    center_rad
        + ((raw as i32 - center_raw as i32) as f64 / STS_COUNTS_PER_REV)
            * 2.0
            * std::f64::consts::PI
}

// ---------------------------------------------------------------------------
// Dynamixel Protocol 2.0: FF FF FD 00 ID LEN(lo,hi) INSTR PARAM... CRC(lo,hi)
// CRC-16 with poly 0x8005 (reflected 0xA001), init 0x0000, over all preceding
// bytes including the header.

pub fn dynamixel_crc(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &b in data {
        crc ^= b as u16;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xA001;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
}

pub fn dynamixel2_packet(id: u8, instr: u8, params: &[u8]) -> Vec<u8> {
    let len = (1 + params.len()) as u16;
    let mut out = vec![
        0xFF,
        0xFF,
        0xFD,
        0x00,
        id,
        len as u8,
        (len >> 8) as u8,
        instr,
    ];
    out.extend_from_slice(params);
    let crc = dynamixel_crc(&out);
    out.push(crc as u8);
    out.push((crc >> 8) as u8);
    out
}

/// Optional UART transport (feature `serial`). Opens e.g. `/dev/ttyUSB0` or
/// a Jetson UART (`/dev/ttyTHS1`) at 1 Mbaud (STS3215 default after config)
/// and writes one packet per call. Reads/status replies are left to the
/// caller loop via [`FeetechBus::read`]; frame parsing of status packets is
/// deliberately not hidden here.
#[cfg(feature = "serial")]
pub struct FeetechBus {
    port: Box<dyn serialport::SerialPort>,
}

#[cfg(feature = "serial")]
impl FeetechBus {
    pub fn open(path: &str, baud: u32) -> Result<Self, String> {
        let port = serialport::new(path, baud)
            .open()
            .map_err(|e| format!("open {path} at {baud} baud: {e}"))?;
        Ok(FeetechBus { port })
    }

    pub fn write_packet(&mut self, packet: &[u8]) -> Result<(), String> {
        use std::io::Write;
        self.port
            .write_all(packet)
            .map_err(|e| format!("write to servo bus: {e}"))?;
        Ok(())
    }

    pub fn read(&mut self, buf: &mut [u8]) -> Result<usize, String> {
        use std::io::Read;
        self.port
            .read(buf)
            .map_err(|e| format!("read from servo bus: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sts_packet_checksum_by_hand() {
        // ID=1 WRITE goal=2048 (0x0800): bytes FF FF 01 05 03 2A 00 08 CHK
        // LEN=5 (instr+3 params+chk); sum = 01+05+03+2A+00+08 = 0x3B -> CHK = !0x3B = 0xC4
        let p = sts_write_position(1, 2048);
        assert_eq!(
            p,
            vec![0xFF, 0xFF, 0x01, 0x05, 0x03, 0x2A, 0x00, 0x08, 0xC4]
        );
    }

    #[test]
    fn sts_ping_packet() {
        // FF FF 01 02 01 CHK; sum=01+02+01=04 -> CHK=FB
        assert_eq!(
            sts_packet(1, INSTR_PING, &[]),
            vec![0xFF, 0xFF, 0x01, 0x02, 0x01, 0xFB]
        );
    }

    #[test]
    fn sync_write_structure() {
        let p = sts_sync_write_positions(&[(1, 2048), (2, 0)]);
        assert_eq!(&p[0..2], &[0xFF, 0xFF]);
        assert_eq!(p[2], 0xFE); // broadcast
        assert_eq!(p[3] as usize, 2 + 2 + 6); // instr+chk + reg + len_each + 2*(id+2)
        assert_eq!(p[4], INSTR_SYNC_WRITE);
        assert_eq!(p[5], STS_REG_GOAL_POSITION);
        assert_eq!(p[6], 2);
        assert_eq!(&p[7..10], &[1, 0x00, 0x08]);
        assert_eq!(&p[10..13], &[2, 0x00, 0x00]);
        // checksum last byte covers ID..params
        let sum: u8 = p[2..p.len() - 1]
            .iter()
            .fold(0u8, |a, b| a.wrapping_add(*b));
        assert_eq!(p[p.len() - 1], !sum);
    }

    #[test]
    fn rad_raw_round_trip() {
        assert_eq!(rad_to_sts_raw(0.0), 2048);
        assert_eq!(sts_raw_to_rad(2048), 0.0);
        for raw in [0u16, 1, 1024, 2048, 3000, 4095] {
            let rad = sts_raw_to_rad(raw);
            let back = rad_to_sts_raw(rad);
            assert!(
                (back as i32 - raw as i32).abs() <= 1,
                "raw {raw} -> {rad} -> {back}"
            );
        }
        // centered conversion
        assert!((sts_raw_to_rad_centered(2048, 2048, 0.3) - 0.3).abs() < 1e-12);
    }

    #[test]
    fn dynamixel_crc_matches_independent_table_impl() {
        // Independent (table-less, differently structured) recomputation.
        fn crc_ref(data: &[u8]) -> u16 {
            let mut table = [[0u16; 256]; 1];
            for i in 0..256u16 {
                let mut c = i;
                for _ in 0..8 {
                    c = if c & 1 != 0 {
                        (c >> 1) ^ 0xA001
                    } else {
                        c >> 1
                    };
                }
                table[0][i as usize] = c;
            }
            let mut crc: u16 = 0;
            for &b in data {
                let idx = ((crc ^ b as u16) & 0xFF) as usize;
                crc = (crc >> 8) ^ table[0][idx];
            }
            crc
        }
        for data in [&b""[..], b"\xFF\xFF\xFD\x00\x01", b"hello polybot"] {
            assert_eq!(dynamixel_crc(data), crc_ref(data));
        }
        let p = dynamixel2_packet(1, INSTR_PING, &[]);
        assert_eq!(&p[0..4], &[0xFF, 0xFF, 0xFD, 0x00]);
        let crc = crc_ref(&p[..p.len() - 2]);
        assert_eq!(&p[p.len() - 2..], &[crc as u8, (crc >> 8) as u8]);
    }
}
