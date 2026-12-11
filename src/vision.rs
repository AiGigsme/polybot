//! Basic vision for the world simulator: object detections from the
//! robot's forward camera, plus an ASCII side-view render (the "camera
//! feed" you can watch in a terminal). On hardware this module is where a
//! real camera pipeline (e.g. a YOLO sidecar publishing detections over
//! the telemetry seam) plugs in — the [`Detection`] shape stays the same.

use crate::drivers::sim::SimpleRng;
use crate::world::{fk_rel, WorldHal, GRIP_OPEN};

#[derive(Debug, Clone)]
pub struct Detection {
    pub color: String,
    /// Forward distance from base (m).
    pub dx_m: f64,
    /// Height of object centre above floor (m).
    pub height_m: f64,
    /// Bearing relative to camera forward axis (rad, +up in side view).
    pub bearing_rad: f64,
    pub distance_m: f64,
    pub size_m: f64,
    /// 0..1, decays with distance (and noise when enabled).
    pub confidence: f64,
}

/// Detect objects within `max_range` of the base, sorted nearest first.
/// `rng` (when given) adds small distance/bearing noise; `None` is exact.
pub fn detect(hal: &WorldHal, max_range: f64, mut rng: Option<&mut SimpleRng>) -> Vec<Detection> {
    let cam_y = 0.45;
    let mut out = Vec::new();
    for o in &hal.objects {
        let dx = o.x - hal.base_x;
        let dist = (dx * dx + (o.y - cam_y).powi(2)).sqrt();
        if dist > max_range || dx < -0.15 {
            continue;
        }
        let (mut ddx, mut bearing, mut dist_n) = (dx, (o.y - cam_y).atan2(dx.max(0.01)), dist);
        if let Some(r) = rng.as_deref_mut() {
            ddx += 0.01 * r.gauss();
            bearing += 0.01 * r.gauss();
            dist_n = (dist_n + 0.01 * r.gauss()).max(0.05);
        }
        out.push(Detection {
            color: o.color.clone(),
            dx_m: ddx,
            height_m: o.y,
            bearing_rad: bearing,
            distance_m: dist_n,
            size_m: o.size,
            confidence: (1.25 - dist / max_range).clamp(0.05, 0.98),
        });
    }
    out.sort_by(|a, b| a.distance_m.partial_cmp(&b.distance_m).unwrap());
    out
}

/// Human-readable sightings for chat replies ("I see a blue block 1.2 m ahead…").
pub fn describe_detections(dets: &[Detection]) -> String {
    if dets.is_empty() {
        return "I don't see any objects ahead of me.".to_string();
    }
    let parts: Vec<String> = dets
        .iter()
        .map(|d| {
            format!(
                "a {} block {:.2} m ahead (confidence {:.0}%)",
                d.color,
                d.dx_m,
                d.confidence * 100.0
            )
        })
        .collect();
    format!(
        "I see {}: {}.",
        if dets.len() == 1 {
            "1 object"
        } else {
            "objects"
        },
        parts.join(", ")
    )
}

/// ASCII side-view render. X range [-0.4, 2.8] m, Y [0, 0.95] m.
/// Legend: R = robot base, * = arm, G = gripper/tool tip, B/R blocks
/// (uppercase = goal-coloured pair drawn double-width on the floor).
pub fn render_ascii(hal: &WorldHal) -> String {
    render_ascii_goal(hal, None)
}

pub fn render_ascii_goal(hal: &WorldHal, goal: Option<&str>) -> String {
    let (w, h) = (72usize, 17usize);
    let (x0, x1, y1) = (-0.4f64, 2.8f64, 0.95f64);
    let mut grid = vec![vec![b'.'; w]; h];
    let col = |x: f64| {
        (((x - x0) / (x1 - x0)) * (w as f64 - 1.0))
            .round()
            .clamp(0.0, w as f64 - 1.0) as usize
    };
    let row = |y: f64| {
        (((y1 - y) / y1) * (h as f64 - 2.0))
            .round()
            .clamp(0.0, h as f64 - 2.0) as usize
    };
    // floor
    grid[h - 1].fill(b'-');
    // objects (floor blocks, or carried at tool tip)
    let carrying = hal.carrying_color().map(|s| s.to_string());
    for o in &hal.objects {
        let ch = o.color.chars().next().unwrap_or('?').to_ascii_uppercase() as u8;
        let c = col(o.x);
        let r = row(o.y);
        grid[r][c] = ch;
        if c + 1 < w {
            grid[r][c + 1] = ch;
        }
        if Some(o.color.as_str()) == goal && carrying.as_deref() != Some(o.color.as_str()) && r > 0
        {
            grid[r - 1][c] = b'v';
        }
    }
    // robot base: a little body sitting on the floor, mast to shoulder
    let bc = col(hal.base_x);
    let fr = h - 2;
    for dc in 0..3usize {
        if bc + dc < w {
            grid[fr][bc + dc] = b'R';
        }
    }
    let (sx, sy) = hal.shoulder_pos();
    let sc = col(sx);
    let sr = row(sy);
    grid[sr][sc] = b'S';
    // arm: sample the two links
    let q = hal.joints();
    let (rx, ry) = fk_rel(q[2], q[3]);
    let elbow = (
        sx + crate::world::L1 * q[2].cos(),
        sy + crate::world::L1 * q[2].sin(),
    );
    let _ = (rx, ry);
    let tip = hal.tool_tip();
    for seg in [(sx, sy, elbow.0, elbow.1), (elbow.0, elbow.1, tip.0, tip.1)] {
        for i in 0..=20 {
            let t = i as f64 / 20.0;
            let x = seg.0 + (seg.2 - seg.0) * t;
            let y = seg.1 + (seg.3 - seg.1) * t;
            grid[row(y)][col(x)] = b'*';
        }
    }
    let grip_ch = if q[4] < 0.01 { b'G' } else { b'g' };
    grid[row(tip.1)][col(tip.0)] = grip_ch;
    let _ = GRIP_OPEN;
    // header with mode + carrying state
    let mode = hal.mode().as_str();
    let carry = match &carrying {
        Some(c) => format!("carrying={c}"),
        None => "carrying=nothing".to_string(),
    };
    let mut s = format!(
        "--- {mode} mode | base_x={:.2}m vx={:.2}m/s | {carry} ---",
        hal.base_x,
        hal.vx()
    );
    s.push('\n');
    for r in grid {
        s.push_str(&String::from_utf8_lossy(&r));
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::MobilityMode;

    #[test]
    fn detects_blue_before_red() {
        let hal = WorldHal::new(MobilityMode::Rolling, 20.0, 1.35);
        let dets = detect(&hal, 3.0, None);
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].color, "blue");
        assert!(dets[0].dx_m > 1.3 && dets[0].dx_m < 1.4);
        assert!(dets[0].confidence > dets[1].confidence);
        let txt = describe_detections(&dets);
        assert!(txt.contains("blue"), "{txt}");
        assert!(txt.contains("red"), "{txt}");
    }

    #[test]
    fn out_of_range_objects_hidden() {
        let hal = WorldHal::new(MobilityMode::Rolling, 20.0, 5.0);
        let dets = detect(&hal, 3.0, None);
        assert!(dets.is_empty());
        assert!(describe_detections(&dets).contains("don't see"));
    }

    #[test]
    fn ascii_render_shows_robot_arm_and_blocks() {
        let hal = WorldHal::new(MobilityMode::Rolling, 20.0, 1.35);
        let s = render_ascii_goal(&hal, Some("blue"));
        assert!(s.contains('R'), "robot base:\n{s}");
        assert!(s.contains("*"), "arm:\n{s}");
        assert!(s.contains("BB"), "blue block:\n{s}");
        assert!(s.contains("RR"), "red block:\n{s}");
        assert!(s.contains('v'), "goal marker:\n{s}");
        assert!(s.contains("rolling mode"), "{s}");
    }
}
