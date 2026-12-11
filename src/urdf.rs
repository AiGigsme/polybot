//! Layer 1 input: URDF (primary) and a minimal MJCF subset parser.
//!
//! URDF is parsed with a streaming `quick-xml` reader (no DOM allocation):
//! links + inertial masses, joints (type/axis/limits), and polybot's
//! `<sensor type="imu">` declaration. Joint document order is preserved --
//! it becomes the policy's action order.
//!
//! MJCF support is deliberately a subset: `<body>` masses and `<joint
//! name/type/range>` entries in document order. Full MJCF->URDF conversion
//! for training happens on the Python side (MuJoCo can reload both), see
//! `training/README.md`; the Rust runtime only needs the joint list.

use crate::spec::{ImuSpec, JointKind, JointSpec, LinkSpec, RobotSpec};
use quick_xml::events::Event;
use quick_xml::Reader;

fn attr<'a>(e: &'a quick_xml::events::BytesStart<'a>, key: &str) -> Option<String> {
    e.attributes()
        .flatten()
        .find(|a| a.key.as_ref() == key.as_bytes())
        .map(|a| {
            a.unescape_value()
                .map(|v| v.into_owned())
                .unwrap_or_else(|_| String::from_utf8_lossy(&a.value).into_owned())
        })
}

fn parse_xyz(s: &str) -> [f64; 3] {
    let mut out = [0.0f64; 3];
    for (i, tok) in s.split_whitespace().take(3).enumerate() {
        out[i] = tok.parse().unwrap_or(0.0);
    }
    out
}

fn parse_range(s: &str) -> (f64, f64) {
    let v: Vec<f64> = s
        .split_whitespace()
        .map(|t| t.parse().unwrap_or(0.0))
        .collect();
    if v.len() >= 2 {
        (v[0], v[1])
    } else if v.len() == 1 {
        (-v[0], v[0])
    } else {
        (-std::f64::consts::PI, std::f64::consts::PI)
    }
}

/// Parse URDF text into a [`RobotSpec`].
pub fn parse_urdf(text: &str, source: &str) -> Result<RobotSpec, String> {
    let mut reader = Reader::from_str(text);
    reader.config_mut().trim_text(true);

    let mut spec = RobotSpec {
        name: "robot".to_string(),
        links: Vec::new(),
        joints: Vec::new(),
        imu: None,
        source: source.to_string(),
    };

    let mut cur_link: Option<usize> = None;
    let mut cur_joint: Option<JointSpec> = None;
    let mut cur_sensor: Option<(String, String, f64)> = None; // name, type, rate
    let mut capture: Option<&'static str> = None; // "mass" | "rate_hz"

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                match e.name().as_ref() {
                    b"robot" => {
                        if let Some(n) = attr(&e, "name") {
                            spec.name = n;
                        }
                    }
                    b"link" => {
                        let name = attr(&e, "name").unwrap_or_default();
                        spec.links.push(LinkSpec { name, mass_kg: 0.0 });
                        cur_link = Some(spec.links.len() - 1);
                    }
                    b"joint" => {
                        let name = attr(&e, "name").unwrap_or_default();
                        let ty = attr(&e, "type").unwrap_or_else(|| "revolute".into());
                        let kind = match ty.as_str() {
                            "continuous" => JointKind::Continuous,
                            "prismatic" => JointKind::Prismatic,
                            "fixed" => JointKind::Fixed,
                            _ => JointKind::Revolute,
                        };
                        cur_joint = Some(JointSpec {
                            name,
                            kind,
                            parent: String::new(),
                            child: String::new(),
                            axis: [0.0, 0.0, 1.0],
                            lower: -std::f64::consts::PI,
                            upper: std::f64::consts::PI,
                            effort_limit: 0.0,
                            velocity_limit: 0.0,
                        });
                    }
                    b"parent" => {
                        if let (Some(j), Some(l)) = (cur_joint.as_mut(), attr(&e, "link")) {
                            j.parent = l;
                        }
                    }
                    b"child" => {
                        if let (Some(j), Some(l)) = (cur_joint.as_mut(), attr(&e, "link")) {
                            j.child = l;
                        }
                    }
                    b"axis" => {
                        if let (Some(j), Some(xyz)) = (cur_joint.as_mut(), attr(&e, "xyz")) {
                            j.axis = parse_xyz(&xyz);
                        }
                    }
                    b"limit" => {
                        if let Some(j) = cur_joint.as_mut() {
                            if let Some(v) = attr(&e, "lower") {
                                j.lower = v.parse().unwrap_or(j.lower);
                            }
                            if let Some(v) = attr(&e, "upper") {
                                j.upper = v.parse().unwrap_or(j.upper);
                            }
                            if let Some(v) = attr(&e, "effort") {
                                j.effort_limit = v.parse().unwrap_or(0.0);
                            }
                            if let Some(v) = attr(&e, "velocity") {
                                j.velocity_limit = v.parse().unwrap_or(0.0);
                            }
                        }
                    }
                    b"mass" => capture = Some("mass"),
                    b"sensor" => {
                        let name = attr(&e, "name").unwrap_or_default();
                        let ty = attr(&e, "type").unwrap_or_default();
                        // rate may be an attribute in some dialects
                        let rate = attr(&e, "rate_hz")
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(200.0);
                        cur_sensor = Some((name, ty, rate));
                    }
                    b"rate_hz" => capture = Some("rate_hz"),
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => match e.name().as_ref() {
                b"link" => {
                    let name = attr(&e, "name").unwrap_or_default();
                    spec.links.push(LinkSpec { name, mass_kg: 0.0 });
                }
                b"mass" => {
                    if let (Some(i), Some(v)) = (cur_link, attr(&e, "value")) {
                        if let Ok(m) = v.parse::<f64>() {
                            spec.links[i].mass_kg = m;
                        }
                    }
                }
                b"axis" => {
                    if let (Some(j), Some(xyz)) = (cur_joint.as_mut(), attr(&e, "xyz")) {
                        j.axis = parse_xyz(&xyz);
                    }
                }
                b"limit" => {
                    if let Some(j) = cur_joint.as_mut() {
                        if let Some(v) = attr(&e, "lower") {
                            j.lower = v.parse().unwrap_or(j.lower);
                        }
                        if let Some(v) = attr(&e, "upper") {
                            j.upper = v.parse().unwrap_or(j.upper);
                        }
                        if let Some(v) = attr(&e, "effort") {
                            j.effort_limit = v.parse().unwrap_or(0.0);
                        }
                        if let Some(v) = attr(&e, "velocity") {
                            j.velocity_limit = v.parse().unwrap_or(0.0);
                        }
                    }
                }
                b"parent" => {
                    if let (Some(j), Some(l)) = (cur_joint.as_mut(), attr(&e, "link")) {
                        j.parent = l;
                    }
                }
                b"child" => {
                    if let (Some(j), Some(l)) = (cur_joint.as_mut(), attr(&e, "link")) {
                        j.child = l;
                    }
                }
                b"rate_hz" => {
                    if let (Some(s), Some(v)) = (cur_sensor.as_mut(), attr(&e, "value")) {
                        if let Ok(r) = v.parse::<f64>() {
                            s.2 = r;
                        }
                    }
                }
                _ => {}
            },
            Ok(Event::Text(t)) => {
                let txt = t.decode().unwrap_or_default().into_owned();
                match capture {
                    Some("mass") => {
                        if let Some(i) = cur_link {
                            if let Ok(m) = txt.trim().parse::<f64>() {
                                spec.links[i].mass_kg = m;
                            }
                        }
                    }
                    Some("rate_hz") => {
                        if let Some(s) = cur_sensor.as_mut() {
                            if let Ok(r) = txt.trim().parse::<f64>() {
                                s.2 = r;
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::End(e)) => match e.name().as_ref() {
                b"link" => cur_link = None,
                b"joint" => {
                    if let Some(j) = cur_joint.take() {
                        spec.joints.push(j);
                    }
                }
                b"sensor" => {
                    if let Some((name, ty, rate)) = cur_sensor.take() {
                        if ty.eq_ignore_ascii_case("imu") {
                            spec.imu = Some(ImuSpec {
                                name,
                                rate_hz: rate,
                            });
                        }
                    }
                }
                b"mass" | b"rate_hz" => capture = None,
                _ => {}
            },
            Ok(Event::Eof) => break,
            Ok(_) => {}
            Err(e) => return Err(format!("URDF parse error in {source}: {e}")),
        }
    }

    if spec.joints.is_empty() {
        return Err(format!("no <joint> elements found in {source} (URDF?)"));
    }
    Ok(spec)
}

/// Parse the supported MJCF subset: body masses + joint name/type/range in
/// document order. `type="hinge"` -> revolute, `"slide"` -> prismatic,
/// `"ball"/"free"` -> fixed (not a policy joint).
pub fn parse_mjcf(text: &str, source: &str) -> Result<RobotSpec, String> {
    let mut reader = Reader::from_str(text);
    reader.config_mut().trim_text(true);

    let mut spec = RobotSpec {
        name: "mjcf_robot".to_string(),
        links: Vec::new(),
        joints: Vec::new(),
        imu: Some(ImuSpec {
            name: "body_imu".into(),
            rate_hz: 200.0,
        }),
        source: source.to_string(),
    };
    let mut cur_body: Option<usize> = None;

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) | Ok(Event::Empty(e)) => {
                match e.name().as_ref() {
                    b"body" => {
                        let name = attr(&e, "name").unwrap_or_default();
                        let idx = spec.links.len();
                        spec.links.push(LinkSpec { name, mass_kg: 0.0 });
                        cur_body = Some(idx);
                    }
                    b"inertial" => {
                        if let (Some(i), Some(m)) = (cur_body, attr(&e, "mass")) {
                            if let Ok(v) = m.parse() {
                                spec.links[i].mass_kg = v;
                            }
                        }
                    }
                    b"joint" => {
                        let name = attr(&e, "name").unwrap_or_default();
                        let ty = attr(&e, "type").unwrap_or_else(|| "hinge".into());
                        let kind = match ty.as_str() {
                            "hinge" => JointKind::Revolute,
                            "slide" => JointKind::Prismatic,
                            _ => JointKind::Fixed,
                        };
                        let (lo, hi) = attr(&e, "range")
                            .map(|r| parse_range(&r))
                            .unwrap_or((-std::f64::consts::PI, std::f64::consts::PI));
                        // MJCF actuators/joints are often declared in
                        // <actuator>/<joint> under <default> classes; only
                        // named joints inside bodies reach this list in a
                        // minimal model -- enough for the policy contract.
                        if !name.is_empty() {
                            spec.joints.push(JointSpec {
                                name,
                                kind,
                                parent: String::new(),
                                child: String::new(),
                                axis: parse_xyz(&attr(&e, "axis").unwrap_or_default()),
                                lower: lo,
                                upper: hi,
                                effort_limit: attr(&e, "actuatorfrcrange")
                                    .and_then(|v| v.parse().ok())
                                    .unwrap_or(0.0),
                                velocity_limit: 0.0,
                            });
                        }
                    }
                    b"model" => {
                        if let Some(n) = attr(&e, "name") {
                            spec.name = n;
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::End(e)) => {
                if e.name().as_ref() == b"body" {
                    cur_body = None;
                }
            }
            Ok(Event::Eof) => break,
            Ok(_) => {}
            Err(e) => return Err(format!("MJCF parse error in {source}: {e}")),
        }
    }
    if spec.joints.is_empty() {
        return Err(format!(
            "no named <joint> elements found in {source} (MJCF?)"
        ));
    }
    Ok(spec)
}

/// Load a robot description by file extension (.urdf / .xml MJCF / .mjcf).
pub fn load_robot(path: &str) -> Result<RobotSpec, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let lower = path.to_lowercase();
    if lower.ends_with(".mjcf") || (lower.ends_with(".xml") && text.contains("<mujoco")) {
        parse_mjcf(&text, path)
    } else {
        parse_urdf(&text, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_biped_urdf_from_repo() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/robots/biped_duck.urdf");
        let spec = load_robot(path).expect("bundled biped URDF parses");
        assert_eq!(spec.name, "biped_duck");
        assert_eq!(spec.joint_count(), 6);
        assert_eq!(spec.act_dim(), 6);
        assert_eq!(spec.obs_dim(), 4 * 6 + 13);
        assert_eq!(spec.joint_index("ankle_l"), Some(2));
        assert!(spec.total_mass() > 1.0 && spec.total_mass() < 1.6);
        let imu = spec.imu.as_ref().expect("imu sensor declared");
        assert_eq!(imu.rate_hz, 200.0);
        let errors: Vec<_> = spec.validate().into_iter().filter(|i| i.is_error).collect();
        assert!(
            errors.is_empty(),
            "bundled URDF must validate clean: {errors:?}"
        );
    }

    #[test]
    fn parses_quadruped_and_wheeled() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/robots");
        let q = load_robot(&format!("{dir}/quadruped.urdf")).unwrap();
        assert_eq!(q.joint_count(), 8);
        let w = load_robot(&format!("{dir}/wheeled.urdf")).unwrap();
        assert_eq!(w.joint_count(), 2);
        assert_eq!(w.controllable()[0].kind, crate::spec::JointKind::Continuous);
        assert_eq!(w.obs_dim(), 4 * 2 + 13);
    }

    #[test]
    fn malformed_inputs_error() {
        assert!(parse_urdf("<robot name='x'></robot>", "t").is_err());
        assert!(parse_urdf("not xml at all <<<", "t").is_err());
        assert!(load_robot("/nonexistent/robot.urdf").is_err());
    }

    #[test]
    fn parses_minimal_mjcf() {
        let mjcf = r#"<mujoco model="tiny">
          <worldbody>
            <body name="torso"><inertial mass="1.5"/>
              <joint name="hip" type="hinge" range="-1.2 1.2"/>
              <body name="leg"><inertial mass="0.3"/>
                <joint name="knee" type="hinge" range="-2.0 0.2"/>
              </body>
            </body>
          </worldbody>
        </mujoco>"#;
        let spec = parse_mjcf(mjcf, "tiny.xml").unwrap();
        assert_eq!(spec.joint_count(), 2);
        assert_eq!(spec.joints[1].name, "knee");
        assert!((spec.joints[1].lower + 2.0).abs() < 1e-9);
        assert!((spec.total_mass() - 1.8).abs() < 1e-9);
    }
}
