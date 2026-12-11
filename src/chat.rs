//! AI chat control: natural-language commands → robot actions.
//!
//! Two intent paths behind one interface:
//! * **Rules** ([`parse_command`]) — deterministic keyword parser. Always
//!   available, fully unit-tested, no network. This is the reliable core.
//! * **Ollama** ([`ollama_intent`]) — a local LLM (via std-only HTTP, no
//!   new dependencies) rewrites free-form text into a normalised command
//!   phrase, which then goes through the same rule parser. `--chat-mode
//!   auto` tries the LLM with a short timeout and falls back to rules.
//!
//! Execution of parsed commands (pickup episodes, primitives, replies)
//! lives in the CLI (`main.rs` chat/train loops) using
//! [`crate::planner`] + [`crate::world::run_world_episode`].

use crate::world::MobilityMode;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq)]
pub enum ChatCommand {
    Pickup { color: String },
    GoTo { color: String },
    PreGrasp { color: String },
    GraspPoint { color: String },
    Drive { forward: bool, dist_m: Option<f64> },
    Stop,
    LowerArm,
    RaiseArm,
    CloseGripper,
    OpenGripper,
    Drop,
    SetMode(MobilityMode),
    Look,
    Status,
    Help,
    EnterTraining,
    ExitTraining,
    Learn,
    Unknown(String),
}

pub const HELP_TEXT: &str = "\
Commands I understand:\n\
  pick up the <color> object   (e.g. \"pick up the blue object\")\n\
  go to the <color> object     drive up to it (no grasp)\n\
  move forward [meters] / move back / stop\n\
  lower arm / raise arm / close gripper / open gripper / drop it\n\
  switch to rolling mode / switch to walking mode\n\
  what do you see (look) / status / help\n\
  training mode                record my manual moves, then \"learn\"\n\
Colors: blue, red, green (default blue).";

fn color_in(t: &str) -> Option<String> {
    for c in ["blue", "red", "green"] {
        if t.contains(c) {
            return Some(c.to_string());
        }
    }
    None
}

fn number_in(t: &str) -> Option<f64> {
    for tok in t.split_whitespace() {
        // strip trailing punctuation; also accept forms like "0.5m"
        let cleaned = tok.trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
        if let Ok(v) = cleaned.parse::<f64>() {
            if v > 0.0 && v < 20.0 {
                return Some(v);
            }
        }
    }
    None
}

/// Deterministic rule parser. Compound commands are not split — the first
/// matching verb wins ("switch to walking and pick up blue" needs two lines).
pub fn parse_command(text: &str) -> ChatCommand {
    let t = text.trim().to_lowercase();
    let color = color_in(&t).unwrap_or_else(|| "blue".to_string());
    if t == "help" || t.starts_with("help") || t == "?" {
        return ChatCommand::Help;
    }
    if t.contains("exit training") || t.contains("stop training") {
        return ChatCommand::ExitTraining;
    }
    if t.contains("training mode") || t == "train" || t == "training" {
        return ChatCommand::EnterTraining;
    }
    if t == "learn" || t.contains("learn this") || t.contains("learn from") {
        return ChatCommand::Learn;
    }
    if t.contains("rolling") || t.contains("wheels") {
        return ChatCommand::SetMode(MobilityMode::Rolling);
    }
    if t.contains("walking") || t.contains("walk mode") || t == "walk" {
        return ChatCommand::SetMode(MobilityMode::Walking);
    }
    if t.contains("drop") || t.contains("put it down") || t.contains("put down") || t == "release" {
        return ChatCommand::Drop;
    }
    // Specific arm-target phrases first: "grasp point" contains "grasp".
    if t.contains("pre-grasp") || t.contains("pregrasp") || t.contains("position arm above") {
        return ChatCommand::PreGrasp { color };
    }
    if t.contains("grasp point") || t.contains("touch the") {
        return ChatCommand::GraspPoint { color };
    }
    if t.contains("pick up")
        || t.contains("pickup")
        || t.contains("grab")
        || t.contains("grasp")
        || t.contains("collect")
    {
        return ChatCommand::Pickup { color };
    }
    if t.contains("go to")
        || t.contains("drive to")
        || t.contains("move to")
        || t.contains("approach")
        || t.contains("head to")
    {
        return ChatCommand::GoTo { color };
    }
    if t.contains("open gripper") || t.contains("open the gripper") {
        return ChatCommand::OpenGripper;
    }
    if t.contains("close gripper") || t.contains("close the gripper") {
        return ChatCommand::CloseGripper;
    }
    if t.contains("lower") {
        return ChatCommand::LowerArm;
    }
    if t.contains("lift") && color_in(&t).is_some() {
        return ChatCommand::Pickup { color };
    }
    if t.contains("raise") || t.contains("lift arm") || t == "lift" {
        return ChatCommand::RaiseArm;
    }
    if t.contains("forward") {
        return ChatCommand::Drive {
            forward: true,
            dist_m: number_in(&t),
        };
    }
    if t.contains("backward")
        || t.contains("backwards")
        || t == "back"
        || t.contains("move back")
        || t.contains("go back")
        || t.contains("drive back")
        || t.contains("reverse")
    {
        return ChatCommand::Drive {
            forward: false,
            dist_m: number_in(&t),
        };
    }
    if t.contains("stop") || t == "halt" {
        return ChatCommand::Stop;
    }
    if t.contains("what do you see")
        || t.contains("look")
        || t.contains("scan")
        || t.contains("where")
        || t.contains("see")
    {
        return ChatCommand::Look;
    }
    if t.contains("status") {
        return ChatCommand::Status;
    }
    ChatCommand::Unknown(text.trim().to_string())
}

/// Map an LLM's normalised reply back through the rule parser.
pub fn intent_from_llm_text(reply: &str) -> ChatCommand {
    parse_command(reply.trim().trim_matches('"'))
}

const LLM_SYSTEM: &str = "You control a small mobile robot with an arm. \
Rewrite the user's instruction as ONE short normalised command phrase, \
replying with ONLY that phrase, choosing from: \
\"pick up the blue object\", \"pick up the red object\", \"go to the blue object\", \
\"move forward\", \"move back\", \"stop\", \"lower arm\", \"raise arm\", \
\"close gripper\", \"open gripper\", \"drop it\", \"switch to rolling mode\", \
\"switch to walking mode\", \"what do you see\", \"status\", \"training mode\", \"learn\". \
Map colours the same way (blue/red/green). No explanation.";

/// Ask a local Ollama model to normalise `text` into a command phrase,
/// then parse it with the rule parser. Returns None on any failure
/// (unreachable, timeout, unparseable) so callers fall back to rules.
/// `host` like "127.0.0.1:11434" (an http:// prefix is stripped).
pub fn ollama_intent(
    text: &str,
    model: &str,
    host: &str,
    timeout: Duration,
) -> Option<ChatCommand> {
    let host = host
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    let mut stream = TcpStream::connect(host).ok()?;
    stream.set_read_timeout(Some(timeout)).ok()?;
    stream.set_write_timeout(Some(timeout)).ok()?;
    let body = serde_json::json!({
        "model": model,
        "messages": [
            {"role": "system", "content": LLM_SYSTEM},
            {"role": "user", "content": text},
        ],
        "stream": false,
        "options": {"temperature": 0.0},
    })
    .to_string();
    // HTTP/1.0 on purpose: avoids chunked transfer-encoding from the server.
    let req = format!(
        "POST /api/chat HTTP/1.0\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp).ok()?;
    let (_, body) = resp.split_once("\r\n\r\n")?;
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let content = v.get("message")?.get("content")?.as_str()?;
    let cmd = intent_from_llm_text(content);
    match cmd {
        ChatCommand::Unknown(_) => None,
        c => Some(c),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_table() {
        let cases: Vec<(&str, ChatCommand)> = vec![
            (
                "pick up the blue object",
                ChatCommand::Pickup {
                    color: "blue".into(),
                },
            ),
            (
                "pickup the red block please",
                ChatCommand::Pickup {
                    color: "red".into(),
                },
            ),
            (
                "Grab the blue one!",
                ChatCommand::Pickup {
                    color: "blue".into(),
                },
            ),
            (
                "go to the blue object",
                ChatCommand::GoTo {
                    color: "blue".into(),
                },
            ),
            (
                "drive to the red object",
                ChatCommand::GoTo {
                    color: "red".into(),
                },
            ),
            (
                "move forward",
                ChatCommand::Drive {
                    forward: true,
                    dist_m: None,
                },
            ),
            (
                "move forward 0.5",
                ChatCommand::Drive {
                    forward: true,
                    dist_m: Some(0.5),
                },
            ),
            (
                "go backward",
                ChatCommand::Drive {
                    forward: false,
                    dist_m: None,
                },
            ),
            ("stop", ChatCommand::Stop),
            ("lower the arm", ChatCommand::LowerArm),
            ("raise arm", ChatCommand::RaiseArm),
            ("close gripper", ChatCommand::CloseGripper),
            ("open gripper", ChatCommand::OpenGripper),
            ("drop it", ChatCommand::Drop),
            ("put it down", ChatCommand::Drop),
            (
                "switch to walking mode",
                ChatCommand::SetMode(MobilityMode::Walking),
            ),
            (
                "switch to rolling",
                ChatCommand::SetMode(MobilityMode::Rolling),
            ),
            ("what do you see?", ChatCommand::Look),
            ("where is the blue object", ChatCommand::Look),
            ("status", ChatCommand::Status),
            ("training mode", ChatCommand::EnterTraining),
            ("learn", ChatCommand::Learn),
            ("help", ChatCommand::Help),
            (
                "xyzzy nonsense",
                ChatCommand::Unknown("xyzzy nonsense".into()),
            ),
        ];
        for (input, want) in cases {
            assert_eq!(parse_command(input), want, "input: {input}");
        }
    }

    #[test]
    fn llm_reply_mapping() {
        assert_eq!(
            intent_from_llm_text("pick up the blue object"),
            ChatCommand::Pickup {
                color: "blue".into()
            }
        );
        assert_eq!(
            intent_from_llm_text("\"move forward\""),
            ChatCommand::Drive {
                forward: true,
                dist_m: None
            }
        );
        assert!(matches!(
            intent_from_llm_text("dance a jig"),
            ChatCommand::Unknown(_)
        ));
    }

    #[test]
    #[ignore = "needs a local Ollama server with a chat model"]
    fn ollama_live_intent() {
        let model = std::env::var("POLYBOT_CHAT_MODEL").unwrap_or_else(|_| "tinyllama".into());
        let cmd = ollama_intent(
            "please grab the blue thing for me",
            &model,
            "127.0.0.1:11434",
            Duration::from_secs(20),
        );
        assert!(
            matches!(cmd, Some(ChatCommand::Pickup { .. })),
            "got {cmd:?}"
        );
    }
}
