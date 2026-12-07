//! Rust audio tools: speech-to-text (`whisper-rs`) and the WAV helpers.
//!
//! Speech-to-text is behind the `stt` feature. Without it, the tool returns a
//! clear build error; the rest of the agent is unaffected.

use serde_json::{json, Value};

#[cfg(any(feature = "stt", feature = "tts"))]
use std::env;
#[cfg(any(feature = "stt", feature = "tts"))]
use std::path::{Path, PathBuf};
#[cfg(any(feature = "stt", feature = "tts"))]
use crate::tools::state_home;

#[cfg(feature = "stt")]
fn model_path(args: &Value) -> PathBuf {
    if let Some(p) = args.get("model").and_then(Value::as_str) {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(p) = env::var("JOTNAR_WHISPER_MODEL") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    for name in ["ggml-small.bin", "ggml-base.bin", "ggml-tiny.bin"] {
        let p = state_home().join("models").join(name);
        if p.is_file() {
            return p;
        }
    }
    state_home().join("models").join("ggml-small.bin")
}

/// Read a WAV file as mono f32 samples and resample to 16 kHz.
#[cfg(feature = "stt")]
fn wav_to_mono_16k(path: &Path) -> Result<Vec<f32>, String> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    let spec = reader.spec();
    if spec.channels == 0 || spec.sample_rate == 0 {
        return Err("invalid WAV header".into());
    }

    let mut mono: Vec<f32> = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.samples::<f32>() {
                mono.push(s.map_err(|e| format!("read sample: {e}"))?);
            }
        }
        hound::SampleFormat::Int => match spec.bits_per_sample {
            8 => {
                for s in reader.samples::<i8>() {
                    mono.push(s.map_err(|e| e.to_string())? as f32 / 128.0);
                }
            }
            16 => {
                for s in reader.samples::<i16>() {
                    mono.push(s.map_err(|e| e.to_string())? as f32 / 32768.0);
                }
            }
            32 => {
                for s in reader.samples::<i32>() {
                    mono.push(s.map_err(|e| e.to_string())? as f32 / 2_147_483_648.0);
                }
            }
            other => return Err(format!("unsupported WAV bit depth: {other}")),
        },
    }

    let channels = spec.channels as usize;
    if channels > 1 {
        mono = mono.chunks(channels)
            .map(|c| c.iter().sum::<f32>() / channels as f32)
            .collect();
    }

    Ok(resample_linear(&mono, spec.sample_rate, 16_000))
}

/// Linear resampling to 16 kHz. Adequate for speech; a windowed resampler can
/// replace this if transcription quality needs it.
#[cfg(any(feature = "stt", feature = "tts"))]
fn resample_linear(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 / ratio;
        let i0 = pos.floor() as usize;
        let frac = (pos - i0 as f64) as f32;
        let a = input.get(i0).copied().unwrap_or(0.0);
        let b = input.get(i0 + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
    }
    out
}

#[cfg(feature = "stt")]
fn normalize(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(feature = "stt")]
pub fn transcribe(args: &Value) -> Value {
    use whisper_rs::{FullParams, SamplingStrategy, WhisperContext,
                     WhisperContextParameters};

    whisper_rs::install_logging_hooks();
    let path = args.get("path").and_then(Value::as_str).unwrap_or("").trim();
    if path.is_empty() {
        return json!({"ok": false, "error": "missing path"});
    }
    let model = model_path(args);
    if !model.is_file() {
        return json!({"ok": false, "error": format!(
            "whisper model not found: {}", model.display()),
            "hint": "set JOTNAR_WHISPER_MODEL or put ggml-small.bin in ~/.local/share/jotnar-agent/models"});
    }

    let audio = match wav_to_mono_16k(Path::new(path)) {
        Ok(a) => a,
        Err(e) => return json!({"ok": false, "error": e}),
    };
    if audio.is_empty() {
        return json!({"ok": false, "error": "empty audio"});
    }

    let ctx = match WhisperContext::new_with_params(
        &model, WhisperContextParameters::default())
    {
        Ok(c) => c,
        Err(e) => return json!({"ok": false,
            "error": format!("load {}: {e}", model.display())}),
    };
    let mut state = match ctx.create_state() {
        Ok(s) => s,
        Err(e) => return json!({"ok": false, "error": format!("state: {e}")}),
    };

    let threads = args.get("threads").and_then(Value::as_u64)
        .unwrap_or_else(|| std::thread::available_parallelism()
            .map(|n| n.get() as u64).unwrap_or(4)) as i32;
    let language = args.get("language").and_then(Value::as_str)
        .map(str::trim).filter(|s| !s.is_empty() && *s != "auto");

    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    params.set_n_threads(threads);
    params.set_translate(false);
    params.set_no_context(true);
    params.set_no_timestamps(true);
    params.set_single_segment(false);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_language(language);

    if let Err(e) = state.full(params, &audio) {
        return json!({"ok": false, "error": format!("transcribe: {e}")});
    }

    let mut text = String::new();
    for seg in state.as_iter() {
        if let Ok(s) = seg.to_str_lossy() {
            text.push_str(&s);
        }
    }
    let text = normalize(&text);
    let detected = whisper_rs::get_lang_str(state.full_lang_id_from_state())
        .map(str::to_string);
    json!({
        "ok": true,
        "text": text,
        "language": detected.unwrap_or_else(||
            language.unwrap_or("auto").to_string()),
        "model": model.to_string_lossy(),
        "seconds": (audio.len() as f64 / 16_000.0 * 100.0).round() / 100.0,
    })
}

#[cfg(not(feature = "stt"))]
pub fn transcribe(_args: &Value) -> Value {
    json!({"ok": false,
        "error": "built without stt; rebuild with --features stt"})
}

#[cfg(feature = "tts")]
fn voice_path(args: &Value) -> PathBuf {
    if let Some(p) = args.get("voice").and_then(Value::as_str) {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(p) = env::var("JOTNAR_TTS_VOICE") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    for p in [
        state_home().join("voices/en_US-lessac-medium.onnx"),
        PathBuf::from(env::var("HOME").unwrap_or_default())
            .join(".local/share/jotnar-tts/voices/en_US-lessac-medium.onnx"),
    ] {
        if p.is_file() {
            return p;
        }
    }
    state_home().join("voices/en_US-lessac-medium.onnx")
}

#[cfg(feature = "tts")]
fn voice_config(args: &Value, voice: &Path) -> PathBuf {
    if let Some(p) = args.get("config").and_then(Value::as_str) {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(p) = env::var("JOTNAR_TTS_CONFIG") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    PathBuf::from(format!("{}.json", voice.display()))
}

#[cfg(feature = "tts")]
fn write_wav(path: &Path, samples: &[f32], sample_rate: u32)
    -> Result<u64, String> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec)
        .map_err(|e| format!("create {}: {e}", path.display()))?;
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        w.write_sample(v).map_err(|e| e.to_string())?;
    }
    w.finalize().map_err(|e| e.to_string())?;
    std::fs::metadata(path).map(|m| m.len())
        .map_err(|e| e.to_string())
}

#[cfg(feature = "tts")]
pub fn say(args: &Value) -> Value {
    use piper_rs::Piper;

    let text = args.get("text").and_then(Value::as_str)
        .unwrap_or("").trim();
    if text.is_empty() {
        return json!({"ok": false, "error": "missing text"});
    }
    let voice = voice_path(args);
    if !voice.is_file() {
        return json!({"ok": false, "error": format!(
            "tts voice not found: {}", voice.display()),
            "hint": "set JOTNAR_TTS_VOICE or install the Piper voice"});
    }
    let config = voice_config(args, &voice);
    if !config.is_file() {
        return json!({"ok": false, "error": format!(
            "tts config not found: {}", config.display())});
    }
    let out = match args.get("output").or_else(|| args.get("path"))
        .and_then(Value::as_str)
    {
        Some(p) if !p.is_empty() => PathBuf::from(p),
        _ => crate::tools::workspace_root().join("speech.wav"),
    };
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).ok();
    }

    let mut piper = match Piper::new(&voice, &config) {
        Ok(p) => p,
        Err(e) => return json!({"ok": false, "error": format!("load voice: {e}")}),
    };
    let speaker = args.get("speaker_id").and_then(Value::as_i64);
    let length = args.get("length_scale").and_then(Value::as_f64).map(|v| v as f32);
    let (samples, rate) = match piper.create(text, false, speaker, length, None, None) {
        Ok(s) => s,
        Err(e) => return json!({"ok": false, "error": format!("synthesize: {e}")}),
    };
    let bytes = match write_wav(&out, &samples, rate) {
        Ok(b) => b,
        Err(e) => return json!({"ok": false, "error": e}),
    };

    let want_play = args.get("play").and_then(Value::as_bool).unwrap_or(false);
    let mut played = false;
    let mut note = String::new();
    if want_play {
        match play_wav(&out) {
            Ok(()) => played = true,
            Err(e) => note = e,
        }
    }

    let mut out_json = json!({
        "ok": true,
        "path": out.to_string_lossy(),
        "bytes": bytes,
        "sample_rate": rate,
        "seconds": (samples.len() as f64 / rate as f64 * 100.0).round() / 100.0,
        "played": played,
    });
    if !note.is_empty() {
        out_json["note"] = json!(note);
    }
    out_json
}

#[cfg(not(feature = "tts"))]
pub fn say(_args: &Value) -> Value {
    json!({"ok": false,
        "error": "built without tts; rebuild with --features tts"})
}

#[cfg(feature = "tts")]
fn play_wav(path: &Path) -> Result<(), String> {
    use std::process::Command;
    for cmd in ["paplay", "pacat", "aplay"] {
        if let Some(bin) = crate::doctor::which(cmd) {
            let status = Command::new(&bin).arg(path).status()
                .map_err(|e| format!("{cmd}: {e}"))?;
            if status.success() {
                return Ok(());
            }
            return Err(format!("{cmd} exited with {status}"));
        }
    }
    Err("no audio player found (paplay, pacat, or aplay)".into())
}

/// List audio sinks/sources via pactl (no extra crates).
pub fn devices(_args: &Value) -> Value {
    use std::process::Command;
    let run = |args: &[&str]| -> Option<String> {
        let out = Command::new("pactl").args(args).output().ok()?;
        if out.status.success() {
            Some(String::from_utf8_lossy(&out.stdout).to_string())
        } else {
            None
        }
    };
    if crate::doctor::which("pactl").is_none() {
        return json!({"ok": false, "error": "pactl not found"});
    }
    let parse = |text: String| -> Vec<Value> {
        text.lines().filter_map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            if f.len() < 2 { return None; }
            Some(json!({"index": f[0], "name": f[1],
                        "state": f.get(4).unwrap_or(&"")}))
        }).collect()
    };
    let sinks = run(&["list", "short", "sinks"]).map(parse)
        .unwrap_or_default();
    let sources = run(&["list", "short", "sources"]).map(parse)
        .unwrap_or_default();
    json!({
        "ok": true,
        "default_sink": run(&["get-default-sink"]).map(|s| s.trim().to_string()),
        "default_source": run(&["get-default-source"]).map(|s| s.trim().to_string()),
        "sinks": sinks,
        "sources": sources,
    })
}
