//! `jotnar-agent-rs doctor`: backend, GPU, model, TTS/STT, sandbox, audio.
//!
//! No torch and no Python: backend detection uses `nvidia-smi`, `rocminfo`,
//! `/dev/kfd`, and `lspci`; sizes come from the filesystem; audio uses `pactl`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

use crate::tools;

pub fn which(cmd: &str) -> Option<PathBuf> {
    let paths = env::var_os("PATH")?;
    env::split_paths(&paths)
        .map(|p| p.join(cmd))
        .find(|p| p.is_file())
}

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    if out.status.success() {
        Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        None
    }
}

fn home() -> PathBuf {
    env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn backend() -> String {
    if let Ok(v) = env::var("JOTNAR_BACKEND") {
        let v = v.to_lowercase();
        if matches!(v.as_str(), "cuda" | "rocm" | "cpu" | "mps") {
            return v;
        }
    }
    if run("uname", &["-s"]).as_deref() == Some("Darwin") {
        return "mps".into();
    }
    if let Some(out) = run("nvidia-smi", &["-L"]) {
        if out.to_lowercase().contains("gpu") {
            return "cuda".into();
        }
    }
    if Path::new("/dev/kfd").exists() && which("rocminfo").is_some() {
        return "rocm".into();
    }
    if let Some(out) = run("lspci", &[]) {
        let s = out.to_lowercase();
        if s.contains("amd/ati")
            && (s.contains("vga") || s.contains("3d") || s.contains("display"))
        {
            return "rocm".into();
        }
    }
    "cpu".into()
}

fn cuda_gpu() -> Option<(String, f64)> {
    let out = run("nvidia-smi", &[
        "--query-gpu=name,memory.total",
        "--format=csv,noheader,nounits",
    ])?;
    let line = out.lines().next()?;
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    let name = parts.first()?.to_string();
    let mib = parts.get(1)?.parse::<f64>().ok()?;
    Some((name, mib * 1_048_576.0 / 1e9))
}

fn rocm_gpu() -> Option<(String, f64)> {
    let name = run("lspci", &[])
        .and_then(|out| {
            out.lines()
                .find(|l| {
                    let s = l.to_lowercase();
                    s.contains("amd/ati")
                        && (s.contains("vga") || s.contains("3d")
                            || s.contains("display"))
                })
                .map(|l| l.splitn(3, ':').nth(2).map(str::trim)
                    .unwrap_or(l).to_string())
        })
        .unwrap_or_else(|| "AMD GPU".into());
    let mut bytes = 0u64;
    if let Ok(rd) = fs::read_dir("/sys/class/drm") {
        for e in rd.flatten() {
            let p = e.path().join("device/mem_info_vram_total");
            if let Ok(s) = fs::read_to_string(p) {
                if let Ok(v) = s.trim().parse::<u64>() {
                    bytes = bytes.max(v);
                }
            }
        }
    }
    Some((name, bytes as f64 / 1e9))
}

fn dir_size(path: &Path) -> u64 {
    if let Ok(md) = fs::metadata(path) {
        if md.is_file() {
            return md.len();
        }
    }
    let mut total = 0;
    if let Ok(rd) = fs::read_dir(path) {
        for e in rd.flatten() {
            total += dir_size(&e.path());
        }
    }
    total
}

fn model_path(override_: Option<&str>) -> PathBuf {
    if let Some(p) = override_ {
        return PathBuf::from(p);
    }
    for key in ["JOTNAR_GGUF", "JOTNAR_MODEL", "QWEN_MODEL"] {
        if let Ok(p) = env::var(key) {
            if !p.is_empty() {
                return PathBuf::from(p);
            }
        }
    }
    home().join(
        ".cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/\
         f2826a00ceef68f0f2b946d945ecc0477ce4450c")
}

fn fit(vram_gb: Option<f64>, model_gb: f64) -> Value {
    match vram_gb {
        None => json!({"status": "unknown",
            "message": "no GPU VRAM reported; CPU inference"}),
        Some(v) if v >= model_gb + 2.0 => json!({"status": "ok",
            "message": format!("{v:.1} GB VRAM fits {model_gb:.1} GB fp16")}),
        Some(v) if v >= 12.0 => json!({"status": "tight",
            "message": format!("{v:.1} GB VRAM is tight for {model_gb:.1} GB")}),
        Some(v) => json!({"status": "too_small",
            "message": format!("{v:.1} GB VRAM is too small for 7B fp16")}),
    }
}

fn tts_voice() -> PathBuf {
    for key in ["JOTNAR_TTS_VOICE", "QWEN_TTS_VOICE"] {
        if let Ok(p) = env::var(key) {
            if !p.is_empty() { return PathBuf::from(p); }
        }
    }
    for p in [
        home().join(".local/share/jotnar-tts/voices/en_US-lessac-medium.onnx"),
        tools::state_home().join("voices/en_US-lessac-medium.onnx"),
    ] {
        if p.is_file() { return p; }
    }
    tools::state_home().join("voices/en_US-lessac-medium.onnx")
}

fn tts_config(voice: &Path) -> PathBuf {
    if let Ok(p) = env::var("JOTNAR_TTS_CONFIG") {
        if !p.is_empty() { return PathBuf::from(p); }
    }
    PathBuf::from(format!("{}.json", voice.display()))
}

fn tts_info() -> Value {
    let voice = tts_voice();
    let config = tts_config(&voice);
    let ready = voice.is_file() && config.is_file();
    #[cfg(feature = "tts")]
    {
        json!({"engine": "piper-rs", "voice": voice.to_string_lossy(),
               "config": config.to_string_lossy(), "ready": ready})
    }
    #[cfg(not(feature = "tts"))]
    {
        json!({"engine": "not built", "voice": voice.to_string_lossy(),
               "config": config.to_string_lossy(), "ready": false,
               "note": "rebuild with --features tts"})
    }
}

fn whisper_model() -> PathBuf {
    if let Ok(p) = env::var("JOTNAR_WHISPER_MODEL") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    for name in ["ggml-small.bin", "ggml-base.bin", "ggml-tiny.bin"] {
        let p = tools::state_home().join("models").join(name);
        if p.is_file() {
            return p;
        }
    }
    tools::state_home().join("models").join("ggml-small.bin")
}

fn stt_info() -> Value {
    let model = whisper_model();
    let exists = model.is_file();
    #[cfg(feature = "stt")]
    {
        json!({"ready": exists, "engine": "whisper-rs",
               "model": model.to_string_lossy(), "exists": exists})
    }
    #[cfg(not(feature = "stt"))]
    {
        json!({"ready": false, "engine": "not built",
               "model": model.to_string_lossy(), "exists": exists,
               "note": "rebuild with --features stt"})
    }
}

fn sandbox_info() -> Value {
    let bwrap = which("bwrap");
    let version = bwrap.as_ref().and_then(|p| {
        run(&p.to_string_lossy(), &["--version"])
    });
    json!({"bwrap": bwrap.as_ref().map(|p| p.to_string_lossy().to_string())
                     .unwrap_or_default(),
           "ready": bwrap.is_some(), "version": version})
}

fn audio_info() -> Value {
    let players: Vec<String> = ["paplay", "pacat", "aplay"].iter()
        .filter(|p| which(p).is_some())
        .map(|p| (*p).to_string())
        .collect();
    let pactl = which("pactl").is_some();
    json!({
        "ready": pactl && !players.is_empty(),
        "default_sink": if pactl { run("pactl", &["get-default-sink"]) } else { None },
        "default_source": if pactl { run("pactl", &["get-default-source"]) } else { None },
        "players": players,
    })
}

fn system_info() -> Value {
    json!({
        "hostname": run("hostname", &[]).unwrap_or_default(),
        "platform": run("uname", &["-srm"]).unwrap_or_default(),
        "arch": std::env::consts::ARCH,
    })
}

pub fn report(model: Option<&str>) -> Value {
    let backend = backend();
    let gpu = match backend.as_str() {
        "cuda" => cuda_gpu(),
        "rocm" => rocm_gpu(),
        _ => None,
    };
    let (gpu_name, vram_gb) = match gpu {
        Some((n, v)) => (Some(n), Some((v * 100.0).round() / 100.0)),
        None => (None, None),
    };
    let device = match backend.as_str() {
        "cuda" | "rocm" => "cuda",
        "mps" => "mps",
        _ => "cpu",
    };
    let mp = model_path(model);
    let exists = mp.exists();
    let size_gb = if exists {
        Some(((dir_size(&mp) as f64 / 1e9) * 100.0).round() / 100.0)
    } else {
        None
    };
    let model_gb = size_gb.unwrap_or(15.2);
    let format = if mp.extension().map(|e| e.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false) { "gguf" } else { "hf" };
    json!({
        "ok": true,
        "version": format!("rust {}", env!("CARGO_PKG_VERSION")),
        "system": system_info(),
        "runtime": {
            "available": true,
            "version": "rust",
            "backend": backend,
            "hip": null,
            "cuda": device == "cuda",
            "mps": device == "mps",
            "device_count": if device == "cuda" { 1 } else { 0 },
            "gpu": gpu_name,
            "vram_gb": vram_gb,
        },
        "device": device,
        "model": {"path": mp.to_string_lossy(), "format": format,
                  "exists": exists, "size_gb": size_gb,
                  "fit": fit(vram_gb, model_gb)},
        "tts": tts_info(),
        "stt": stt_info(),
        "sandbox": sandbox_info(),
        "audio": audio_info(),
    })
}

pub fn render(rep: &Value) {
    let s = &rep["system"];
    let r = &rep["runtime"];
    let m = &rep["model"];
    println!("Jotnar agent doctor ({})", rep["version"].as_str()
        .unwrap_or("?"));
    println!("host      {}  ({})", s["hostname"].as_str().unwrap_or("?"),
             s["platform"].as_str().unwrap_or("?"));
    println!("rust      {}  backend={}  device={}", rep["version"]
        .as_str().unwrap_or("?"), r["backend"].as_str().unwrap_or("?"),
        rep["device"].as_str().unwrap_or("?"));
    match r["gpu"].as_str() {
        Some(g) => println!("gpu       {}  {} GB", g,
            r["vram_gb"].as_f64().map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "?".into())),
        None => println!("gpu       none (backend={})",
                         r["backend"].as_str().unwrap_or("?")),
    }
    println!("model     {}", m["path"].as_str().unwrap_or("?"));
    println!("          format={}  exists={}  size={} GB  fit={}",
             m["format"].as_str().unwrap_or("?"), m["exists"], m["size_gb"],
             m["fit"]["status"].as_str().unwrap_or("?"));
    if m["fit"]["status"].as_str() != Some("ok") {
        println!("          {}", m["fit"]["message"].as_str().unwrap_or(""));
    }
    let t = &rep["tts"];
    match t["note"].as_str() {
        Some(note) => println!("tts       ready={}  {}", t["ready"], note),
        None => println!("tts       ready={}  engine={}  voice={}",
            t["ready"], t["engine"].as_str().unwrap_or("?"),
            Path::new(t["voice"].as_str().unwrap_or(""))
                .file_name().map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "-".into())),
    }
    let st = &rep["stt"];
    match st["note"].as_str() {
        Some(note) => println!("stt       ready={}  {}", st["ready"], note),
        None => println!("stt       ready={}  engine={}  model={}",
            st["ready"], st["engine"].as_str().unwrap_or("?"),
            Path::new(st["model"].as_str().unwrap_or(""))
                .file_name().map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "-".into())),
    }
    let sb = &rep["sandbox"];
    println!("sandbox   bwrap={}  ready={}",
             sb["bwrap"].as_str().unwrap_or("-"), sb["ready"]);
    let a = &rep["audio"];
    println!("audio     sink={}  source={}",
             a["default_sink"].as_str().unwrap_or("-"),
             a["default_source"].as_str().unwrap_or("-"));
    println!("          players={}", a["players"]);
}
