//! Exclusive run-directory locks.
//!
//! `JOTNAR_OUT` is shared, and a run is named by the caller. Two concurrent
//! `certify` calls with the same name must not write the same directory. The
//! lock is advisory and released automatically when the process exits, so a
//! crash cannot leave a permanent stale lock.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use fs2::FileExt;

pub struct RunLock {
    file: File,
    #[allow(dead_code)] // retained for diagnostics; the lock itself is the contract
    pub path: PathBuf,
}

impl Drop for RunLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Take an exclusive advisory lock on `<dir>/.lock`.
pub fn acquire(dir: &Path, tool: &str) -> Result<RunLock, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let path = dir.join(".lock");
    let mut file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(&path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?;

    if let Err(_e) = file.try_lock_exclusive() {
        let mut info = String::new();
        let _ = file.read_to_string(&mut info);
        let info = info.trim();
        let who = if info.is_empty() {
            "unknown holder".to_string()
        } else {
            info.to_string()
        };
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("<run>");
        return Err(format!(
            "{tool}: run '{name}' is already active ({who}); use a different name or wait"
        ));
    }

    file.set_len(0).map_err(|e| e.to_string())?;
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    writeln!(
        file,
        "pid={} started={} tool={tool}",
        std::process::id(),
        jotnar_lab::model::now_iso()
    )
    .map_err(|e| e.to_string())?;
    file.flush().map_err(|e| e.to_string())?;

    Ok(RunLock { file, path })
}
