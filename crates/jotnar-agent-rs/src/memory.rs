//! JSONL memory with hierarchical epoch summaries (Rust port of MemoryStore).

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::tools::now_utc;

pub struct MemoryStore {
    pub path: PathBuf,
    pub archive_path: PathBuf,
    pub goal: String,
    pub run_id: String,
    next_id: Option<u64>,
}

impl MemoryStore {
    pub fn new(path: PathBuf, goal: &str, archive_path: Option<PathBuf>)
        -> Self {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).ok();
        }
        MemoryStore {
            archive_path: archive_path.unwrap_or_else(|| {
                PathBuf::from(format!("{}.archive", path.display()))
            }),
            path,
            goal: goal.to_string(),
            run_id: now_utc(),
            next_id: None,
        }
    }

    fn read(path: &Path) -> Vec<Value> {
        let mut out = Vec::new();
        if let Ok(text) = fs::read_to_string(path) {
            for (idx, line) in text.lines().enumerate() {
                if let Ok(mut v) = serde_json::from_str::<Value>(line) {
                    if v.get("id").is_none() {
                        v["id"] = json!(idx + 1);
                    }
                    if v.get("level").is_none() {
                        v["level"] = json!(0);
                    }
                    if v.get("data").is_none() {
                        v["data"] = json!({});
                    }
                    out.push(v);
                }
            }
        }
        out
    }

    pub fn load(&self) -> Vec<Value> { Self::read(&self.path) }
    pub fn load_archive(&self) -> Vec<Value> { Self::read(&self.archive_path) }

    fn ensure_id(&mut self) -> u64 {
        if let Some(n) = self.next_id {
            return n;
        }
        let mut max = 0;
        for r in self.load().iter().chain(self.load_archive().iter()) {
            if let Some(id) = r.get("id").and_then(Value::as_u64) {
                max = max.max(id);
            }
        }
        self.next_id = Some(max + 1);
        max + 1
    }

    pub fn append(&mut self, kind: &str, text: &str, data: Option<Value>,
                  level: usize) -> Value {
        let id = self.ensure_id();
        self.next_id = Some(id + 1);
        let rec = json!({
            "id": id, "ts": now_utc(), "run": self.run_id,
            "goal": self.goal, "kind": kind, "level": level,
            "text": text, "data": data.unwrap_or_else(|| json!({})),
        });
        if let Ok(mut f) = OpenOptions::new().create(true).append(true)
            .open(&self.path)
        {
            let _ = writeln!(f, "{}", rec);
        }
        rec
    }

    fn covered_ids(records: &[Value]) -> HashSet<u64> {
        let mut covered = HashSet::new();
        for r in records {
            if r.get("kind").and_then(Value::as_str) == Some("epoch_summary") {
                if let Some(cov) = r.get("data").and_then(|d| d.get("covers"))
                    .and_then(Value::as_array)
                {
                    for x in cov {
                        if let Some(n) = x.as_u64() {
                            covered.insert(n);
                        }
                    }
                }
            }
        }
        covered
    }

    pub fn visible(&self) -> Vec<Value> {
        let records = self.load();
        let covered = Self::covered_ids(&records);
        records.into_iter().filter(|r| {
            !r.get("id").and_then(Value::as_u64)
                .map(|id| covered.contains(&id)).unwrap_or(false)
        }).collect()
    }

    pub fn brief(&self, max_chars: usize, n: usize) -> String {
        let vis = self.visible();
        if vis.is_empty() {
            return String::new();
        }
        let mut highs: Vec<&Value> = vis.iter().filter(|r| {
            r.get("level").and_then(Value::as_u64).unwrap_or(0) >= 1
        }).collect();
        highs.sort_by_key(|r| {
            (r.get("level").and_then(Value::as_u64).unwrap_or(0),
             r.get("id").and_then(Value::as_u64).unwrap_or(0))
        });
        highs.reverse();
        highs.truncate(2);
        let seen: HashSet<u64> = highs.iter().filter_map(|r| {
            r.get("id").and_then(Value::as_u64)
        }).collect();
        let recent: Vec<&Value> = vis.iter().rev().filter(|r| {
            !r.get("id").and_then(Value::as_u64)
                .map(|id| seen.contains(&id)).unwrap_or(false)
        }).take(n).collect();
        let fmt = |r: &Value| {
            let text: String = r.get("text").and_then(Value::as_str)
                .unwrap_or("").chars().take(400).collect();
            format!("- [L{}:{}] {}", r.get("level").and_then(Value::as_u64)
                .unwrap_or(0), r.get("kind").and_then(Value::as_str)
                .unwrap_or("?"), text)
        };
        let high_text = highs.iter().map(|r| fmt(r)).collect::<Vec<_>>()
            .join("\n");
        let budget = max_chars.saturating_sub(high_text.chars().count() + 1);
        let mut recent_text = recent.iter().map(|r| fmt(r))
            .collect::<Vec<_>>().join("\n");
        if recent_text.chars().count() > budget {
            let take: Vec<char> = recent_text.chars().collect();
            let start = take.len().saturating_sub(budget);
            recent_text = take[start..].iter().collect();
        }
        let out = format!("{}\n{}", high_text, recent_text).trim().to_string();
        out.chars().take(max_chars).collect()
    }

    pub fn next_compaction(&self, compact_every: usize,
                           compact_batch: usize, max_level: usize)
        -> Option<(usize, usize, Vec<Value>)> {
        let records = self.load();
        for level in 0..=max_level {
            let sources: Vec<&Value> = records.iter().filter(|r| {
                r.get("level").and_then(Value::as_u64).unwrap_or(0)
                    == level as u64
            }).collect();
            if sources.len() < compact_every {
                continue;
            }
            let mut covered = HashSet::new();
            for r in &records {
                if r.get("kind").and_then(Value::as_str) == Some("epoch_summary")
                    && r.get("data").and_then(|d| d.get("source_level"))
                        .and_then(Value::as_u64) == Some(level as u64)
                {
                    if let Some(cov) = r.get("data").and_then(|d| d.get("covers"))
                        .and_then(Value::as_array)
                    {
                        for x in cov {
                            if let Some(n) = x.as_u64() {
                                covered.insert(n);
                            }
                        }
                    }
                }
            }
            let uncovered: Vec<Value> = sources.iter().filter(|r| {
                !r.get("id").and_then(Value::as_u64)
                    .map(|id| covered.contains(&id)).unwrap_or(false)
            }).map(|r| (*r).clone()).collect();
            if uncovered.len() >= compact_every {
                let target = if level < max_level { level + 1 } else { level };
                return Some((level, target,
                             uncovered.into_iter().take(compact_batch).collect()));
            }
        }
        None
    }

    pub fn prune(&mut self, archive: bool) -> (usize, usize) {
        let records = self.load();
        let covered = Self::covered_ids(&records);
        let keep: Vec<Value> = records.iter().filter(|r| {
            !r.get("id").and_then(Value::as_u64)
                .map(|id| covered.contains(&id)).unwrap_or(false)
        }).cloned().collect();
        let drop: Vec<Value> = records.iter().filter(|r| {
            r.get("id").and_then(Value::as_u64)
                .map(|id| covered.contains(&id)).unwrap_or(false)
        }).cloned().collect();
        if drop.is_empty() {
            return (0, keep.len());
        }
        if archive {
            if let Some(parent) = self.archive_path.parent() {
                fs::create_dir_all(parent).ok();
            }
            if let Ok(mut f) = OpenOptions::new().create(true).append(true)
                .open(&self.archive_path)
            {
                for r in &drop {
                    let mut r2 = r.clone();
                    r2["pruned_at"] = json!(now_utc());
                    let _ = writeln!(f, "{}", r2);
                }
            }
        }
        let tmp = self.path.with_extension("tmp");
        if let Ok(mut f) = fs::File::create(&tmp) {
            for r in &keep {
                let _ = writeln!(f, "{}", r);
            }
        }
        fs::rename(&tmp, &self.path).ok();
        self.next_id = None;
        (drop.len(), keep.len())
    }

    pub fn rotate_archive(&self, max_bytes: u64) -> Option<PathBuf> {
        if !self.archive_path.exists() {
            return None;
        }
        if fs::metadata(&self.archive_path).ok()?.len() < max_bytes {
            return None;
        }
        let mut k = 1;
        loop {
            let dest = PathBuf::from(format!("{}.{}", self.archive_path
                .display(), k));
            if !dest.exists() {
                fs::rename(&self.archive_path, &dest).ok()?;
                return Some(dest);
            }
            k += 1;
        }
    }

    pub fn stats(&self) -> Value {
        let records = self.load();
        let mut levels: BTreeMap<String, usize> = BTreeMap::new();
        for r in &records {
            let k = r.get("level").and_then(Value::as_u64).unwrap_or(0)
                .to_string();
            *levels.entry(k).or_insert(0) += 1;
        }
        let archive = self.load_archive();
        let active_bytes = fs::metadata(&self.path).map(|m| m.len())
            .unwrap_or(0);
        let archive_bytes = fs::metadata(&self.archive_path)
            .map(|m| m.len()).unwrap_or(0);
        json!({"records": records.len(), "levels": levels,
               "epoch_summaries": records.iter().filter(|r| {
                   r.get("kind").and_then(Value::as_str)
                       == Some("epoch_summary")}).count(),
               "active_bytes": active_bytes,
               "archive_records": archive.len(),
               "archive_bytes": archive_bytes,
               "archive_rotations": 0})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp() -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "jotnar-mem-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(
                std::time::UNIX_EPOCH).unwrap().as_nanos()));
        fs::create_dir_all(&p).unwrap();
        p.join("mem.jsonl")
    }

    #[test]
    fn append_brief_and_compact() {
        let path = tmp();
        let mut m = MemoryStore::new(path.clone(), "g", None);
        m.append("cycle_summary", "first", None, 0);
        m.append("cycle_summary", "second", None, 0);
        assert!(m.brief(1500, 12).contains("second"));
        let item = m.next_compaction(2, 1, 1).expect("compaction");
        assert_eq!(item.0, 0);
        assert_eq!(item.1, 1);
        assert_eq!(item.2.len(), 1);
        let rec = item.2[0].clone();
        m.append("epoch_summary", "folded",
                 Some(json!({"source_level": 0, "target_level": 1,
                             "covers": [rec["id"]]})), 1);
        let (dropped, kept) = m.prune(false);
        assert_eq!(dropped, 1);
        assert_eq!(kept, 2);
        let _ = fs::remove_file(&path);
    }
}
