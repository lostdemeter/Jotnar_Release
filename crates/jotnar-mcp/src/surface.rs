//! v3 surface preview.
//!
//! Canonical names, classes and glosses live in `surface_table.rs` (generated).
//! With `JOTNAR_SURFACE=v3`, `ops` exposes only the v3 names and every listing
//! is translated to the legacy spelling before it reaches the engine, so the
//! experiment measures whether the names are understandable — not whether the
//! engine was rewritten.
//!
//! This is a preview: names marked `supported: false` are visible in `ops` but
//! refused with a reason. A refusal is better than a silent fallback.

use serde_json::{json, Value as Json};

pub struct Entry {
    pub name: &'static str,
    pub family: &'static str,
    pub class: &'static str,
    pub gloss: &'static str,
    pub legacy: &'static str,
    pub supported: bool,
}

mod table {
    use super::Entry;
    include!("surface_table.rs");
}

use table::ENTRIES;

pub fn enabled() -> bool {
    matches!(
        std::env::var("JOTNAR_SURFACE"),
        Ok(v) if v.eq_ignore_ascii_case("v3")
    )
}

fn lookup(name: &str) -> Option<&'static Entry> {
    ENTRIES.iter().find(|e| e.name.eq_ignore_ascii_case(name))
}

fn legacy_to_canonical(name: &str) -> Option<&'static str> {
    ENTRIES.iter().find_map(|e| {
        if e.supported
            && !e.legacy.is_empty()
            && !e.legacy.eq_ignore_ascii_case(e.name)
            && e.legacy.eq_ignore_ascii_case(name)
        {
            Some(e.name)
        } else {
            None
        }
    })
}

pub fn ops_json(filter: Option<&str>) -> Json {
    let f = filter.map(|s| s.to_ascii_uppercase());
    let list: Vec<Json> = ENTRIES
        .iter()
        .filter(|e| match &f {
            None => true,
            Some(f) => {
                e.name.contains(f.as_str()) || e.family.to_ascii_uppercase().contains(f.as_str())
            }
        })
        .map(|e| {
            json!({
                "name": e.name,
                "family": e.family,
                "class": e.class,
                "gloss": e.gloss,
                "supported": e.supported,
            })
        })
        .collect();
    json!({
        "count": list.len(),
        "surface": "v3-preview",
        "note": "supported=false names are visible but refused until their signature lands",
        "mnemonics": list,
    })
}

/// Map a name for `explain`: returns (name to look up, canonical name to report).
pub fn explain_lookup(raw: &str) -> Result<(String, Option<String>), String> {
    if !enabled() {
        return Ok((raw.to_string(), None));
    }
    let up = raw.trim().to_ascii_uppercase();
    if let Some(e) = lookup(&up) {
        if !e.supported {
            return Err(format!(
                "`{}` is in the v3 surface but not in the preview yet ({} class). Call `ops`.",
                e.name, e.class
            ));
        }
        let legacy = if e.name == "RESHAPE" { "RESHAPE3" } else { e.legacy };
        if legacy.is_empty() {
            return Err(format!("`{}` has no preview spelling yet", e.name));
        }
        return Ok((legacy.to_string(), Some(e.name.to_string())));
    }
    if let Some(c) = legacy_to_canonical(&up) {
        return Ok((up.clone(), Some(c.to_string())));
    }
    Ok((raw.to_string(), None))
}

fn find_close(s: &str, open: usize) -> Option<usize> {
    let b = s.as_bytes();
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    for (i, &c) in b.iter().enumerate().skip(open) {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            b'"' | b'\'' => quote = Some(c),
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

fn count_args(args: &str) -> usize {
    let b = args.as_bytes();
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let mut n = if args.trim().is_empty() { 0 } else { 1 };
    for &c in b {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            b'"' | b'\'' => quote = Some(c),
            b'(' => depth += 1,
            b')' => depth -= 1,
            b',' if depth == 0 => n += 1,
            _ => {}
        }
    }
    n
}

fn rewrite_call(name: &str, args: &str) -> Result<(String, String), String> {
    let upper = name.to_ascii_uppercase();
    let new_args = prepare_fragment(args)?;
    if let Some(e) = lookup(&upper) {
        if !e.supported {
            return Err(format!(
                "`{}` is in the v3 surface but not in the preview yet ({} class). \
                 Use `ops` to see supported names; this is a signature gap, not a typo.",
                e.name, e.class
            ));
        }
        let target = if e.name == "RESHAPE" {
            match count_args(args) {
                3 => "RESHAPE2",
                4 => "RESHAPE3",
                n => {
                    return Err(format!(
                        "RESHAPE takes 2 or 3 shape arguments in this preview, got {}",
                        n.saturating_sub(1)
                    ))
                }
            }
        } else {
            e.legacy
        };
        if target.is_empty() {
            return Err(format!("`{}` has no preview spelling yet", e.name));
        }
        return Ok((target.to_string(), new_args));
    }
    if let Some(c) = legacy_to_canonical(&upper) {
        return Err(format!(
            "`{upper}` is the legacy spelling; v3 uses `{c}`"
        ));
    }
    Ok((name.to_string(), new_args))
}

fn prepare_fragment(s: &str) -> Result<String, String> {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if c == b'#' {
            out.push_str(&s[i..]);
            break;
        }
        if c == b'"' || c == b'\'' {
            let q = c;
            out.push(c as char);
            i += 1;
            while i < b.len() {
                out.push(b[i] as char);
                i += 1;
                if b[i - 1] == q {
                    break;
                }
            }
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let word = &s[start..i];
            let mut j = i;
            while j < b.len() && b[j].is_ascii_whitespace() && b[j] != b'\n' {
                j += 1;
            }
            if j < b.len() && b[j] == b'(' {
                let close = find_close(s, j)
                    .ok_or_else(|| format!("unclosed '(' after {word}"))?;
                let args = &s[j + 1..close];
                let (new_name, new_args) = rewrite_call(word, args)?;
                out.push_str(&new_name);
                out.push('(');
                out.push_str(&new_args);
                out.push(')');
                i = close + 1;
                continue;
            }
            out.push_str(word);
            continue;
        }
        out.push(c as char);
        i += 1;
    }
    Ok(out)
}

/// Translate a v3 listing to the legacy spelling. Identity when v3 is off.
pub fn prepare(text: &str) -> Result<String, String> {
    if !enabled() {
        return Ok(text.to_string());
    }
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        out.push_str(&prepare_fragment(line)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static LOCK: Mutex<()> = Mutex::new(());

    fn on<T>(f: impl FnOnce() -> T) -> T {
        let _g = LOCK.lock().unwrap();
        std::env::set_var("JOTNAR_SURFACE", "v3");
        let r = f();
        std::env::remove_var("JOTNAR_SURFACE");
        r
    }

    fn off<T>(f: impl FnOnce() -> T) -> T {
        let _g = LOCK.lock().unwrap();
        std::env::remove_var("JOTNAR_SURFACE");
        f()
    }

    #[test]
    fn renames_canonical_names() {
        let s = on(|| prepare("P = MADD(A, B, C)\nQ = SHIFT_LEFT(P, 2)\n").unwrap());
        assert!(s.contains("IMAD(A, B, C)"), "{s}");
        assert!(s.contains("ISHL(P, 2)"), "{s}");
    }

    #[test]
    fn rewrites_nested_calls() {
        let s = on(|| prepare("OUT = ADD(A, MADD(B, C, D))\n").unwrap());
        assert!(s.contains("ADD(A, IMAD(B, C, D))"), "{s}");
    }

    #[test]
    fn reshape_adapts_by_arity() {
        assert!(on(|| prepare("X = RESHAPE(A, 2, 3)\n").unwrap()).contains("RESHAPE2(A, 2, 3)"));
        assert!(on(|| prepare("X = RESHAPE(A, 2, 3, 4)\n").unwrap())
            .contains("RESHAPE3(A, 2, 3, 4)"));
    }

    #[test]
    fn legacy_names_are_refused_with_the_new_one() {
        let e = on(|| prepare("P = IMAD(A, B, C)\n").unwrap_err());
        assert!(e.contains("MADD"), "{e}");
    }

    #[test]
    fn unsupported_is_refused_not_fallen_back() {
        let e = on(|| prepare("P = POOL(A, 2)\n").unwrap_err());
        assert!(e.contains("not in the preview"), "{e}");
    }

    #[test]
    fn identity_when_off() {
        let s = "P = IMAD(A, B, C)\n";
        assert_eq!(off(|| prepare(s).unwrap()), s);
    }
}
