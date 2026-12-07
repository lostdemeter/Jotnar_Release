//! Plot and image tools, implemented with the pure-Rust `image` crate.
//!
//! Plots are 840x540 PNGs (7x4.5 in at 120 dpi) to match the frozen v9/v10
//! tool contract. There is no text rendering (no font dependency); the
//! acceptance checks care about dimensions, pixels, and image operations.

use std::path::Path;

use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage};
use serde_json::{json, Value};

use crate::tools;

pub const PLOT_W: u32 = 840;
pub const PLOT_H: u32 = 540;

fn sanitize(name: &str, fallback: &str) -> String {
    let s: String = name.chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(60).collect();
    if s.is_empty() { fallback.to_string() } else { s }
}

fn stamp() -> String {
    tools::now_utc().replace(':', "-")
}

// ---------------------------------------------------------------- expressions

struct Expr<'a> {
    s: &'a [u8],
    i: usize,
    x: f64,
}

impl<'a> Expr<'a> {
    fn eval(text: &str, x: f64) -> Result<f64, String> {
        let mut p = Expr { s: text.as_bytes(), i: 0, x };
        let v = p.expr()?;
        p.ws();
        if p.i != p.s.len() {
            return Err(format!("unexpected token at byte {}", p.i));
        }
        Ok(v)
    }

    fn ws(&mut self) {
        while self.i < self.s.len()
            && (self.s[self.i] as char).is_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.s.get(self.i).copied()
    }

    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) { self.i += 1; true } else { false }
    }

    fn expr(&mut self) -> Result<f64, String> {
        let mut v = self.term()?;
        loop {
            match self.peek() {
                Some(b'+') => { self.i += 1; v += self.term()?; }
                Some(b'-') => { self.i += 1; v -= self.term()?; }
                _ => break,
            }
        }
        Ok(v)
    }

    fn term(&mut self) -> Result<f64, String> {
        let mut v = self.unary()?;
        loop {
            match self.peek() {
                Some(b'*') => {
                    if self.s.get(self.i + 1) == Some(&b'*') { break; }
                    self.i += 1;
                    v *= self.unary()?;
                }
                Some(b'/') => {
                    self.i += 1;
                    let d = self.unary()?;
                    if d == 0.0 { return Err("division by zero".into()); }
                    v /= d;
                }
                Some(b'%') => {
                    self.i += 1;
                    let d = self.unary()?;
                    if d == 0.0 { return Err("modulo by zero".into()); }
                    v %= d;
                }
                _ => break,
            }
        }
        Ok(v)
    }

    fn unary(&mut self) -> Result<f64, String> {
        if self.eat(b'-') {
            Ok(-self.unary()?)
        } else if self.eat(b'+') {
            self.unary()
        } else {
            self.power()
        }
    }

    fn power(&mut self) -> Result<f64, String> {
        let base = self.atom()?;
        if (self.peek() == Some(b'*') && self.s.get(self.i + 1) == Some(&b'*'))
            || self.peek() == Some(b'^')
        {
            if self.s.get(self.i) == Some(&b'*') { self.i += 2; } else { self.i += 1; }
            let exp = self.unary()?;
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn atom(&mut self) -> Result<f64, String> {
        if self.eat(b'(') {
            let v = self.expr()?;
            if !self.eat(b')') { return Err("missing ')'".into()); }
            return Ok(v);
        }
        if let Some(c) = self.peek() {
            if c.is_ascii_alphabetic() {
                let start = self.i;
                while self.i < self.s.len()
                    && ((self.s[self.i] as char).is_ascii_alphanumeric()
                        || self.s[self.i] == b'_') {
                    self.i += 1;
                }
                let name = std::str::from_utf8(&self.s[start..self.i])
                    .map_err(|e| e.to_string())?.to_string();
                if name == "x" { return Ok(self.x); }
                if name == "pi" { return Ok(std::f64::consts::PI); }
                if name == "e" { return Ok(std::f64::consts::E); }
                if !self.eat(b'(') {
                    return Err(format!("{name} needs parentheses"));
                }
                let arg = self.expr()?;
                if !self.eat(b')') { return Err("missing ')'".into()); }
                return match name.as_str() {
                    "sin" => Ok(arg.sin()),
                    "cos" => Ok(arg.cos()),
                    "tan" => Ok(arg.tan()),
                    "asin" => Ok(arg.asin()),
                    "acos" => Ok(arg.acos()),
                    "atan" => Ok(arg.atan()),
                    "exp" => Ok(arg.exp()),
                    "ln" | "log" => Ok(arg.ln()),
                    "sqrt" => Ok(arg.sqrt()),
                    "abs" => Ok(arg.abs()),
                    "floor" => Ok(arg.floor()),
                    "ceil" => Ok(arg.ceil()),
                    "round" => Ok(arg.round()),
                    other => Err(format!("unknown function {other}")),
                };
            }
        }
        let start = self.i;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || c == b'.' {
                self.i += 1;
            } else if c == b'e' || c == b'E' {
                self.i += 1;
                if let Some(s) = self.peek() {
                    if s == b'+' || s == b'-' { self.i += 1; }
                }
            } else {
                break;
            }
        }
        if start == self.i {
            return Err("expected a number or x".into());
        }
        std::str::from_utf8(&self.s[start..self.i])
            .map_err(|e| e.to_string())?
            .parse::<f64>()
            .map_err(|e| format!("bad number: {e}"))
    }
}

// ------------------------------------------------------------------- drawing

fn draw_line(img: &mut RgbImage, x0: i32, y0: i32, x1: i32, y1: i32,
             c: Rgb<u8>) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let (mut x0, mut y0, x1, y1) = (x0, y0, x1, y1);
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        if x0 >= 0 && y0 >= 0 && x0 < w && y0 < h {
            img.put_pixel(x0 as u32, y0 as u32, c);
        }
        if x0 == x1 && y0 == y1 { break; }
        let e2 = 2 * err;
        if e2 >= dy { err += dy; x0 += sx; }
        if e2 <= dx { err += dx; y0 += sy; }
    }
}

fn fill_rect(img: &mut RgbImage, x0: i32, y0: i32, x1: i32, y1: i32,
             c: Rgb<u8>) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    for y in y0.max(0)..=y1.min(h - 1) {
        for x in x0.max(0)..=x1.min(w - 1) {
            img.put_pixel(x as u32, y as u32, c);
        }
    }
}

/// Render a series to `path` at 840x540.
pub fn render_plot(path: &Path, xs: &[f64], ys: &[f64], kind: &str)
    -> Result<(), String> {
    if xs.is_empty() || xs.len() != ys.len() {
        return Err("equal-length non-empty x and y arrays are required".into());
    }
    let (w, h) = (PLOT_W as i32, PLOT_H as i32);
    let (left, right, top, bottom) = (60, 20, 20, 50);
    let mut img = RgbImage::from_pixel(PLOT_W, PLOT_H, Rgb([255, 255, 255]));

    let xmin = xs.iter().cloned().fold(f64::INFINITY, f64::min);
    let xmax = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ymin = ys.iter().cloned().fold(f64::INFINITY, f64::min);
    let ymax = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let (mut xmin, mut xmax) = (xmin, xmax);
    let (mut ymin, mut ymax) = (ymin, ymax);
    if !xmin.is_finite() || !xmax.is_finite() || !ymin.is_finite()
        || !ymax.is_finite() {
        return Err("non-finite values in plot data".into());
    }
    if xmax == xmin { xmin -= 1.0; xmax += 1.0; }
    if ymax == ymin { ymin -= 1.0; ymax += 1.0; }
    let (pw, ph) = (w - left - right, h - top - bottom);
    let mx = |x: f64| left as f64
        + (x - xmin) / (xmax - xmin) * pw as f64;
    let my = |y: f64| (h - bottom) as f64
        - (y - ymin) / (ymax - ymin) * ph as f64;

    let grid = Rgb([225, 225, 225]);
    for k in 0..=4 {
        let gx = left + pw * k / 4;
        draw_line(&mut img, gx, top, gx, h - bottom, grid);
        let gy = top + ph * k / 4;
        draw_line(&mut img, left, gy, w - right, gy, grid);
    }
    let axis = Rgb([70, 70, 70]);
    draw_line(&mut img, left, top, left, h - bottom, axis);
    draw_line(&mut img, left, h - bottom, w - right, h - bottom, axis);

    let color = Rgb([30, 90, 200]);
    match kind {
        "bar" => {
            let zero = if ymin <= 0.0 && ymax >= 0.0 { 0.0 } else { ymin };
            let bw = (pw as f64 / xs.len() as f64 * 0.6).max(1.0) as i32;
            for (x, y) in xs.iter().zip(ys.iter()) {
                let px = mx(*x) as i32;
                let y0 = my(zero) as i32;
                let y1 = my(*y) as i32;
                fill_rect(&mut img, px - bw / 2, y0.min(y1),
                          px + bw / 2, y0.max(y1), color);
            }
        }
        "scatter" => {
            for (x, y) in xs.iter().zip(ys.iter()) {
                let px = mx(*x) as i32;
                let py = my(*y) as i32;
                fill_rect(&mut img, px - 1, py - 1, px + 1, py + 1, color);
            }
        }
        _ => {
            for i in 1..xs.len() {
                draw_line(&mut img, mx(xs[i - 1]) as i32, my(ys[i - 1]) as i32,
                          mx(xs[i]) as i32, my(ys[i]) as i32, color);
            }
        }
    }
    img.save(path).map_err(|e| format!("save {}: {e}", path.display()))
}

// ---------------------------------------------------------------------- tools

pub fn plot(args: &Value) -> Value {
    let kind = args.get("kind").and_then(Value::as_str)
        .unwrap_or("line").to_lowercase();
    if !["line", "bar", "scatter"].contains(&kind.as_str()) {
        return json!({"ok": false,
            "error": "kind must be line, bar, or scatter"});
    }
    let (xs, ys) = if let Some(expr) = args.get("expr").and_then(Value::as_str) {
        let xmin = args.get("x_min").and_then(Value::as_f64).unwrap_or(0.0);
        let xmax = args.get("x_max").and_then(Value::as_f64).unwrap_or(10.0);
        let steps = args.get("steps").and_then(Value::as_u64).unwrap_or(100) as usize;
        if steps < 1 || steps > 10_000 {
            return json!({"ok": false, "error": "steps must be 1..10000"});
        }
        if xmax <= xmin {
            return json!({"ok": false, "error": "x_max must exceed x_min"});
        }
        let mut xs = Vec::with_capacity(steps);
        let mut ys = Vec::with_capacity(steps);
        for i in 0..steps {
            let x = if steps > 1 {
                xmin + (xmax - xmin) * i as f64 / (steps - 1) as f64
            } else { xmin };
            match Expr::eval(expr, x) {
                Ok(y) => { xs.push(x); ys.push(y); }
                Err(e) => return json!({"ok": false,
                    "error": format!("expr: {e}")}),
            }
        }
        (xs, ys)
    } else {
        let get = |k: &str| -> Option<Vec<f64>> {
            args.get(k).and_then(Value::as_array).map(|a| {
                a.iter().filter_map(Value::as_f64).collect()
            })
        };
        match (get("x"), get("y")) {
            (Some(xs), Some(ys)) if !xs.is_empty() && xs.len() == ys.len() => {
                if xs.len() > 10_000 {
                    return json!({"ok": false, "error": "too many points"});
                }
                (xs, ys)
            }
            _ => return json!({"ok": false,
                "error": "provide expr or equal-length x and y arrays"}),
        }
    };

    let root = tools::plot_root();
    let name = sanitize(args.get("name").and_then(Value::as_str)
        .unwrap_or("plot"), "plot");
    let path = root.join(format!("{}_{}.png", stamp(), name));
    if let Err(e) = render_plot(&path, &xs, &ys, &kind) {
        return json!({"ok": false, "error": e});
    }
    tools::set_last_artifact(&path.to_string_lossy());
    let xmin = xs.iter().cloned().fold(f64::INFINITY, f64::min);
    let xmax = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ymin = ys.iter().cloned().fold(f64::INFINITY, f64::min);
    let ymax = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    json!({"ok": true, "path": path.to_string_lossy(), "kind": kind,
           "points": xs.len(), "x_range": [xmin, xmax],
           "y_range": [ymin, ymax]})
}

fn sobel(img: &DynamicImage) -> GrayImage {
    let l = img.to_luma8();
    let (w, h) = l.dimensions();
    let mut out = GrayImage::new(w, h);
    if w < 3 || h < 3 { return out; }
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let p = |dx: i32, dy: i32| -> f64 {
                l.get_pixel((x as i32 + dx) as u32, (y as i32 + dy) as u32)[0]
                    as f64
            };
            let gx = -p(-1, -1) + p(1, -1) - 2.0 * p(-1, 0)
                + 2.0 * p(1, 0) - p(-1, 1) + p(1, 1);
            let gy = -p(-1, -1) - 2.0 * p(0, -1) - p(1, -1)
                + p(-1, 1) + 2.0 * p(0, 1) + p(1, 1);
            let mag = (gx * gx + gy * gy).sqrt().min(255.0) as u8;
            out.put_pixel(x, y, Luma([mag]));
        }
    }
    out
}

fn mode_name(img: &DynamicImage) -> &'static str {
    match img.color() {
        image::ColorType::L8 => "L",
        image::ColorType::La8 => "LA",
        image::ColorType::Rgb8 => "RGB",
        image::ColorType::Rgba8 => "RGBA",
        _ => "RGB",
    }
}

pub fn image(args: &Value) -> Value {
    let op = args.get("op").and_then(Value::as_str)
        .unwrap_or("info").to_lowercase();
    let root = tools::plot_root();
    let roots = [root.clone(), tools::workspace_root()];
    let raw = args.get("input_path").and_then(Value::as_str)
        .filter(|s| !s.is_empty() && *s != "last")
        .map(str::to_string)
        .or_else(tools::last_artifact);
    let raw = match raw {
        Some(p) => p,
        None => return json!({"ok": false,
            "error": "no input image; create a plot first or pass input_path"}),
    };
    let inp = match tools::resolve_read(&raw, &roots) {
        Ok(p) => p,
        Err(e) => return json!({"ok": false, "error": e}),
    };
    let img = match image::open(&inp) {
        Ok(i) => i,
        Err(e) => return json!({"ok": false,
            "error": format!("open {}: {e}", inp.display())}),
    };

    let out = match op.as_str() {
        "info" => img,
        "grayscale" => img.grayscale(),
        "edges" => DynamicImage::ImageLuma8(sobel(&img)),
        "blur" => {
            let r = args.get("radius").and_then(Value::as_f64).unwrap_or(2.0)
                as f32;
            let rgba = img.to_rgba8();
            DynamicImage::ImageRgba8(
                image::imageops::blur(&rgba, r.max(0.0)))
        }
        "resize" => {
            let w = args.get("width").and_then(Value::as_u64)
                .unwrap_or((img.width() / 2).max(1) as u64) as u32;
            let h = args.get("height").and_then(Value::as_u64)
                .unwrap_or((img.height() / 2).max(1) as u64) as u32;
            if !(1..=4096).contains(&w) || !(1..=4096).contains(&h) {
                return json!({"ok": false, "error": "resize bounds 1..4096"});
            }
            img.resize_exact(w, h, image::imageops::FilterType::Lanczos3)
        }
        "crop" => {
            let b = args.get("box").and_then(Value::as_array);
            let vals: Vec<i64> = b.map(|a| a.iter()
                .filter_map(Value::as_i64).collect()).unwrap_or_default();
            if vals.len() != 4 {
                return json!({"ok": false,
                    "error": "crop needs box [left, top, right, bottom]"});
            }
            let (l, t, r, bo) = (vals[0], vals[1], vals[2], vals[3]);
            let x = l.max(0) as u32;
            let y = t.max(0) as u32;
            let w = (r - l).max(1) as u32;
            let h = (bo - t).max(1) as u32;
            let rgba = img.to_rgba8();
            DynamicImage::ImageRgba8(
                image::imageops::crop_imm(&rgba, x, y, w, h).to_image())
        }
        "rotate" => {
            let d = args.get("degrees").and_then(Value::as_f64).unwrap_or(90.0);
            let d = (d.round() as i64).rem_euclid(360);
            match d {
                90 => img.rotate90(),
                180 => img.rotate180(),
                270 => img.rotate270(),
                _ => return json!({"ok": false,
                    "error": "rotate supports 90, 180, 270"}),
            }
        }
        "threshold" => {
            let t = args.get("threshold").and_then(Value::as_u64).unwrap_or(128)
                as u8;
            let mut l = img.to_luma8();
            for p in l.pixels_mut() {
                p[0] = if p[0] >= t { 255 } else { 0 };
            }
            DynamicImage::ImageLuma8(l)
        }
        other => return json!({"ok": false,
            "error": format!("unknown image op {other:?}")}),
    };

    let out_path = if op == "info" {
        inp.clone()
    } else {
        let name = sanitize(args.get("name").and_then(Value::as_str)
            .unwrap_or("image"), "image");
        let p = root.join(format!("{}_{}_{}.png", stamp(), name, op));
        if let Err(e) = out.save(&p) {
            return json!({"ok": false,
                "error": format!("save {}: {e}", p.display())});
        }
        p
    };
    tools::set_last_artifact(&out_path.to_string_lossy());

    let luma = out.to_luma8();
    let sum: u64 = luma.pixels().map(|p| p[0] as u64).sum();
    let mean = if luma.pixels().len() > 0 {
        (sum as f64 / luma.pixels().len() as f64 * 100.0).round() / 100.0
    } else { 0.0 };
    json!({"ok": true, "op": op, "path": out_path.to_string_lossy(),
           "width": out.width(), "height": out.height(),
           "mode": mode_name(&out), "mean": mean})
}
