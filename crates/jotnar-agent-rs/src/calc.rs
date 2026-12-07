//! Safe arithmetic expression evaluator for the `calc` tool.
//!
//! Supports numbers, `+ - * / // % **`, parentheses, and unary signs. This
//! mirrors the Python tool's surface (no functions or names).

pub fn eval(expr: &str) -> Result<f64, String> {
    let mut p = Parser { s: expr.as_bytes(), i: 0 };
    let v = p.expr()?;
    p.ws();
    if p.i != p.s.len() {
        return Err(format!("unexpected token at byte {}", p.i));
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && (self.s[self.i] as char).is_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.s.get(self.i).copied()
    }

    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn expr(&mut self) -> Result<f64, String> {
        let mut v = self.term()?;
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.i += 1;
                    v += self.term()?;
                }
                Some(b'-') => {
                    self.i += 1;
                    v -= self.term()?;
                }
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
                    if self.s.get(self.i + 1) == Some(&b'*') {
                        break;
                    }
                    self.i += 1;
                    v *= self.unary()?;
                }
                Some(b'/') => {
                    if self.s.get(self.i + 1) == Some(&b'/') {
                        self.i += 2;
                        let d = self.unary()?;
                        if d == 0.0 {
                            return Err("division by zero".into());
                        }
                        v = (v / d).floor();
                    } else {
                        self.i += 1;
                        let d = self.unary()?;
                        if d == 0.0 {
                            return Err("division by zero".into());
                        }
                        v /= d;
                    }
                }
                Some(b'%') => {
                    self.i += 1;
                    let d = self.unary()?;
                    if d == 0.0 {
                        return Err("modulo by zero".into());
                    }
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
        if self.peek() == Some(b'*') && self.s.get(self.i + 1) == Some(&b'*') {
            self.i += 2;
            let exp = self.unary()?;
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn atom(&mut self) -> Result<f64, String> {
        if self.eat(b'(') {
            let v = self.expr()?;
            if !self.eat(b')') {
                return Err("missing ')'".into());
            }
            return Ok(v);
        }
        let start = self.i;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || c == b'.' {
                self.i += 1;
            } else if c == b'e' || c == b'E' {
                self.i += 1;
                if let Some(s) = self.peek() {
                    if s == b'+' || s == b'-' {
                        self.i += 1;
                    }
                }
            } else {
                break;
            }
        }
        if start == self.i {
            return Err("expected a number".into());
        }
        let text = std::str::from_utf8(&self.s[start..self.i])
            .map_err(|e| e.to_string())?;
        text.parse::<f64>()
            .map_err(|e| format!("bad number {text:?}: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::eval;

    #[test]
    fn precedence_and_power() {
        assert_eq!(eval("(17*3+5)**2").unwrap(), 3136.0);
        assert_eq!(eval("-2**2").unwrap(), -4.0);
        assert_eq!(eval("2**3**2").unwrap(), 512.0);
        assert_eq!(eval("7//2").unwrap(), 3.0);
        assert_eq!(eval("7%4").unwrap(), 3.0);
        assert_eq!(eval("2+3*4").unwrap(), 14.0);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(eval("1+").is_err());
        assert!(eval("(1").is_err());
        assert!(eval("1/0").is_err());
        assert!(eval("abc").is_err());
    }
}
