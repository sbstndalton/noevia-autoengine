//! Tiny blocking HTTP/1.1 JSON client (plain http only, `Connection: close`, deadline on every request).
use serde_json::Value;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

pub struct Client {
    pub host: String,
    pub port: u16,
}

impl Client {
    pub fn new(base: &str) -> Result<Client, String> {
        let rest = base.strip_prefix("http://").ok_or_else(|| format!("--url must be http://host:port, got {base}"))?;
        let hostport = rest.trim_end_matches('/');
        if hostport.contains('/') { return Err(format!("--url must not carry a path: {base}")); }
        let (host, port) = hostport.rsplit_once(':').ok_or_else(|| format!("--url needs an explicit port: {base}"))?;
        let port: u16 = port.parse().map_err(|_| format!("bad port in --url {base}"))?;
        Ok(Client { host: host.to_string(), port })
    }

    pub fn get(&self, path: &str, timeout: Duration) -> Result<Value, String> {
        self.request("GET", path, None, timeout)
    }

    pub fn post(&self, path: &str, body: &Value, timeout: Duration) -> Result<Value, String> {
        self.request("POST", path, Some(body.to_string()), timeout)
    }

    fn request(&self, method: &str, path: &str, body: Option<String>, timeout: Duration) -> Result<Value, String> {
        let t0 = Instant::now();
        let addr = (self.host.as_str(), self.port).to_socket_addrs().map_err(|e| format!("resolve {}: {e}", self.host))?
            .next().ok_or_else(|| format!("no address for {}", self.host))?;
        let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(10).min(timeout))
            .map_err(|e| format!("connect {}:{}: {e}", self.host, self.port))?;
        s.set_write_timeout(Some(timeout)).ok();
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\nAccept: application/json\r\n", self.host, self.port);
        match &body {
            Some(b) => req.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len())),
            None => req.push_str("\r\n"),
        }
        s.write_all(req.as_bytes()).map_err(|e| format!("send {path}: {e}"))?;
        let mut raw = Vec::new();
        let mut buf = [0u8; 16384];
        loop {
            let left = timeout.checked_sub(t0.elapsed()).ok_or_else(|| format!("{path}: deadline of {} s exceeded", timeout.as_secs()))?;
            s.set_read_timeout(Some(left.max(Duration::from_millis(1)))).ok();
            match s.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => raw.extend_from_slice(&buf[..n]),
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) =>
                    return Err(format!("{path}: no answer within {} s", timeout.as_secs())),
                Err(e) => return Err(format!("read {path}: {e}")),
            }
        }
        parse_response(path, &raw)
    }
}

fn parse_response(path: &str, raw: &[u8]) -> Result<Value, String> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or_else(|| format!("{path}: truncated response"))?;
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line.split_whitespace().nth(1).and_then(|x| x.parse().ok())
        .ok_or_else(|| format!("{path}: bad status line {status_line:?}"))?;
    let mut chunked = false;
    let mut clen: Option<usize> = None;
    for l in lines {
        let l = l.to_ascii_lowercase();
        if let Some(v) = l.strip_prefix("transfer-encoding:") { chunked = v.contains("chunked"); }
        if let Some(v) = l.strip_prefix("content-length:") { clen = v.trim().parse().ok(); }
    }
    let mut body = raw[split + 4..].to_vec();
    if chunked { body = dechunk(&body).ok_or_else(|| format!("{path}: bad chunked body"))?; }
    else if let Some(n) = clen { if body.len() < n { return Err(format!("{path}: body cut short ({} of {n} bytes)", body.len())); } body.truncate(n); }
    let text = String::from_utf8_lossy(&body).to_string();
    if !(200..300).contains(&status) { return Err(format!("{path}: HTTP {status}: {}", text.chars().take(200).collect::<String>())); }
    serde_json::from_str(&text).map_err(|e| format!("{path}: not JSON ({e}): {}", text.chars().take(120).collect::<String>()))
}

fn dechunk(b: &[u8]) -> Option<Vec<u8>> {
    let (mut out, mut i) = (Vec::new(), 0usize);
    loop {
        let eol = b.get(i..)?.windows(2).position(|w| w == b"\r\n")? + i;
        let size = usize::from_str_radix(std::str::from_utf8(&b[i..eol]).ok()?.split(';').next()?.trim(), 16).ok()?;
        i = eol + 2;
        if size == 0 { return Some(out); }
        out.extend_from_slice(b.get(i..i.checked_add(size)?)?);
        i = i.checked_add(size)?.checked_add(2)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_and_plain() {
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\n{\"a\"\r\n5\r\n:1,\"b\r\n3\r\n\":2\r\n1\r\n}\r\n0\r\n\r\n";
        assert_eq!(parse_response("/x", raw).unwrap()["a"], 1);
        let raw = b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\n{\"a\":42}trailing";
        assert_eq!(parse_response("/x", raw).unwrap()["a"], 42);
        // chunk header larger than the data / body ending right after a chunk: clean error, no panic
        assert!(parse_response("/x", b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\n{\"a\"").unwrap_err().contains("bad chunked"));
        assert!(parse_response("/x", b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}").unwrap_err().contains("bad chunked"));
        assert!(parse_response("/x", b"HTTP/1.1 503 X\r\nContent-Length: 2\r\n\r\n{}").unwrap_err().contains("503"));
    }

    #[test]
    fn url_forms() {
        assert_eq!(Client::new("http://127.0.0.1:18295/").unwrap().port, 18295);
        assert!(Client::new("https://x:1").is_err());
        assert!(Client::new("http://x").is_err());
    }
}
