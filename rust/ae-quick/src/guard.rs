//! Server guard (010c lesson: a foreign listener on the port answered /health and its numbers were recorded as
//! ours). Refuse unless the expected container is running, publishes the URL's port, runs the expected image and
//! model, and the server answering `/props` serves that same model. Ports ae/runner.py `_assert_own_server`.
use serde_json::Value;
use std::process::Command;

#[derive(Debug, Clone)]
pub struct Guarded {
    pub container: String,
    pub image: String,
    pub started_at: String,
    pub args: Vec<String>,
    /// `-m` argument as the container sees it (e.g. /m/dir/model.gguf)
    pub model_arg: String,
}

pub fn docker_inspect(docker: &str, container: &str) -> Result<Value, String> {
    let out = Command::new(docker).args(["inspect", container]).output()
        .map_err(|e| format!("cannot run `{docker} inspect {container}`: {e}"))?;
    if !out.status.success() {
        return Err(format!("container {container} does not exist: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    let v: Value = serde_json::from_slice(&out.stdout).map_err(|e| format!("docker inspect output is not JSON: {e}"))?;
    v.get(0).cloned().ok_or_else(|| format!("docker inspect {container} returned nothing"))
}

fn basename(p: &str) -> &str { p.rsplit('/').next().unwrap_or(p) }

/// Pure decision over the `docker inspect` document, the URL port, the optional expectations and `/props`.
pub fn check(container: &str, insp: &Value, port: u16, want_gguf: Option<&str>, want_image: Option<&str>,
             props: Option<&Value>) -> Result<Guarded, String> {
    if insp["State"]["Running"].as_bool() != Some(true) {
        return Err(format!("container {container} is not running although port {port} answers: foreign server"));
    }
    let image = insp["Config"]["Image"].as_str().unwrap_or("").to_string();
    if let Some(w) = want_image {
        if image != w { return Err(format!("container {container} runs image {image}, expected {w}")); }
    }
    if let Some(binds) = insp["HostConfig"]["PortBindings"].as_object() {
        let ports: Vec<String> = binds.values().filter_map(|v| v.as_array()).flatten()
            .filter_map(|b| b["HostPort"].as_str().map(String::from)).collect();
        if !ports.is_empty() && !ports.contains(&port.to_string()) {
            return Err(format!("container {container} publishes host port(s) {} but the URL port is {port}: foreign server", ports.join(",")));
        }
    }
    let args: Vec<String> = insp["Args"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    let model_arg = args.iter().position(|a| a == "-m" || a == "--model").and_then(|i| args.get(i + 1)).cloned()
        .ok_or_else(|| format!("container {container} has no -m argument; not a llama-server container"))?;
    if let Some(w) = want_gguf {
        if basename(w) != basename(&model_arg) {
            return Err(format!("container {container} serves {model_arg}, expected {w}"));
        }
    }
    if let Some(mp) = props.and_then(|p| p["model_path"].as_str()).filter(|m| !m.is_empty()) {
        if basename(mp) != basename(&model_arg) {
            return Err(format!("server on port {port} serves {mp}, not {model_arg}: foreign server"));
        }
    }
    Ok(Guarded { container: container.into(), image, started_at: insp["State"]["StartedAt"].as_str().unwrap_or("").into(), args, model_arg })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn insp(running: bool, host_port: &str) -> Value {
        json!({"State": {"Running": running, "StartedAt": "t0"}, "Config": {"Image": "img:1"},
               "HostConfig": {"PortBindings": {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": host_port}]}},
               "Args": ["-m", "/m/dir/model-00001-of-00002.gguf", "--port", "8080"]})
    }

    #[test]
    fn accepts_the_expected_server() {
        let g = check("ae-run", &insp(true, "18295"), 18295, Some("model-00001-of-00002.gguf"), Some("img:1"),
                      Some(&json!({"model_path": "/m/dir/model-00001-of-00002.gguf"}))).unwrap();
        assert_eq!(g.model_arg, "/m/dir/model-00001-of-00002.gguf");
        assert!(check("ae-run", &insp(true, "18295"), 18295, None, None, None).is_ok());
    }

    #[test]
    fn refuses_foreign_servers() {
        let e = |r: Result<Guarded, String>| r.unwrap_err();
        assert!(e(check("ae-run", &insp(false, "18295"), 18295, None, None, None)).contains("not running"));
        assert!(e(check("ae-run", &insp(true, "18296"), 18295, None, None, None)).contains("publishes host port"));
        assert!(e(check("ae-run", &insp(true, "18295"), 18295, None, Some("img:2"), None)).contains("expected img:2"));
        assert!(e(check("ae-run", &insp(true, "18295"), 18295, Some("other.gguf"), None, None)).contains("expected other.gguf"));
        assert!(e(check("ae-run", &insp(true, "18295"), 18295, None, None, Some(&json!({"model_path": "/x/fake.gguf"})))).contains("foreign server"));
        assert!(e(check("ae-run", &json!({"State": {"Running": true}, "Args": []}), 1, None, None, None)).contains("no -m"));
    }
}
