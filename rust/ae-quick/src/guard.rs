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
    /// see `fingerprint`
    pub fingerprint: String,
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

/// What the guard expects/tolerates (all from the command line).
#[derive(Debug, Clone, Default)]
pub struct GuardOpts {
    pub want_gguf: Option<String>,
    pub want_image: Option<String>,
    /// container uses host networking (no published port bindings): skip the port-binding check
    pub allow_host_network: bool,
    /// `/props` must have answered and match the container's `-m` (off with --no-props-check)
    pub require_props: bool,
}

fn host_ip_matches(host_ip: &str, url_host: &str) -> bool {
    if matches!(host_ip, "" | "0.0.0.0" | "::") { return true; }
    let norm = |h: &str| if h.eq_ignore_ascii_case("localhost") { "127.0.0.1".to_string() } else { h.to_string() };
    norm(host_ip) == norm(url_host)
}

/// Everything in `docker inspect` that changes what the server computes, beyond the image tag: the image ID, env,
/// entrypoint, devices, memory limit and bind-mount sources. Deterministic (serde_json maps are sorted).
pub fn fingerprint(insp: &Value) -> String {
    let mut env: Vec<String> = insp["Config"]["Env"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    env.sort();
    let mut mounts: Vec<String> = insp["Mounts"].as_array().map(|a| a.iter().filter_map(|m| m["Source"].as_str().map(String::from)).collect()).unwrap_or_default();
    mounts.sort();
    serde_json::json!({"image_id": insp["Image"], "env": env, "path": insp["Path"],
        "devices": insp["HostConfig"]["Devices"], "memory": insp["HostConfig"]["Memory"], "mounts": mounts}).to_string()
}

/// Pure decision over the `docker inspect` document, the URL host/port, the expectations and `/props`.
pub fn check(container: &str, insp: &Value, host: &str, port: u16, props: Option<&Value>, g: &GuardOpts) -> Result<Guarded, String> {
    if insp["State"]["Running"].as_bool() != Some(true) {
        return Err(format!("container {container} is not running although port {port} answers: foreign server"));
    }
    let image = insp["Config"]["Image"].as_str().unwrap_or("").to_string();
    if let Some(w) = &g.want_image {
        if &image != w { return Err(format!("container {container} runs image {image}, expected {w}")); }
    }
    if !g.allow_host_network {
        let binds: Vec<(String, String)> = insp["HostConfig"]["PortBindings"].as_object().map(|o| {
            o.values().filter_map(|v| v.as_array()).flatten()
                .map(|b| (b["HostIp"].as_str().unwrap_or("").to_string(), b["HostPort"].as_str().unwrap_or("").to_string())).collect()
        }).unwrap_or_default();
        let mine: Vec<&(String, String)> = binds.iter().filter(|b| b.1 == port.to_string()).collect();
        if mine.is_empty() {
            let have: Vec<&str> = binds.iter().map(|b| b.1.as_str()).collect();
            return Err(format!("container {container} publishes no binding for host port {port} (published: [{}]): foreign server \
                (use --allow-host-network for a host-networked container)", have.join(",")));
        }
        if !mine.iter().any(|b| host_ip_matches(&b.0, host)) {
            let ips: Vec<&str> = mine.iter().map(|b| b.0.as_str()).collect();
            return Err(format!("container {container} binds port {port} on {} but the URL host is {host}: foreign server", ips.join(",")));
        }
    }
    let args: Vec<String> = insp["Args"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    let model_arg = args.iter().position(|a| a == "-m" || a == "--model").and_then(|i| args.get(i + 1)).cloned()
        .ok_or_else(|| format!("container {container} has no -m argument; not a llama-server container"))?;
    if let Some(w) = &g.want_gguf {
        if basename(w) != basename(&model_arg) {
            return Err(format!("container {container} serves {model_arg}, expected {w}"));
        }
    }
    match props.and_then(|p| p["model_path"].as_str()).filter(|m| !m.is_empty()) {
        Some(mp) => {
            if basename(mp) != basename(&model_arg) {
                return Err(format!("server on port {port} serves {mp}, not {model_arg}: foreign server"));
            }
        }
        None if g.require_props => {
            return Err(format!("/props did not report a model_path on port {port}, cannot verify the server (use --no-props-check to accept)"));
        }
        None => {}
    }
    Ok(Guarded { container: container.into(), image, started_at: insp["State"]["StartedAt"].as_str().unwrap_or("").into(), args, model_arg,
                 fingerprint: fingerprint(insp) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn insp(running: bool, host_port: &str) -> Value {
        json!({"State": {"Running": running, "StartedAt": "t0"}, "Config": {"Image": "img:1", "Env": ["B=2", "A=1"]}, "Image": "sha256:aaa",
               "Path": "/app/llama-server", "Mounts": [{"Source": "/srv/noevia-models"}],
               "HostConfig": {"PortBindings": {"8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": host_port}]}, "Memory": 0, "Devices": []},
               "Args": ["-m", "/m/dir/model-00001-of-00002.gguf", "--port", "8080"]})
    }
    fn go(i: &Value, host: &str, port: u16, props: Option<&Value>, g: &GuardOpts) -> Result<Guarded, String> { check("ae-run", i, host, port, props, g) }
    fn strict() -> GuardOpts { GuardOpts { require_props: true, ..Default::default() } }

    #[test]
    fn accepts_the_expected_server() {
        let p = json!({"model_path": "/m/dir/model-00001-of-00002.gguf"});
        let g = GuardOpts { want_gguf: Some("model-00001-of-00002.gguf".into()), want_image: Some("img:1".into()), require_props: true, ..Default::default() };
        assert_eq!(go(&insp(true, "18295"), "127.0.0.1", 18295, Some(&p), &g).unwrap().model_arg, "/m/dir/model-00001-of-00002.gguf");
        assert!(go(&insp(true, "18295"), "localhost", 18295, None, &GuardOpts::default()).is_ok());
    }

    #[test]
    fn refuses_foreign_servers() {
        let e = |r: Result<Guarded, String>| r.unwrap_err();
        let d = GuardOpts::default();
        assert!(e(go(&insp(false, "18295"), "127.0.0.1", 18295, None, &d)).contains("not running"));
        assert!(e(go(&insp(true, "18296"), "127.0.0.1", 18295, None, &d)).contains("no binding for host port"));
        let img = GuardOpts { want_image: Some("img:2".into()), ..Default::default() };
        assert!(e(go(&insp(true, "18295"), "127.0.0.1", 18295, None, &img)).contains("expected img:2"));
        let gg = GuardOpts { want_gguf: Some("other.gguf".into()), ..Default::default() };
        assert!(e(go(&insp(true, "18295"), "127.0.0.1", 18295, None, &gg)).contains("expected other.gguf"));
        assert!(e(go(&insp(true, "18295"), "127.0.0.1", 18295, Some(&json!({"model_path": "/x/fake.gguf"})), &d)).contains("foreign server"));
        assert!(e(go(&json!({"State": {"Running": true}, "Args": []}), "127.0.0.1", 1, None, &GuardOpts { allow_host_network: true, ..Default::default() })).contains("no -m"));
    }

    #[test]
    fn no_published_ports_refused_unless_host_network() {
        let mut i = insp(true, "18295");
        i["HostConfig"]["PortBindings"] = json!({});
        assert!(go(&i, "127.0.0.1", 18295, None, &GuardOpts::default()).unwrap_err().contains("no binding"));
        i["HostConfig"].as_object_mut().unwrap().remove("PortBindings");
        assert!(go(&i, "127.0.0.1", 18295, None, &GuardOpts::default()).is_err());
        assert!(go(&i, "127.0.0.1", 18295, None, &GuardOpts { allow_host_network: true, ..Default::default() }).is_ok());
    }

    #[test]
    fn host_ip_must_match_url_host() {
        let mut i = insp(true, "18295");
        assert!(go(&i, "10.69.0.133", 18295, None, &GuardOpts::default()).unwrap_err().contains("URL host"));
        i["HostConfig"]["PortBindings"]["8080/tcp"][0]["HostIp"] = json!("0.0.0.0");
        assert!(go(&i, "10.69.0.133", 18295, None, &GuardOpts::default()).is_ok());
        i["HostConfig"]["PortBindings"]["8080/tcp"][0]["HostIp"] = json!("10.69.0.133");
        assert!(go(&i, "10.69.0.133", 18295, None, &GuardOpts::default()).is_ok());
        assert!(go(&i, "127.0.0.1", 18295, None, &GuardOpts::default()).is_err());
    }

    #[test]
    fn missing_props_refused_unless_opted_out() {
        let i = insp(true, "18295");
        assert!(go(&i, "127.0.0.1", 18295, None, &strict()).unwrap_err().contains("/props"));
        assert!(go(&i, "127.0.0.1", 18295, Some(&json!({})), &strict()).unwrap_err().contains("/props"));
        assert!(go(&i, "127.0.0.1", 18295, None, &GuardOpts::default()).is_ok());
    }

    #[test]
    fn fingerprint_sees_image_id_env_devices_memory_mounts() {
        let base = fingerprint(&insp(true, "18295"));
        assert_eq!(base, fingerprint(&insp(true, "18295")));
        let tweak = |f: &dyn Fn(&mut Value)| { let mut i = insp(true, "18295"); f(&mut i); fingerprint(&i) };
        assert_ne!(base, tweak(&|i| i["Image"] = json!("sha256:bbb")));
        assert_ne!(base, tweak(&|i| i["Config"]["Env"] = json!(["A=1", "B=3"])));
        assert_ne!(base, tweak(&|i| i["Path"] = json!("/app/other")));
        assert_ne!(base, tweak(&|i| i["HostConfig"]["Devices"] = json!([{"PathOnHost": "/dev/kfd"}])));
        assert_ne!(base, tweak(&|i| i["HostConfig"]["Memory"] = json!(1_000_000)));
        assert_ne!(base, tweak(&|i| i["Mounts"] = json!([{"Source": "/elsewhere"}])));
        // env order does not matter
        assert_eq!(base, tweak(&|i| i["Config"]["Env"] = json!(["A=1", "B=2"])));
    }
}
