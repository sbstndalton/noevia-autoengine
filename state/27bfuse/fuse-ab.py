#!/usr/bin/env python3
"""r3-27bfuse GPU pass (council r3 item 5 + r1 item 12 + r2 item 6): 27B frozen config, fusion switches 0 vs 1.

usage: fuse-ab.py OUTDIR IMAGE ARM[,ARM...]
arms (one server each, back to back, plan state/iterations/r3fuse-27b-off = the measured_best config):
  off      every r3-27bfuse switch 0 (today's path)
  on       GGML_SYCL_FUSE_RESID2 + GGML_SYCL_FUSE_GATED_NORM + GGML_SYCL_FUSE_GDN_GATHER + LLAMA_RS_SLOT_INPUT = 1
  resid2 / gated / gather / slot   that one switch alone (the bisect if `on` is not identical to `off`)
  *-prof   GGML_SYCL_OP_PROFILE=1 (syncs after every op, slow): warm-up + one 128-token greedy request; the per-op
           table is $B50LINK_OUT/prof-1.tsv, written at exit
Plain arms: warm-up; greedy 3 x 512 (g2 prompts, ignore_eos, return_tokens; MTP n=2 on, so partial accepts and the
catch-up run); acceptance on prose and code (256 greedy each). Container r3fuse-run on 127.0.0.1:18321.
Synthetic prompts only. Every wait has a deadline.
"""
import json, os, subprocess, sys, time, urllib.request

AE = os.path.expanduser("~/noevia-work/autoengine-r3-27bfuse")
sys.path.insert(0, AE)
from ae import launch               # noqa: E402
from ae.bench import g2_prompts      # noqa: E402

NAME, PORT = "r3fuse-run", 18321
CODE = "Write a Python function that merges two sorted lists, with a docstring and tests."
GREEDY = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "seed": 42}
SWITCHES = {"resid2": "GGML_SYCL_FUSE_RESID2", "gated": "GGML_SYCL_FUSE_GATED_NORM",
            "gather": "GGML_SYCL_FUSE_GDN_GATHER", "slot": "LLAMA_RS_SLOT_INPUT"}


def log(*a):
    print(time.strftime("%H:%M:%SZ", time.gmtime()), *a, flush=True)


def sh(args, timeout=120, check=False):
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"{args[:3]} rc={r.returncode}: {r.stderr[-400:]}")
    return r


def rm_wait(deadline=120):
    sh(["docker", "rm", "-f", NAME], 90)
    end = time.time() + deadline
    while time.time() < end:
        if not sh(["docker", "ps", "-aq", "--filter", f"name=^{NAME}$"], 30).stdout.strip():
            return
        time.sleep(2)


def post(path, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def healthy(deadline):
    while time.time() < deadline:
        if sh(["docker", "inspect", "-f", "{{.State.Running}}", NAME], 30).stdout.strip() != "true":
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def completion(prompt, n, timeout=900, **kw):
    body = {"prompt": prompt, "n_predict": n, "ignore_eos": True, "cache_prompt": False, **GREEDY}
    body.update(kw)
    return post("/completion", body, timeout)


def stats(r):
    t = r.get("timings") or {}
    n, acc, ms = t.get("predicted_n") or 0, t.get("draft_n_accepted") or 0, t.get("predicted_ms") or 0
    return {"n": n, "acc": acc, "draft": t.get("draft_n"), "tps": t.get("predicted_per_second"),
            "pass_ms": round(ms / (n - acc), 3) if n - acc > 0 else None,
            "acc_rate": round(acc / t["draft_n"], 4) if t.get("draft_n") else None}


def run_arm(cfg, engines, image, arm, outdir):
    vdir = os.path.join(outdir, arm)
    os.makedirs(vdir, exist_ok=True)
    base, prof = (arm[:-5], True) if arm.endswith("-prof") else (arm, False)
    c = json.loads(json.dumps(cfg))
    eng = json.loads(json.dumps(engines))
    eng[c["image"]]["ref"] = image
    env = dict(c.get("env") or {})
    for k, v in SWITCHES.items():
        env[v] = "1" if base == "on" or base == k else "0"
    if base not in ("on", "off") and base not in SWITCHES:
        raise SystemExit(f"unknown arm {arm}")
    c["env"] = env
    argv = launch.server_argv(c, eng, NAME, PORT, detach=True)
    if prof:
        pdir = os.path.join(vdir, "prof")
        os.makedirs(pdir, exist_ok=True)
        i = argv.index("run") + 1
        argv[i:i] = ["-e", "GGML_SYCL_OP_PROFILE=1", "-e", "B50LINK_OUT=/b50out", "-v", f"{pdir}:/b50out"]
    with open(os.path.join(vdir, "launch.txt"), "w") as f:
        f.write(" ".join(argv) + "\n")
    rm_wait()
    res = {"arm": arm, "image": image, "env": env, "load_start": os.getloadavg()[:3]}
    try:
        sh(argv, 300, check=True)
        if not healthy(time.time() + 600):
            res["error"] = "not healthy"
            return res
        completion("Hello", 8)
        if prof:
            r = completion(g2_prompts(1)[0], 128, timeout=1200)
            res["prof_req"] = stats(r)
            log(arm, res["prof_req"])
            return res
        out = []
        for p in g2_prompts(3):
            r = completion(p, 512, return_tokens=True)
            out.append({"text": r.get("content", ""), "tokens": r.get("tokens"), **stats(r)})
        with open(os.path.join(vdir, "greedy.json"), "w") as f:
            json.dump(out, f)
        res["greedy"] = [{k: o[k] for k in ("n", "acc", "draft", "tps", "pass_ms")} for o in out]
        log(arm, "greedy", res["greedy"])
        res["accept"] = {}
        for name, p in (("prose", g2_prompts(1)[0]), ("code", CODE)):
            res["accept"][name] = stats(completion(p, 256))
        log(arm, "accept", res["accept"])
    except Exception as e:
        res["error"] = repr(e)[:400]
        log("ERROR", arm, res["error"])
    finally:
        res["load_end"] = os.getloadavg()[:3]
        logs = sh(["docker", "logs", "--tail", "20000", NAME], 120)
        txt = logs.stdout + logs.stderr
        with open(os.path.join(vdir, "server.log"), "w") as f:
            f.write(txt)
        res["switch_lines"] = [l.strip() for l in txt.splitlines() if "GGML_SYCL_FUSE_" in l][:6]
        sh(["docker", "stop", "-t", "60", NAME], 120)   # the profile table is written at exit
        rm_wait()
    return res


def main():
    outdir, image, arms = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    os.makedirs(outdir, exist_ok=True)
    plan = json.load(open(os.path.join(AE, "state/iterations/r3fuse-27b-off/plan.json")))
    cfg = plan["models"][0]["config"]
    for arm in arms:
        res = run_arm(cfg, plan["engines"], image, arm, outdir)
        with open(os.path.join(outdir, "results.jsonl"), "a") as f:
            f.write(json.dumps(res) + "\n")
    log("done")


if __name__ == "__main__":
    main()
