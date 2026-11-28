#!/usr/bin/env python3
"""27B MTP acceptance, like for like (lead li64/li67) + the 046a p-min re-run, in ONE evalq job.

Per variant (measured-best 27B config, only the draft settings change; --fit off, li67):
  n2        MTP n_max 2 (the default, 041a)
  n3        MTP n_max 3 (bigmodel q27-p2 used n=3: 70-92 % on these prompts, Q6_K_XL, original 27B)
  n4-pmin   MTP n_max 4 + --spec-draft-p-min 0.75 (DSpark-style confidence-scheduled length, li60)
Prompts: the three q27-p2 chat prompts (bigmodel/bin/bmtest.py: code, explanation, JSON) + the ae-speed prose
prompt, 256 tokens each, at greedy and at the model card's non-thinking sampling (temp 0.7, top_p 0.8, top_k 20).
Records t/s and draft acceptance per prompt; greedy texts are compared across variants (exact verify must not change
greedy output). Writes state/accept27/result.json. Synthetic prompts only. stdlib only.
"""
import hashlib, json, os, subprocess, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae.rules import Rules          # noqa: E402
from ae.launch import server_argv   # noqa: E402

NAME, PORT = "ae-run", 18295
BASE = f"http://127.0.0.1:{PORT}"
OUT = os.path.join(ROOT, "state", "accept27")
MODEL = "Qwen3.8-27B-UD-Q4_K_XL-048b85"
PROMPTS = {
    "code": "Write a Python function that merges two sorted lists, with a docstring and tests.",
    "explain": "Explain how a B-tree insert works, step by step.",
    "json": "Return a JSON array of five planets with name and radius_km. JSON only.",
    "prose": "Write a detailed, flowing story about a lighthouse keeper. Begin:\n",
}
SAMPLERS = {
    "greedy": {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0},
    "card": {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0},
}
VARIANTS = {
    "n2": {"n_max": 2, "extra": []},
    "n3": {"n_max": 3, "extra": []},
    "n4-pmin": {"n_max": 4, "extra": ["--spec-draft-p-min", "0.75"]},
}


def sh(argv):
    return subprocess.run(argv, capture_output=True, text=True, timeout=120)


def http(path, body=None, timeout=30):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_healthy(deadline_s=900):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        if sh(["docker", "inspect", "-f", "{{.State.Running}}", NAME]).stdout.strip() != "true":
            raise RuntimeError("container exited before healthy")
        try:
            if http("/health", timeout=5).get("status") == "ok":
                return round(time.time() - t0, 1)
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    raise TimeoutError(f"not healthy after {deadline_s} s")


def gen(prompt, sampler, n=256):
    body = {"model": "ae-candidate", "messages": [{"role": "user", "content": prompt}], "max_tokens": n,
            "seed": 42, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}, **SAMPLERS[sampler]}
    d = http("/v1/chat/completions", body, timeout=900)
    t = d.get("timings") or {}
    txt = d["choices"][0]["message"].get("content") or ""
    dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
    return {"tg_tps": round(t.get("predicted_per_second", 0), 2), "tg_n": t.get("predicted_n"),
            "draft_n": dn, "draft_acc": da, "acc": round(da / dn, 3) if dn else None,
            "sha": hashlib.sha256(txt.encode()).hexdigest()[:16], "text": txt[:200]}


def run_variant(rules, vname, v):
    cfg = json.loads(json.dumps(rules.data["measured_best"][MODEL]["config"]))
    cfg["spec"] = {"type": "draft-mtp", "n_max": v["n_max"]}
    argv = server_argv(cfg, rules.images, NAME, PORT, detach=True)
    argv += ["--fit", "off"] + v["extra"]
    out = {"argv": argv, "rows": {}}
    sh(["docker", "rm", "-f", NAME])
    try:
        r = sh(argv)
        if r.returncode:
            raise RuntimeError("docker run failed: " + r.stderr[-500:])
        out["load_s"] = wait_healthy()
        print(vname, "healthy", out["load_s"], flush=True)
        gen("Write one sentence about rivers.", "greedy", 32)            # warm-up (bmtest does the same)
        for s in SAMPLERS:
            for p, txt in PROMPTS.items():
                row = gen(txt, s)
                out["rows"][f"{s}/{p}"] = row
                print(vname, s, p, row["tg_tps"], "t/s acc", row["acc"], flush=True)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        print(vname, "error", out["error"], flush=True)
    finally:
        try:
            lg = sh(["docker", "logs", NAME])
            with open(os.path.join(OUT, f"server-{vname}.log"), "w") as f:
                f.write((lg.stdout + lg.stderr)[-300000:])
        except Exception as e:  # noqa: BLE001
            print("log capture failed", e)
        sh(["docker", "rm", "-f", NAME])
    return out


def summary(res):
    tab = {}
    for vn, v in res["variants"].items():
        for s in SAMPLERS:
            rows = [r for k, r in v.get("rows", {}).items() if k.startswith(s + "/")]
            dn, da = sum(r["draft_n"] for r in rows), sum(r["draft_acc"] for r in rows)
            tab[f"{vn}/{s}"] = {"tps_mean": round(sum(r["tg_tps"] for r in rows) / len(rows), 2) if rows else None,
                                "acc_pooled": round(da / dn, 3) if dn else None,
                                "per_prompt": {k.split("/")[1]: (r["tg_tps"], r["acc"]) for k, r in v["rows"].items()
                                               if k.startswith(s + "/")}}
    base = res["variants"].get("n2", {}).get("rows", {})
    tab["greedy_text_equal_to_n2"] = {vn: all(v.get("rows", {}).get(f"greedy/{p}", {}).get("sha") ==
                                              base.get(f"greedy/{p}", {}).get("sha") for p in PROMPTS)
                                      for vn, v in res["variants"].items()}
    return tab


def main():
    memav = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 1e6
    if memav < 30:
        sys.exit(f"MemAvailable {memav:.1f} GB < 30 GB")
    os.makedirs(OUT, exist_ok=True)
    rules = Rules.load(os.path.join(ROOT, "rules.json"))
    res = {"ts_start": time.time(), "variants": {}}
    for vn, v in VARIANTS.items():
        res["variants"][vn] = run_variant(rules, vn, v)
        with open(os.path.join(OUT, "result.json"), "w") as f:
            json.dump(res, f, indent=1)
    res["summary"] = summary(res)
    res["ts_end"] = time.time()
    with open(os.path.join(OUT, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
