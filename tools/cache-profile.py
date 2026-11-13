#!/usr/bin/env python3
"""b50-cache: one Flash-Next run on the InferSSD SYCL tier that records the decode routing trace (AE_EXPERT_TRACE)
and the sink's per-layer profile, then runs a fixed synthetic prompt mix (chat, code, long context) and a 4K decode
probe. Offline harness (stdlib only, runs inside an evalq job); the runtime path is the image's Rust/C++ code.

usage: cache-profile.py RUN.json OUTDIR
RUN.json = {"image": {"ref": ..., "tool": "/app/inferssd-server"}, "config": <planner config>, "profile": bool,
            "bench": bool, "mix": bool}
Guards (same as ae iter-run): pre-flight (reserve + 8 GB + plan), MemWatchdog at the 18 GB reserve, docker --memory,
--ssd-host-budget-mib in the config, swapchk.sh start/end (SWAPPED = failed run), containers removed by exact name.
"""
import gzip
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AE)
from ae import bench, runner  # noqa: E402
from ae.launch import server_argv  # noqa: E402
from ae.rules import Rules  # noqa: E402

SWAPCHK = os.path.expanduser("~/noevia-work/evals/bin/swapchk.sh")
PROFILE_KEYS = ("token", "layer", "experts", "total_us", "compute_wall_us", "wait_io_us", "other_wall_us",
                "io_job_wall_us", "io_wait_wall_us", "io_credit_wait_wall_us", "up_gate_us", "down_reduce_us")

CHAT = [
    "Plan a three-day walking trip through a mountain region for a QA tester named QA-Robin: daily routes, meals, "
    "and what to pack. Be detailed.",
    "Explain, for a curious teenager, how the printing press changed Europe between 1450 and 1600.",
    "Write a friendly but firm email from QA-Sam to a landlord asking for a broken heater to be repaired this week.",
    "Compare three ways to keep bread fresh at home and recommend one, with reasons.",
]
CODE = [
    "Write a Rust function that parses a CSV line with quoted fields into a Vec<String>, with unit tests.",
    "Write a SQL schema for a small library (books, members, loans) and three example queries with explanations.",
    "Write a bash script that rotates log files in a directory, keeping the newest five, with comments.",
]
WORDS = ("amber quiet northern hidden golden modest crooked silver patient ancient river harbour market library "
         "garden bridge orchard station workshop village mountain valley lantern kettle compass ledger window meadow "
         "granary tower repaired stood changed served filled kept painted appeared").split()


def log(m):
    print(time.strftime("%H:%M:%S ") + m, flush=True)


def post(base, path, body, timeout=1800):
    r = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.load(f)


def metrics(base):
    m = {}
    for line in urllib.request.urlopen(base + "/metrics", timeout=10).read().decode().splitlines():
        k = re.match(r"^llamacpp:(\w+) ([0-9.e+-]+)$", line)
        if k:
            m[k.group(1)] = float(k.group(2))
    return m


def synth(base, n_tok, rnd):
    s = " ".join(rnd.choice(WORDS) for _ in range(int(n_tok * 1.3)))
    while True:
        n = len(post(base, "/tokenize", {"content": s})["tokens"])
        if n <= n_tok:
            return s
        s = s[:int(len(s) * n_tok / n * 0.995)]


class LogFilter(threading.Thread):
    """Server stdout+stderr -> server.log, except [kimi_cpu_sink_profile] lines, which become one TSV row each."""

    def __init__(self, pipe, log_path, tsv_path):
        super().__init__(daemon=True)
        self.pipe, self.lf, self.tf = pipe, open(log_path, "w"), open(tsv_path, "w")
        self.tf.write("\t".join(("phase",) + PROFILE_KEYS) + "\n")
        self.rows = 0

    def run(self):
        for raw in iter(self.pipe.readline, b""):
            line = raw.decode(errors="replace")
            if line.startswith("[kimi_cpu_sink_profile] "):
                try:
                    d = json.loads(line[len("[kimi_cpu_sink_profile] "):])
                    self.tf.write("\t".join([str(d.get("phase"))] + [str(d.get(k, "")) for k in PROFILE_KEYS]) + "\n")
                    self.rows += 1
                    continue
                except ValueError:
                    pass
            self.lf.write(line)
        self.lf.close()
        self.tf.close()


def chat(base, name, prompt, n, out):
    t = time.time()
    d = post(base, "/v1/chat/completions", {"model": "ae-candidate", "temperature": 0, "max_tokens": n,
                                            "messages": [{"role": "user", "content": prompt}]})
    tm = d.get("timings", {})
    r = {"name": name, "wall_s": round(time.time() - t, 1), "prompt_n": tm.get("prompt_n"),
         "tg_n": tm.get("predicted_n"), "tg_tps": round(tm.get("predicted_per_second", 0), 2),
         "pp_tps": round(tm.get("prompt_per_second", 0), 1),
         "content": (d["choices"][0]["message"].get("content") or "")[:160]}
    log(json.dumps(r))
    out.append(r)
    return r


def main():
    spec = json.load(open(sys.argv[1]))
    outdir = sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    tdir = os.path.join(outdir, "trace")
    shutil.rmtree(tdir, ignore_errors=True)
    os.makedirs(tdir)
    os.chmod(tdir, 0o777)
    cfg = dict(spec["config"])
    cfg["env"] = dict(cfg.get("env") or {})
    cfg["mounts"] = list(cfg.get("mounts") or []) + [f"{tdir}:/ae/trace"]
    if spec.get("trace", True):
        cfg["env"]["AE_EXPERT_TRACE"] = "/ae/trace/trace.bin"
    if spec.get("profile"):
        cfg["env"]["INFERSSD_DEBUG"] = "profile,mrc"
        cfg["extra_args"] = list(cfg.get("extra_args") or []) + ["--ssd-telemetry", "/ae/trace/telemetry.jsonl"]
    images = {cfg["image"]: spec["image"]}
    rules = Rules.load(os.path.join(AE, "rules.json"))
    ok, why = runner.preflight(rules, float(cfg.get("planned_host_gb") or 0.0))
    log("preflight: " + why)
    res = {"spec": spec, "config": cfg, "preflight": why, "runs": []}
    if not ok:
        res["error"] = "preflight: " + why
        json.dump(res, open(os.path.join(outdir, "result.json"), "w"), indent=1)
        return 2
    runner.remove_container(runner.SERVER)
    runner._assert_port_free(runner.PORT)
    argv = server_argv(cfg, images, runner.SERVER, runner.PORT, alias="ae-candidate")
    open(os.path.join(outdir, "launch.txt"), "w").write(" ".join(argv) + "\n")
    res["argv"] = argv
    runner._install_signal_cleanup()
    subprocess.run([SWAPCHK, "start", os.path.join(outdir, "swap.txt"), runner.SERVER], check=False)
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    filt = LogFilter(p.stdout, os.path.join(outdir, "server.log"), os.path.join(outdir, "profile.tsv"))
    filt.start()
    wd = runner.MemWatchdog([runner.SERVER], floor_gb=float(os.environ.get("AE_MEM_FLOOR_GB", 18))).__enter__()
    swap0 = runner.swap_in_pages()
    base = f"http://127.0.0.1:{runner.PORT}"
    marks = []

    def mark(name):
        tb = os.path.join(tdir, "trace.bin")
        try:  # host CPU load at each phase: other sessions' builds share the sink's cores (run-to-run noise)
            load = [float(x) for x in open("/proc/loadavg").read().split()[:3]]
        except OSError:
            load = None
        marks.append({"name": name, "t": time.time(), "trace_bytes": os.path.getsize(tb) if os.path.exists(tb) else 0,
                      "profile_rows": filt.rows, "loadavg": load})

    try:
        c = bench.Client(base)
        res["load_s"] = round(c.wait_healthy(1500, alive=lambda: p.poll() is None), 1)
        log(f"healthy after {res['load_s']} s")
        runner._assert_own_server(c, cfg)
        if spec.get("bench", True):
            mark("bench")
            res["loadavg_start"] = marks[-1]["loadavg"]
            res["bench"] = bench.measure_openai(base, log=log, tiered=True, slow=False)
        if spec.get("mix", True):
            rnd = random.Random(11)
            # the bench's decode probe (ae/bench.py measure_openai, decode 0), for comparison with 015's tg
            oc = bench.OpenAIClient(base)
            for i in range(2):
                oc.chat_stream(bench.synth_text(40, 900 + i), 32, ignore_eos=True)
            mark("story")
            r = oc.chat_stream(f"Write a long, detailed story about {bench._TOPICS[0]}.", 256, ignore_eos=True)
            res["story_tg"] = r.get("tg")
            log(f"story decode: {r.get('tg')} t/s wall ({r.get('completion_tokens')} tokens)")
            for i, q in enumerate(CHAT):
                mark(f"chat{i}")
                chat(base, f"chat{i}", q, 384, res["runs"])
            for i, q in enumerate(CODE):
                mark(f"code{i}")
                chat(base, f"code{i}", q, 384, res["runs"])
            for i in range(2):
                mark(f"long{i}")
                doc = synth(base, 3400, rnd)
                chat(base, f"long{i}", doc + "\n\nSummarise the text above in five bullet points, then list every "
                     "place name it mentions.", 256, res["runs"])
        if spec.get("fill4k", True):
            rnd = random.Random(12)
            # the 4K probe (newmodels/scripts/speed4k.py protocol): /metrics deltas of the second, warm request
            n4k = int(spec.get("fill4k_n", 2))  # 1 cold + (n - 1) warm requests
            for i in range(1, n4k + 1):
                mark(f"fill4k_{i}")
                prompt = synth(base, 4096 - 136, rnd)
                m0, t = metrics(base), time.time()
                d = post(base, "/completion", {"prompt": prompt, "n_predict": 128, "temperature": 0,
                                               "cache_prompt": False, "ignore_eos": True})
                m1, tm = metrics(base), d.get("timings", {})
                dl = lambda k: m1.get(k, 0) - m0.get(k, 0)  # noqa: E731
                r = {"name": f"fill4k_{i}", "wall_s": round(time.time() - t, 1), "prompt_n": tm.get("prompt_n"),
                     "tg_n": tm.get("predicted_n"),
                     "metrics_pp_tps": round(dl("prompt_tokens_total") / max(dl("prompt_seconds_total"), 1e-9), 1),
                     "metrics_tg_tps": round(dl("tokens_predicted_total") /
                                             max(dl("tokens_predicted_seconds_total"), 1e-9), 2),
                     "timings_tg_tps": round(tm.get("predicted_per_second", 0), 2)}
                log(json.dumps(r))
                res["runs"].append(r)
            probes = [r for r in res["runs"] if r["name"].startswith("fill4k_")]
            warm = sorted(r["metrics_tg_tps"] for r in probes[1:]) or [probes[0]["metrics_tg_tps"]]
            res["tg4k"] = warm[len(warm) // 2]  # median of the warm requests
            res["tg4k_all"] = [r["metrics_tg_tps"] for r in probes]
            res["pp4k"] = probes[-1]["metrics_pp_tps"]
            res["tg4k_cold"] = probes[0]["metrics_tg_tps"]
        mark("end")
    except Exception as e:  # noqa: BLE001 - recorded, run fails
        res["error"] = f"{type(e).__name__}: {e}"
        log("error: " + res["error"])
    finally:
        res["marks"] = marks
        res["ram_peak_gb"] = runner.container_mem_peak_gb(runner.SERVER)
        res["vram_fdinfo_gib"] = runner.vram_fdinfo_gib(runner.SERVER)
        wd.__exit__()
        res["host_mem_min_gb"] = round(wd.min_gb, 1)
        res["swap_in_mb"] = round((runner.swap_in_pages() - swap0) * 4096 / 2**20, 1)
        if wd.tripped:
            res["error"] = wd.tripped
        try:
            runner.docker("stop", "-t", "30", runner.SERVER, timeout=90)
        except subprocess.TimeoutExpired:
            pass
        runner.remove_container(runner.SERVER)
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
        filt.join(timeout=30)
        subprocess.run([SWAPCHK, "end", os.path.join(outdir, "swap.txt")], check=False)
        try:
            res["swapchk"] = open(os.path.join(outdir, "swap.txt")).read().split()
        except OSError:
            pass
        for name in ("telemetry.jsonl",):
            f = os.path.join(tdir, name)
            try:  # written by the container's root user, mode 0600: may be unreadable here
                if os.path.exists(f) and os.path.getsize(f) > 0:
                    with open(f, "rb") as a, gzip.open(f + ".gz", "wb") as b:
                        shutil.copyfileobj(a, b)
                    os.remove(f)
            except OSError as e:
                log(f"telemetry not compressed: {e}")
        with open(os.path.join(outdir, "server.log"), errors="replace") as f:
            res["log"] = runner.parse_server_log(f.read())
        json.dump(res, open(os.path.join(outdir, "result.json"), "w"), indent=1, default=str)
        log(f"done: tg4k={res.get('tg4k')} bench_tg={(res.get('bench') or {}).get('tg')} error={res.get('error')}")
    return 0 if not res.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
