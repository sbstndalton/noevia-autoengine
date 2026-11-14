"""Unit tests for the Stage 0 harness work: C1 run records, ae iter-abab, the S0.5 sizing table, RESULTS-PHASE1.md
(run: ~/bin/devrun python3 -m unittest discover -s tests -p 'test_c1.py')."""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ae import c1, iterate, sizing                                    # noqa: E402
from ae.gguf import read_gguf                                         # noqa: E402
from ae.model import GiB, profile_from_gguf                           # noqa: E402
from ae.store import model_key                                        # noqa: E402
from test_core import tiny_moe                                        # noqa: E402

_spec = importlib.util.spec_from_file_location("results_phase1", os.path.join(ROOT, "tools", "results_phase1.py"))
results_phase1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(results_phase1)


def w(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


class TestRunRecord(unittest.TestCase):
    def test_majflt_parsers(self):
        # comm may hold spaces and parentheses: field 12 is the 10th token after the closing paren
        self.assertEqual(c1.majflt_from_stat("42 (llama (srv) x) S 1 2 3 4 5 6 700 8 9 10 11"), 9)
        self.assertIsNone(c1.majflt_from_stat("garbage"))
        self.assertEqual(c1.majflt_from_memstat("anon 5\npgfault 99\npgmajfault 1234\npswpin 0\n"), 1234)
        self.assertIsNone(c1.majflt_from_memstat("anon 5\n"))

    def test_meminfo_and_loadavg(self):
        d = tempfile.mkdtemp()
        w(os.path.join(d, "mi"), "MemTotal: 64000000 kB\nMemFree: 1048576 kB\nMemAvailable: 20971520 kB\n"
                                 "Cached: 10485760 kB\nSwapFree: 2097152 kB\n")
        w(os.path.join(d, "la"), "1.50 2.25 3.00 1/200 999\n")
        mi = c1.meminfo(os.path.join(d, "mi"))
        self.assertEqual((mi["MemAvailable_gb"], mi["Cached_gb"], mi["SwapFree_gb"]), (20.0, 10.0, 2.0))
        self.assertEqual(c1.loadavg(os.path.join(d, "la")), [1.5, 2.25, 3.0])
        self.assertIsNone(c1.loadavg(os.path.join(d, "nope")))

    def test_server_majflt_uses_cgroup_then_pid(self):
        docker = lambda *a: "abc123 4242"                             # noqa: E731
        with mock.patch("builtins.open", side_effect=OSError):
            self.assertIsNone(c1.server_majflt("ae-run", docker))     # neither readable
        self.assertIsNone(c1.server_majflt("ae-run", mock.Mock(side_effect=OSError)))

    def test_previous_job_and_model(self):
        ev = tempfile.mkdtemp()
        w(os.path.join(ev, "logs", "evalq.log"),
          "2026-11-13T20:00:00Z [evalq] START 0042-0470-autoengine-iter-045a-x timeout=7200s\n"
          "2026-11-13T20:10:00Z [evalq] DONE 0042-0470-autoengine-iter-045a-x rc=0 600s\n"
          "2026-11-13T20:10:01Z [evalq] START 0042-0501-b50-sonnet-harness-run timeout=7200s\n")
        w(os.path.join(ev, "done", "0042-0470-autoengine-iter-045a-x.job"),
          "#!/bin/bash\ncd /x && python3 -m ae.cli iter-run 045a-x\n")
        ae = tempfile.mkdtemp()
        w(os.path.join(ae, "state", "iterations", "045a-x", "plan.json"),
          json.dumps({"models": [{"gguf": "m/Qwen-Flash-00001-of-00002.gguf"}]}))
        with mock.patch.object(c1, "AE_ROOT", ae), mock.patch.object(c1.job_model, "__defaults__", (ev, ae)):
            pj = c1.previous_job(evals=ev)
        self.assertEqual(pj["job"], "0042-0470-autoengine-iter-045a-x")
        self.assertEqual(pj["current"], "0042-0501-b50-sonnet-harness-run")
        self.assertEqual(pj["model"], "Qwen-Flash-00001-of-00002.gguf")
        self.assertEqual(c1.previous_job(os.path.join(ev, "no-log"))["job"], None)

    def test_mincore_sees_cached_pages_and_ranges(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "f.bin")
        with open(p, "wb") as f:
            f.write(os.urandom(64 * 4096))
        with open(p, "rb") as f:                                       # read it: it is in the page cache now
            f.read()
        res, tot = c1.mincore_ranges(p)
        self.assertEqual(tot, 64 * 4096)
        self.assertGreater(res, 0)
        r2, t2 = c1.mincore_ranges(p, [(0, 4096), (8192, 4096)])
        self.assertEqual(t2, 2 * 4096)
        self.assertLessEqual(r2, t2)
        os.posix_fadvise(os.open(p, os.O_RDONLY), 0, 0, os.POSIX_FADV_DONTNEED)
        self.assertLess(c1.mincore_ranges(p)[0], res + 1)

    def test_residency_by_class_on_a_gguf(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "qa-tiny.gguf")
        tiny_moe(p, n_layers=4, n_expert=8)
        with open(p, "rb") as f:
            f.read()
        r = c1.residency(p)
        self.assertNotIn("error", r)
        self.assertEqual(r["file"]["bytes"], os.path.getsize(p))
        self.assertIn(r["file"]["via"], ("fincore", "mincore"))
        cl = r["classes"]
        self.assertIn("cpu_experts", cl)
        self.assertIn("cpu_lookup", cl)                                            # token_embd rows
        self.assertIn("dense", cl)
        self.assertGreater(cl["cpu_experts"]["bytes"], 0)
        self.assertGreaterEqual(cl["cpu_experts"]["fraction"], 0.0)
        self.assertLessEqual(cl["cpu_experts"]["fraction"], 1.0)
        self.assertIn("error", c1.residency(os.path.join(d, "missing.gguf")))      # recorded, never raised

    def test_residency_splits_cpu_and_gpu_experts_by_n_cpu_moe(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "qa-tiny.gguf")
        tiny_moe(p, n_layers=4, n_expert=8, mtp=0)
        per_layer = 2 * 256 * 512 * 8 * 2
        cl = c1.residency(p, n_cpu_moe=3)["classes"]
        self.assertAlmostEqual(cl["cpu_experts"]["bytes"], 3 * per_layer, delta=3 * 2 * 4096)    # page-rounded
        self.assertAlmostEqual(cl["gpu_experts"]["bytes"], per_layer, delta=2 * 4096)
        self.assertNotIn("gpu_experts", c1.residency(p)["classes"])                              # no n_cpu_moe: all host-side

    def test_cachectl_hook_is_optional_and_attached_raw(self):
        d = tempfile.mkdtemp()
        with mock.patch.dict(os.environ, {"AE_CACHECTL": os.path.join(d, "none")}), mock.patch.object(c1, "AE_ROOT", d):
            self.assertIsNone(c1.cachectl_bin())
            self.assertIsNone(c1.cachectl_raw(["faults", "--pid", "1"]))
        exe = os.path.join(d, "cachectl")
        w(exe, '#!/bin/sh\necho \'{"total": {"fraction": 0.5}}\'\n')
        os.chmod(exe, 0o755)
        with mock.patch.dict(os.environ, {"AE_CACHECTL": exe}):
            self.assertEqual(c1.cachectl_raw(["residency"]), {"total": {"fraction": 0.5}})
            with mock.patch.object(c1, "residency", return_value={"file": {}}):
                self.assertEqual(c1._snap("/x/m.gguf", "", True)["cachectl_residency"], {"total": {"fraction": 0.5}})

    def test_docker_args_reach_docker_run(self):
        from ae import launch
        cfg = {"devices": [0], "env": {"A": "1"}, "docker_args": ["--ulimit", "memlock=-1:-1"], "mem_limit_gb": 31}
        with mock.patch.object(launch, "render_gid", return_value="44"):
            argv = launch.docker_prefix(cfg, "ae-run")
        i = argv.index("--ulimit")
        self.assertEqual(argv[i + 1], "memlock=-1:-1")
        with mock.patch.object(launch, "render_gid", return_value="44"):
            self.assertNotIn("--ulimit", launch.docker_prefix(dict(cfg, docker_args=None), "ae-run"))

    def _record(self, scope, w0, w1):
        seq = iter([w0, w1])
        with mock.patch.object(c1, "previous_job", return_value={"job": "j", "model": "m"}), \
                mock.patch.object(c1, "residency", return_value={"file": {"fraction": 0.5}}), \
                mock.patch.object(c1, "server_majflt", side_effect=lambda *a: next(seq, None)) as sm:
            rr = c1.RunRecord("/x/m.gguf", "ae-run", scope)
            sm.side_effect = lambda *a: next(seq, None)
            rr.window_start()
            return rr.finish()

    def test_cache_unstable_only_in_scope(self):
        rec = self._record(True, 100, 160)
        self.assertEqual(rec["majflt_window"], 60)
        self.assertTrue(rec["cache_unstable"])
        self.assertEqual(rec["previous_job"]["job"], "j")
        for k in ("before_load", "window_start", "window_end"):
            self.assertIn("MemAvailable_gb", rec[k]) if c1.meminfo() else None
            self.assertIn("loadavg", rec[k])
        self.assertFalse(self._record(False, 100, 160)["cache_unstable"])          # 27B: rules 4-6 only
        self.assertFalse(self._record(True, 100, 100)["cache_unstable"])
        self.assertIsNone(self._record(True, None, None)["majflt_window"])         # unreadable: no claim of stability
        self.assertIn("CACHE-UNSTABLE", c1.summary_line(self._record(True, 1, 9)))
        self.assertEqual(c1.summary_line(None), "no C1 record")

    def test_noise_is_pcore_busy_minus_own_container(self):
        stat = "cpu  1 1 1 1 1 0 0 0 0 0\n" + "".join(
            f"cpu{i} {{u}} 0 0 {{i}} 0 0 0 0 0 0\n" for i in range(24))
        def mk(u, idle):
            return stat.format(u=u, i=idle)
        with tempfile.TemporaryDirectory() as d:
            p0, p1 = os.path.join(d, "s0"), os.path.join(d, "s1")
            open(p0, "w").write(mk(100, 1000)); open(p1, "w").write(mk(300, 1100))
            cpus = c1.cpu_list("0-15")
            self.assertEqual(cpus, list(range(16)))
            self.assertEqual(c1.cpu_list("0-1,4"), [0, 1, 4])
            b0, b1 = c1.cpu_busy_jiffies(cpus, p0), c1.cpu_busy_jiffies(cpus, p1)
            self.assertEqual(b1[0] - b0[0], 16 * 200)
            self.assertIsNone(c1.cpu_busy_jiffies([0, 99], p0))              # a missing CPU: unmeasurable
        # 16 x 200 jiffies over 2 s at HZ 100 = 16 busy cores; the container used 15 s of CPU: noise 8.5
        self.assertEqual(c1.noise_cores(b0, b1, 0, 15_000_000, 2.0, 16, hz=100), 8.5)
        self.assertEqual(c1.noise_cores(b0, b1, 0, 40_000_000, 2.0, 16, hz=100), 0.0)   # clamped
        self.assertEqual(c1.noise_cores(b0, b1, None, None, 2.0, 16, hz=100), 16.0)     # no container: all busy
        self.assertIsNone(c1.noise_cores(None, b1, 0, 1, 2.0, 16))

    def test_noisy_follows_noise_not_load(self):
        def rec_with(noise):
            with mock.patch.object(c1, "noise_cores", return_value=noise), \
                    mock.patch.object(c1, "loadavg", return_value=[17.0, 9.0, 5.0]):
                return self._record(False, 100, 100)
        r = rec_with(0.4)                     # high load (own -t 16 + E-core build) but little other P-core work
        self.assertFalse(r["noisy"])
        self.assertEqual(r["load_max_window"], 17.0)
        self.assertIn("noise 0.4 cores", c1.summary_line(r))
        self.assertNotIn("NOISY", c1.summary_line(r))
        r = rec_with(2.3)
        self.assertTrue(r["noisy"])
        self.assertIn("NOISY", c1.summary_line(r))
        self.assertFalse(rec_with(None)["noisy"])                                    # unmeasurable: not claimed

    def test_sampler_catches_a_load_spike_for_the_log(self):
        vals = iter([[1.0]] * 2 + [[12.0]] * 50)
        with mock.patch.object(c1, "LOAD_SAMPLE_S", 0.01), \
                mock.patch.object(c1, "loadavg", side_effect=lambda *a: next(vals, [1.0])), \
                mock.patch.object(c1, "previous_job", return_value={"job": "j"}), \
                mock.patch.object(c1, "residency", return_value={}), \
                mock.patch.object(c1, "server_majflt", return_value=None), \
                mock.patch.object(c1, "container_cpu_usec", return_value=None):
            rr = c1.RunRecord("/x/m.gguf", "ae-run", False)
            rr.window_start()
            import time as _t
            _t.sleep(0.2)
            rec = rr.finish()
        self.assertEqual(rec["load_max_window"], 12.0)
        self.assertIn("noise_cores", rec)

def run(tg, tg4k, pp, **kw):
    return dict({"yardstick": "ae-speed-v1", "tg": tg, "tg_4k": tg4k, "pp": pp}, **kw)


class TestAbabVerdict(unittest.TestCase):
    V = staticmethod(iterate.abab_verdict)

    def test_better_needs_both_b_above_both_a_and_mean_over_gate(self):
        r = self.V([run(10, 10, 100), run(11, 11, 100), run(10, 10.2, 100), run(11, 11.1, 100)])
        self.assertEqual(r["verdict"], "better")
        self.assertTrue(r["pairs_agree"])
        self.assertGreater(r["mean_diff"], 0.03)
        self.assertEqual(r["metric"], "tg_4k")

    def test_pairs_disagree_is_neutral(self):
        # B1 beats A1 but B2 loses to A2: the pairs disagree
        r = self.V([run(10, 10, 100), run(12, 12, 100), run(10, 11, 100), run(10, 10.5, 100)])
        self.assertEqual(r["verdict"], "neutral")
        self.assertFalse(r["pairs_agree"])

    def test_one_b_run_not_above_the_slower_a_run_is_neutral(self):
        # means differ by > 3 % but A2 (11.5) beats B1 (11.0): "both B beat both A" fails
        r = self.V([run(1, 10, 1), run(1, 11, 1), run(1, 11.5, 1), run(1, 13, 1)])
        self.assertEqual(r["verdict"], "neutral")

    def test_inside_the_gate_is_neutral(self):
        r = self.V([run(1, 10, 1), run(1, 10.2, 1), run(1, 10, 1), run(1, 10.25, 1)])
        self.assertEqual(r["verdict"], "neutral")

    def test_worse_is_the_mirror(self):
        r = self.V([run(1, 11, 1), run(1, 10, 1), run(1, 11.2, 1), run(1, 10.1, 1)])
        self.assertEqual(r["verdict"], "worse")

    def test_invalid_runs(self):
        good = [run(1, 10, 1), run(1, 11, 1), run(1, 10, 1), run(1, 11, 1)]
        self.assertEqual(self.V(good[:3])["verdict"], "invalid")
        self.assertEqual(self.V(good[:3] + [run(1, 11, 1, error="boom")])["verdict"], "invalid")
        self.assertEqual(self.V(good[:3] + [run(1, None, 1)])["verdict"], "invalid")
        self.assertEqual(self.V(good[:3] + [run(1, 11, 1, draft=True)])["verdict"], "invalid")

    def test_cache_unstable_run_supports_no_claim(self):
        r = self.V([run(1, 10, 1), run(1, 20, 1), run(1, 10, 1, c1={"cache_unstable": True}), run(1, 20, 1)])
        self.assertEqual(r["verdict"], "cache-unstable")

    def test_noisy_run_supports_no_claim(self):
        r = self.V([run(1, 10, 1), run(1, 20, 1, c1={"noisy": True, "noise_cores": 2.4, "load_max_window": 8.2}),
                    run(1, 10, 1), run(1, 20, 1)])
        self.assertEqual(r["verdict"], "noisy")
        self.assertEqual((r["load_max"], r["noise_cores"]), ([None, 8.2, None, None], [None, 2.4, None, None]))
        quiet = [run(1, 10, 1, c1={"noisy": False, "load_max_window": 2.0}), run(1, 20, 1), run(1, 10, 1), run(1, 20, 1)]
        self.assertEqual(self.V(quiet)["verdict"], "better")

    def test_metric_and_secondary_regressions(self):
        runs = [run(10, 10, 100), run(9, 11, 80), run(10, 10, 100), run(9, 11, 80)]
        r = self.V(runs)
        self.assertEqual(r["verdict"], "better")
        self.assertEqual(set(r["regressions"]), {"tg", "pp"})                       # G1 "short/prefill not worse than -3 %"
        self.assertEqual(self.V(runs, metric="tg")["verdict"], "worse")


class TestRunAbab(unittest.TestCase):
    G = "models/qa/QA-Absent-Q4_0.gguf"

    def setUp(self):
        self.ae = tempfile.mkdtemp(prefix="qa-abab-")
        r = iterate.Rules(json.loads(json.dumps(iterate.Rules.load(os.path.join(ROOT, "rules.json")).data)),
                          os.path.join(self.ae, "rules.json"))
        r.data.pop("measured_best", None)
        r.save()
        old = iterate.AE, iterate.MODELS_ROOT
        iterate.AE, iterate.MODELS_ROOT = self.ae, os.path.join(self.ae, "models")
        os.makedirs(os.path.join(self.ae, "models", "models", "qa"))
        tiny_moe(os.path.join(self.ae, "models", self.G), n_layers=4, n_expert=8)
        self.addCleanup(lambda: setattr(iterate, "AE", old[0]) or setattr(iterate, "MODELS_ROOT", old[1]))
        self.rules_img = "ae-llama"
        from ae import qgate                     # G2 taken as passed here; tests/test_qgate.py covers the gate
        g = mock.patch.object(qgate, "g2_pass", return_value={"step": "qa", "cand": "qa"})
        g.start()
        self.addCleanup(g.stop)
        for step, ncm in (("s-a", 42), ("s-b", 30)):
            cfg = {"engine": "llamacpp", "image": "ae-llama", "gguf": self.G, "devices": [0, 1], "n_cpu_moe": ncm,
                   "split_mode": "layer", "spec": {"type": "draft-mtp", "n_max": 2}, "env": {}}
            d = os.path.join(self.ae, "state", "iterations", step)
            w(os.path.join(d, "plan.json"), json.dumps({
                "step": step, "engine": "ae-llama", "feature": "f", "note": "", "engines": {"ae-llama": {"ref": iterate.Rules.load(os.path.join(ROOT, "rules.json")).images["ae-llama"]["ref"]}},
                "models": [{"slot": "qa", "gguf": self.G, "predicted_tg": None, "config": cfg}]}))
            w(os.path.join(d, "decision.json"), json.dumps({"rows": [
                {"slot": "qa", "model": model_key(self.G), "quality": {"pass": True}}]}))

    def run_it(self, speeds):
        """speeds: tg_4k per call in order A1, B1, A2, B2."""
        calls = []
        seq = iter(speeds)

        def fake_run(cfg, images, cdir, tiered, predicted_tg=None, **kw):
            calls.append((cfg["n_cpu_moe"], tiered, os.path.basename(cdir)))
            v = next(seq)
            return run(v, v, 100.0, smoke={"score": 9}, c1={"cache_unstable": False, "majflt_window": 0})

        from ae import runner
        with mock.patch.object(runner, "run_server_candidate", fake_run), \
                mock.patch.object(runner, "preflight", return_value=(True, "")), \
                mock.patch.object(runner, "log", lambda *a: None):
            rep = iterate.run_abab("s-a", "s-b")
        return rep, calls

    def test_runs_a_b_a_b_in_one_job_and_writes_the_verdict(self):
        rep, calls = self.run_it([10.0, 11.0, 10.1, 11.2])
        self.assertEqual([c[0] for c in calls], [42, 30, 42, 30])                   # A, B, A, B
        self.assertEqual([c[2] for c in calls], ["A1", "B1", "A2", "B2"])
        self.assertTrue(all(c[1] for c in calls))                                   # ncm > 0: host-RAM scope (C1)
        row = rep["models"][0]
        self.assertEqual(row["verdict"], "better")
        self.assertEqual([u["tag"] for u in row["runs"]], ["A1", "B1", "A2", "B2"])
        saved = json.load(open(os.path.join(self.ae, "state", "iterations", iterate.abab_step_name("s-a", "s-b"), "abab.json")))
        self.assertEqual(saved["models"][0]["verdict"], "better")
        text = iterate.format_abab(rep)
        self.assertIn("BETTER", text)
        self.assertIn("A1:", text)

    def test_better_verdict_supplies_two_confirming_runs_to_measured_best(self):
        rep, _ = self.run_it([10.0, 11.0, 10.1, 11.2])
        mb = iterate.Rules.load(os.path.join(self.ae, "rules.json")).measured_best
        e = mb[model_key(self.G)]
        self.assertEqual(e["config"]["n_cpu_moe"], 30)                              # B is the new best
        self.assertEqual(e["measured"]["confirming_runs"], 2)
        self.assertEqual(rep["models"][0]["learned"], 1)

    def test_neutral_verdict_teaches_nothing(self):
        rep, _ = self.run_it([10.0, 10.1, 10.0, 10.1])
        self.assertEqual(rep["models"][0]["verdict"], "neutral")
        rules = iterate.Rules.load(os.path.join(self.ae, "rules.json"))
        self.assertNotIn(model_key(self.G), rules.measured_best)
        self.assertNotIn(model_key(self.G), rules.data.get("measured_best_pending", {}))

    def test_rerun_resumes_from_saved_runs(self):
        self.run_it([10.0, 11.0, 10.1, 11.2])
        _, calls = self.run_it([])                                                  # all four saved: no server launched
        self.assertEqual(calls, [])

    def test_pre_commands_run_before_each_run_and_are_recorded(self):
        log = os.path.join(self.ae, "pre.log")
        iterate.plan_abab("s-a", "s-b", pre_a=f"echo A >> {log}; echo warmA", pre_b=f"echo B >> {log}; exit 3")
        rep, _ = self.run_it([10.0, 11.0, 10.1, 11.2])
        self.assertEqual(open(log).read().split(), ["A", "B", "A", "B"])           # one pre per run, in run order
        d = os.path.join(self.ae, "state", "iterations", iterate.abab_step_name("s-a", "s-b"))
        a1 = json.load(open(os.path.join(d, f"{model_key(self.G)}.A1.json")))
        b1 = json.load(open(os.path.join(d, f"{model_key(self.G)}.B1.json")))
        self.assertEqual((a1["pre_state"]["rc"], a1["pre_state"]["out"].strip()), (0, "warmA"))
        self.assertEqual(b1["pre_state"]["rc"], 3)                                  # a failed pre is recorded, not fatal
        self.assertEqual(rep["models"][0]["verdict"], "better")

    def test_plan_requires_a_shared_model(self):
        p = iterate.plan_abab("s-a", "s-b")
        self.assertEqual(json.load(open(p))["slots"], ["qa"])
        d = os.path.join(self.ae, "state", "iterations", "s-c")
        doc = json.load(open(os.path.join(self.ae, "state", "iterations", "s-a", "plan.json")))
        doc["models"][0]["slot"] = "other"
        w(os.path.join(d, "plan.json"), json.dumps(doc))
        with self.assertRaises(SystemExit):
            iterate.plan_abab("s-a", "s-c")


class TestSizing(unittest.TestCase):
    def setUp(self):
        d = tempfile.mkdtemp()
        self.p = os.path.join(d, "qa-tiny.gguf")
        tiny_moe(self.p, n_layers=4, n_expert=8, mtp=0)
        self.m = profile_from_gguf(read_gguf(self.p))
        self.per_layer = 2 * 256 * 512 * 8 * 2                                       # up + down exps of one layer
        self.per_expert = self.per_layer / 8

    def test_bytes(self):
        self.assertEqual(sizing.expert_sizes(self.m), {i: self.per_expert for i in range(4)})
        self.assertEqual(sizing.cpu_expert_bytes(self.m, 3), 3 * self.per_layer)     # the FIRST 3 blocks are host-side
        self.assertEqual(sizing.cpu_expert_bytes(self.m, 99), 4 * self.per_layer)
        self.assertEqual(sizing.cpu_expert_bytes(self.m, 0), 0)

    def hot(self):
        # layer 0: expert 1 is hot; layer 1: expert 4 warm; layer 3 is GPU-side at ncm 2 and must not count
        return [(0, 1, 70), (1, 4, 20), (3, 2, 500), (0, 0, 10)]

    def test_coverage_curve_counts_only_host_layers_in_rank_order(self):
        rows = sizing.coverage_curve(self.m, self.hot(), 2, budgets_gib=(0, 1))
        self.assertEqual((rows[0]["experts"], rows[0]["coverage"]), (0, 0.0))
        self.assertEqual(rows[1]["experts"], 3)                                      # everything fits in 1 GiB
        self.assertAlmostEqual(rows[1]["coverage"], 1.0)
        small = self.per_expert * 2 / GiB                                            # a budget of exactly two experts
        r = sizing.coverage_curve(self.m, self.hot(), 2, budgets_gib=(small,))[0]
        self.assertEqual(r["experts"], 2)
        self.assertAlmostEqual(r["coverage"], 90 / 100)                              # (70 + 20) of 100 host-side routes
        self.assertAlmostEqual(r["of_cpu_bytes"], 2 * self.per_expert / (2 * self.per_layer))

    def test_bytes_for_coverage(self):
        r = sizing.bytes_for_coverage(self.m, self.hot(), 2, targets=(0.5, 0.9, 1.0))
        self.assertEqual([x["experts"] for x in r], [1, 2, 3])
        self.assertEqual(r[0]["bytes"], int(self.per_expert))
        self.assertIsNone(sizing.bytes_for_coverage(self.m, [(0, 1, 5)], 2, targets=(1.5,))[0]["experts"])

    def test_read_hot_and_render(self):
        d = tempfile.mkdtemp()
        hp = os.path.join(d, "x-hot.tsv")
        w(hp, "# header\n# layer\texpert\tcount\tp\n0\t1\t70\t0.5\n1\t4\t20\t0.1\n\n")
        self.assertEqual(sizing.read_hot(hp), [(0, 1, 70), (1, 4, 20)])
        self.assertEqual(sizing.find_hot(d, hp), hp)
        w(hp + ".bad", "0 1\n")
        with self.assertRaises(ValueError):
            sizing.read_hot(hp + ".bad")
        txt = sizing.render(self.m, sizing.read_hot(hp), hp, [0, 2, 4], 2, [40, 56], "T")
        for s in ("# T", "## Bytes per expert", "## CPU-expert bytes by --n-cpu-moe", "(default)", "## RAM lock budget",
                  "## Route coverage vs bytes", "route coverage target"):
            self.assertIn(s, txt)
        self.assertIn("No hot.tsv", sizing.render(self.m, None, None, [2], 2, [40], "T"))

    def test_lock_budget_formula(self):
        txt = sizing.render(self.m, None, None, [2], 2, [30], "T")
        self.assertIn("| 30 | 7.5 |", txt)                                            # (30 - 18 - 4) GB = 8e9 B = 7.45 GiB


class TestResultsTable(unittest.TestCase):
    G = "models/qa/QA-Model-Q4_0.gguf"

    def mk_step(self, state, step, tg4k, spec=True, quality=True, verdict="keep", c1rec=None, **res):
        d = os.path.join(state, "iterations", step)
        mk = model_key(self.G)
        cfg = {"image": "ae-llama", "gguf": self.G, "split_mode": "layer", "tensor_split": [26, 22], "n_cpu_moe": 42,
               "spec": {"type": "draft-mtp", "n_max": 2} if spec else None}
        w(os.path.join(d, "plan.json"), json.dumps({"models": [{"slot": "qa", "gguf": self.G, "config": cfg}]}))
        r = {"yardstick": "ae-speed-v1", "tg": tg4k + 1, "tg_4k": tg4k, "pp": 200.0, "smoke": {"score": 9},
             "loadavg_start": [1.5, 1, 1]}
        r.update(res)
        if c1rec is not None:
            r["c1"] = c1rec
        w(os.path.join(d, mk + ".json"), json.dumps(r))
        w(os.path.join(d, "decision.json"), json.dumps({"at": "2026-11-13T10:00Z", "rows": [
            {"model": mk, "verdict": verdict, "quality": {"pass": quality}}]}))

    def build(self, state, rules=None):
        return results_phase1.build(state, {"models": [{"slot": "qa", "gguf": self.G}]}, rules)

    def test_best_clean_run_per_head_state(self):
        st = tempfile.mkdtemp()
        self.mk_step(st, "s1", 10.0)
        self.mk_step(st, "s2", 12.0, c1rec={"cache_unstable": False})
        self.mk_step(st, "s3", 99.0, error="boom")                                   # errored
        self.mk_step(st, "s4", 98.0, quality=False)                                  # quality failed
        self.mk_step(st, "s5", 97.0, c1rec={"cache_unstable": True})                 # cache-unstable
        self.mk_step(st, "s6", 96.0, swap_in_mb=900.0)                               # swapped
        self.mk_step(st, "s7", 95.0, yardstick="legacy")
        self.mk_step(st, "s8", 8.0, spec=False)
        txt = self.build(st, {"measured_best": {model_key(self.G): {"src": "s2"}}})
        rows = [l for l in txt.splitlines() if l.startswith("| QA-Model")]
        on = next(r for r in rows if "| on |" in r)
        off = next(r for r in rows if "| off |" in r)
        self.assertIn("| 13.0 | 12.0 | 200.0 | 9 |", on)                              # short / @4K / prefill / smoke
        self.assertIn("s2", on)
        self.assertIn("ncm 42, draft-mtp n2", on)
        self.assertTrue(on.endswith("| yes | no | UNCONFIRMED: single run | yes |"))   # C1 yes, ABAB no, pick yes
        self.assertIn("| 8.0 |", off)
        self.assertIn("2026-11-13", on)

    def test_abab_confirmation_and_empty_state(self):
        st = tempfile.mkdtemp()
        self.mk_step(st, "s1", 10.0)
        self.mk_step(st, "s2", 12.0)
        mk = model_key(self.G)
        w(os.path.join(st, "iterations", "abab-s1-vs-s2", "abab.json"),
          json.dumps({"step": "abab-s1-vs-s2", "a": "s1", "b": "s2", "models": [{"model": mk, "verdict": "better"}]}))
        on = next(l for l in self.build(st).splitlines() if "| on |" in l)
        self.assertIn("yes (abab-s1-vs-s2) | confirmed (ABAB) |", on)
        w(os.path.join(st, "iterations", "abab-s1-vs-s2", "abab.json"),
          json.dumps({"step": "abab-s1-vs-s2", "a": "s1", "b": "s2", "models": [{"model": mk, "verdict": "neutral"}]}))
        self.assertIn("| no |", next(l for l in self.build(st).splitlines() if "| on |" in l))
        empty = self.build(tempfile.mkdtemp())
        self.assertIn("no stored clean run", empty)

    def test_unconfirmed_markers(self):
        st = tempfile.mkdtemp()
        self.mk_step(st, "s1", 12.0)                                                 # no C1 record
        mk = model_key(self.G)
        on = lambda rules: next(l for l in self.build(st, rules).splitlines() if "| on |" in l)   # noqa: E731
        self.assertIn("UNCONFIRMED: single run, no C1 cache record", on(None))
        self.assertIn("UNCONFIRMED: warm-cache outlier", on({"measured_best": {mk: {"src": "s1", "unconfirmed": "warm-cache outlier"}}}))
        self.assertIn("confirmed (two runs)", on({"measured_best": {mk: {"src": "s1", "measured": {"confirming_runs": 2}}}}))
        self.assertIn("UNCONFIRMED", on({"measured_best": {mk: {"src": "other", "unconfirmed": "x"}}}))   # about another step

    def test_check_flag_and_determinism(self):
        st = tempfile.mkdtemp()
        self.mk_step(st, "s1", 10.0)
        self.assertEqual(self.build(st), self.build(st))                             # no timestamps: stable output


class ColdStartLog(unittest.TestCase):
    """ae-cold v1 parser (council r1 item 3) on the saved live-run logs 048b (Flash-Next) and 048c (27B)."""
    LOGS = {"048b": "state/iterations/048b-live-flashnext/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-061599/server.log",
            "048c": "state/iterations/048c-live-27b-iq4nl/Qwen3.8-27B-UD-Q4_K_XL-048b85/server.log"}

    def parsed(self, k):
        with open(os.path.join(ROOT, self.LOGS[k]), errors="replace") as f:
            return c1.cold_from_log(f.read())

    def test_saved_logs(self):
        fn, b27 = self.parsed("048b"), self.parsed("048c")
        self.assertEqual(fn["t_load_s"], 18.5)
        self.assertEqual(b27["t_load_s"], 17.6)
        self.assertEqual(fn["requests"][0]["ttft_ms"], 7784.15)
        self.assertEqual(b27["requests"][0]["ttft_ms"], 1736.29)
        self.assertEqual([r["task"] for r in fn["requests"][:3]], [0, 16, 34])
        self.assertEqual(fn["requests"][1]["ttft_ms"], 1742.42)           # the 49-token offload cliff, not warm-up
        self.assertEqual(fn["requests"][0]["prompt_tokens"], 58)
        self.assertAlmostEqual(fn["requests"][0]["tg"], 32 / 2.80011, places=1)
        self.assertAlmostEqual(fn["t_listening_s"], 19.92, places=2)
        s = c1.cold_summary(fn, t_healthy_s=21.0, t_prewarm_s=9.4)
        self.assertEqual(s["yardstick"], "ae-cold-v1")
        self.assertEqual(s["steady_n"], 3)
        self.assertEqual(s["steady_ttft_ms"], sorted(r["ttft_ms"] for r in fn["requests"][2:5])[1])
        self.assertGreater(s["req1_ttft_ratio"], 4)
        self.assertEqual((s["t_healthy_s"], s["t_prewarm_s"]), (21.0, 9.4))

    def test_stamps_and_edge_cases(self):
        self.assertAlmostEqual(c1.log_secs("1.02.132.408"), 62.132408)
        self.assertAlmostEqual(c1.log_secs("1.00.00.000.500"), 3600.0005)
        self.assertEqual(c1.cold_from_log("no stamps here"), {"t_load_s": None, "t_listening_s": None, "requests": [],
                                                               "load_timing": []})
        self.assertIsNone(c1.cold_summary({"requests": []})["req1_ttft_ratio"])
        pre = 'drop ok\n{"prewarmed_bytes":34639616000,"experts":20378,"secs":9.6,"threads":8}\n{"at":1.0}'
        self.assertEqual(c1.prewarm_secs(pre), 9.6)
        self.assertIsNone(c1.prewarm_secs("nothing"))
        pre = 'prewarm-out x\n{"preloaded_bytes":13219738240,"main_bytes":1,"draft_bytes":2,"secs":3.21,"threads":8}'
        self.assertEqual(c1.preload_secs(pre), 3.21)
        self.assertIsNone(c1.preload_secs('{"prewarmed_bytes":1,"secs":2}'))

    def test_load_timing_lines(self):
        """AE_LOAD_TIMING=1 (council r2 item 4): the loader's two log lines, as llama.cpp prints them."""
        log = ("0.00.512.001 I llama_model_loader: AE_LOAD_TIMING mmap setup 0.412 s (2 files, populate off)\n"
               "0.06.100.000 I load_all_data: AE_LOAD_TIMING upload loop 4.218 s (tensor_set 3.901 s, staging waits 0.000 s, "
               "file reads 0.000 s), 1222 tensors of a 70.12 GiB model (2 files), in place 36.60 GiB, per buffer: "
               "CPU_Mapped 0.010 s 30.89 GiB, CPU_REPACK 2.400 s 5.71 GiB, SYCL0 1.200 s 5.10 GiB, SYCL1 0.600 s 4.60 GiB\n"
               "0.07.000.000 I load_all_data: AE_LOAD_TIMING upload loop 0.700 s (tensor_set 0.690 s, staging waits 0.000 s, "
               "file reads 0.000 s)\n")
        p = c1.cold_from_log(log)
        self.assertEqual(p["load_timing"][0], {"mmap_s": 0.412})
        self.assertEqual(p["load_timing"][1]["model_gib"], 70.12)
        self.assertEqual(p["load_timing"][1]["per_buffer"]["CPU_REPACK"], {"s": 2.4, "gib": 5.71})
        self.assertEqual(sorted(p["load_timing"][1]["per_buffer"]), ["CPU_Mapped", "CPU_REPACK", "SYCL0", "SYCL1"])
        self.assertEqual(p["load_timing"][2], {"loop_s": 0.7, "tensor_set_s": 0.69, "staging_wait_s": 0.0, "file_read_s": 0.0})
        self.assertEqual(c1.cold_summary(p)["load_timing"], p["load_timing"])
        # tensor split (the 27B): one meta buffer over both cards, as job 0612 logged it
        meta = ("0.07.684.428 I load_all_data: AE_LOAD_TIMING upload loop 7.191 s (tensor_set 6.671 s, staging waits 0.000 s, "
                "file reads 0.000 s), 865 tensors of a 16.44 GiB model (1 files), in place 0.00 GiB, per buffer: Meta() 7.189 s 15.77 GiB\n")
        self.assertEqual(c1.cold_from_log(meta)["load_timing"][0]["per_buffer"], {"Meta()": {"s": 7.189, "gib": 15.77}})


_g0spec = importlib.util.spec_from_file_location("g0_report", os.path.join(ROOT, "tools", "g0_report.py"))
g0_report = importlib.util.module_from_spec(_g0spec)
_g0spec.loader.exec_module(g0_report)


class G0FaultSplit(unittest.TestCase):
    @staticmethod
    def snap(at, exp, ngram, dense=0):
        return {"at": at, "classes": {"cpu_experts": {"resident": exp * 4096}, "cpu_lookup": {"resident": ngram * 4096},
                                      "dense": {"resident": dense * 4096}}}

    def test_gross_pages_and_gate_inputs(self):
        # experts: +100, evict 50, +80 (gross 180, net 130); n-gram +40 (prefetched, not counted by default)
        seq = [self.snap(0, 1000, 0), self.snap(2, 1100, 10), self.snap(4, 1050, 30), self.snap(6, 1130, 40)]
        f = g0_report.fault_split(seq, 190)
        self.assertEqual(f["pages_added"]["cpu_experts"], 180)
        self.assertEqual((f["expert_faults"], f["ngram_pages"], f["faults_est"]["cpu_lookup"]), (180, 40, 0))
        self.assertEqual(f["unattributed"], 10)
        self.assertTrue(f["split_within_10pct"])
        self.assertFalse(g0_report.fault_split(seq, 250)["split_within_10pct"])
        # counting n-gram pages as faults, and plain-mmap read-around (32 pages per fault)
        self.assertEqual(g0_report.fault_split(seq, 220, ngram_faults=True)["faults_est_total"], 220)
        self.assertEqual(g0_report.fault_split(seq, 6, expert_ppf=32)["expert_faults"], 6)
        self.assertEqual(g0_report.fault_split(seq, 0, ple_heads=16, tokens=10)["ngram_expected"], 160)
        self.assertIsNone(g0_report.fault_split(seq[:1], 5))


if __name__ == "__main__":
    unittest.main()
