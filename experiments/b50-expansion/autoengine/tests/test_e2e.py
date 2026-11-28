"""End-to-end job path with a fake docker (no GPU): plan -> run -> gate -> seal -> rules -> router entry."""
import json, os, shutil, socket, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _free_port():
    # never the live runner port 18295: a fake server there was once measured as a real job (010c)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


Q9 = "models/Qwen3.5-9B-UD-Q4_K_XL/Qwen3.5-9B-UD-Q4_K_XL.gguf"


@unittest.skipUnless(os.path.exists("/srv/noevia-models/" + Q9), "model header not present")
class TestE2E(unittest.TestCase):
    def test_job_path(self):
        from ae import cli, runner
        runner.PORT = _free_port()
        from ae.store import Store, model_key
        tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(tmp, "state"))
        shutil.copy(os.path.join(ROOT, "rules.json"), tmp)
        shutil.copy(os.path.join(ROOT, "state", "hardware-measured.json"), os.path.join(tmp, "state"))
        fst = tempfile.mkdtemp()
        os.environ["FAKE_DOCKER_STATE"] = fst
        os.environ["PATH"] = os.path.join(ROOT, "tests", "fake") + os.pathsep + os.environ["PATH"]
        runner.meminfo = lambda: {"MemAvailable": 60 * 10**9}
        rules, hw = cli.ctx_objects()
        p = cli.do_plan(Q9, None, True, rules, hw)
        path = os.path.join(tmp, "plan.json")
        with open(path, "w") as f:
            json.dump({k: v for k, v in p.items() if k != "variants"}, f, default=str)
        s = runner.run_plan(path, tmp)
        mk = model_key(Q9)
        st = Store(os.path.join(tmp, "state"))
        self.assertEqual(len(st.passes(mk)), 3)
        lc = {c["role"]: c["lifecycle"] for c in s["candidates"]}
        self.assertEqual(lc["reference"], "completed")
        sealed = st.sealed(mk)
        self.assertTrue(all(x["valid"] for x in sealed))
        best = st.best()[mk]
        self.assertAlmostEqual(best["tg"], 60.0, delta=5)       # the MTP candidate wins (wall-clock stream)
        self.assertTrue(os.path.exists(s["emitted"]["router_entry"]))
        with open(os.path.join(tmp, "rules.json")) as f:
            r = json.load(f)
        self.assertTrue(any(o.get("source") == "sealed" for o in r["observations"]))
        self.assertTrue(any(l.get("source") == "sealed" and l["lever"] == "spec:draft-mtp" for l in r["levers"]))
        self.assertTrue(r.get("buffers"))
        # re-run (evalq re-queue) is idempotent: no new passes, no new observations
        n_obs = len(r["observations"])
        runner.run_plan(path, tmp)
        self.assertEqual(len(st.passes(mk)), 3)
        with open(os.path.join(tmp, "rules.json")) as f:
            self.assertEqual(len(json.load(f)["observations"]), n_obs)
        with open(s["emitted"]["router_entry"]) as f:
            toml = f.read()
        self.assertIn('[[models]]', toml)
        self.assertIn("bin/ae-launch", toml)
        self.assertIn('name = "qwen3.5-9b-auto"', toml)
        self.assertFalse(os.listdir(fst))                       # every fake container removed


if __name__ == "__main__":
    unittest.main()


Q36M = "candidates/qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
STRATA_PY = os.path.expanduser("~/noevia-work/strata/venv/bin/python")


@unittest.skipUnless(os.path.exists("/srv/noevia-models/" + Q36M) and os.path.exists(STRATA_PY), "q36 or Strata venv absent")
class TestE2EStrata(unittest.TestCase):
    def test_mixed_paths(self):
        from ae import cli, runner
        runner.PORT = _free_port()
        from ae.store import Store, model_key
        tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(tmp, "state", "packs"))
        shutil.copy(os.path.join(ROOT, "rules.json"), tmp)
        shutil.copy(os.path.join(ROOT, "state", "hardware-measured.json"), os.path.join(tmp, "state"))
        mk = model_key(Q36M)
        shutil.copytree(os.path.join(ROOT, "state", "packs", "q36"), os.path.join(tmp, "state", "packs", mk))
        os.environ["FAKE_DOCKER_STATE"] = tempfile.mkdtemp()
        os.environ["PATH"] = os.path.join(ROOT, "tests", "fake") + os.pathsep + os.environ["PATH"]
        os.environ["AE_STRATA_EXE"] = os.path.join(ROOT, "tests", "fake", "q36_engine.py")
        runner.meminfo = lambda: {"MemAvailable": 60 * 10**9}
        try:
            rules, hw = cli.ctx_objects()
            p = cli.do_plan(Q36M, None, True, rules, hw)
            self.assertTrue(any(c["engine"].startswith("strata") for c in p["candidates"]))
            path = os.path.join(tmp, "plan.json")
            with open(path, "w") as f:
                json.dump({k: v for k, v in p.items() if k != "variants"}, f, default=str)
            s = runner.run_plan(path, tmp)
        finally:
            del os.environ["AE_STRATA_EXE"]
        st = Store(os.path.join(tmp, "state"))
        strata = [c for c in s["candidates"] if (c["label"] or "").startswith("strata")][0]
        self.assertIsNone(strata["error"])
        self.assertGreater(strata["tg"], 0)
        self.assertIsNotNone(strata["g2"])                     # G2 vs the llama.cpp reference ran
        self.assertEqual(len(st.passes(mk)), 3)
