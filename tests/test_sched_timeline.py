"""tools/sched_timeline.py: GGML_SCHED_TIMELINE log lines to JSON (council r5 item 4)."""
import json, os, pathlib, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import sched_timeline as st  # noqa: E402

# lines as the engine prints them (shape of the test-sched-timeline output), behind a server log prefix
LOG = """\
srv  load_model: loading model
sched_timeline: sched=0 rows=1 graphs=10 final=0 unsynced=0 splits=8 cpu_splits=4 wall=1000.0 gpu_wait=100.0 d2h=50.0 h2d=20.0 d2d=0.0 cpu=600.0 launch=200.0 upload=0.0 pf_wait=0.0 pf_issue=1.0 host_gap=9.0 tail_wait=10.0 other=10.0 upload_bytes=0 n_d2h=4.0 n_h2d=4.0
sched_timeline_splits: sched=0 rows=1 graphs=10 med_us 1@L1:10.0/5.0 3@L3:30.0/7.0 5@L5:20.0/6.0
0.12.345.678 I sched_timeline: sched=0 rows=1 graphs=30 final=0 unsynced=2 splits=8 cpu_splits=4 wall=2000.0 gpu_wait=200.0 d2h=50.0 h2d=20.0 d2d=0.0 cpu=1500.0 launch=200.0 upload=0.0 pf_wait=0.0 pf_issue=1.0 host_gap=9.0 tail_wait=10.0 other=10.0 upload_bytes=4096 n_d2h=4.0 n_h2d=4.0
sched_timeline: sched=1 rows=3 graphs=5 final=1 unsynced=0 splits=4 cpu_splits=0 wall=500.0 gpu_wait=0.0 d2h=0.0 h2d=0.0 d2d=0.0 cpu=0.0 launch=490.0 upload=0.0 pf_wait=0.0 pf_issue=0.0 host_gap=0.0 tail_wait=5.0 other=5.0 upload_bytes=0 n_d2h=0.0 n_h2d=0.0
"""


class SchedTimelineTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def test_parse_and_weighted_means(self):
        res = st.summarize(st.parse_lines(LOG.splitlines()), {1: 2.0})
        assert [(r["sched"], r["rows"]) for r in res] == [(0, 1), (1, 3)]
        r = res[0]
        assert r["graphs"] == 40 and r["lines"] == 2 and r["unsynced"] == 2
        assert r["wall"] == 1750.0                         # (10*1000 + 30*2000) / 40
        assert r["cpu"] == 1275.0 and r["gpu_wait"] == 175.0
        assert r["upload_bytes"] == 3072.0
        assert r["sum"] == round(sum(r[c] for c in st.CATS), 2)
        assert abs(r["coverage"] - r["sum"] / r["wall"]) < 1e-4
        assert r["pass_share_of_token"] == 0.875           # 1750 us of a 2 ms token
        assert [s["layer"] for s in r["split_medians"]] == [1, 3, 5]
        assert r["median_gpu_wait_per_cpu_split_us"] == 20.0 and r["median_d2h_per_cpu_split_us"] == 6.0
        r = res[1]
        assert r["split_medians"] == [] and "pass_share_of_token" not in r and r["coverage"] == 0.99

    def test_main_writes_json(self):
        p = self.tmp / "server.log"
        p.write_text(LOG)
        out = self.tmp / "tl.json"
        assert st.main([str(p), "--token-ms", "1=2,3=4", "-o", str(out)]) == 0
        data = json.loads(out.read_text())
        assert data[1]["pass_share_of_token"] == 0.125

    def test_no_lines_is_an_error(self):
        p = self.tmp / "empty.log"
        p.write_text("nothing here\n")
        assert st.main([str(p), "-o", str(self.tmp / "x.json")]) == 1


if __name__ == "__main__":
    unittest.main()
