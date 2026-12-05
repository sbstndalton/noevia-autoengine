"""Unit tests (stdlib unittest; run: ~/bin/devrun python3 -m unittest discover -s tests)."""
import http.server
import json
import math
import os
import struct
import sys
import tempfile
import threading
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ae import bench, quality                                        # noqa: E402
from ae.ceilings import Placement, ceiling                            # noqa: E402
from ae.gguf import read_gguf, shard_paths                            # noqa: E402
from ae.launch import server_argv, perplexity_argv                    # noqa: E402
from ae.model import profile_from_gguf, GiB                           # noqa: E402
from ae.planner import base_config, layer_device, placement, plan, predict, config_id   # noqa: E402
from ae.probe import Gpu, Hardware, pcie_link                         # noqa: E402
from ae.rules import Rules                                            # noqa: E402
from ae.store import SealError, Store, model_key                      # noqa: E402

RULES = Rules.load(os.path.join(ROOT, "rules.json"))
ORN = "/srv/noevia-models/candidates/hf-downloads/ornith-1.5-122b-q3/UD-Q3_K_XL/Ornith-1.5-122B-UD-Q3_K_XL-00001-of-00003.gguf"


# ---------------------------------------------------------------- synthetic GGUF writer

def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, kv: dict, tensors: list, align=32):
    """tensors: (name, shape, ggml_type, nbytes)."""
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for k, v in kv.items():
        out += _s(k)
        if isinstance(v, bool):
            out += struct.pack("<I?", 7, v)
        elif isinstance(v, int):
            out += struct.pack("<II", 4, v)
        elif isinstance(v, float):
            out += struct.pack("<If", 6, v)
        elif isinstance(v, str):
            out += struct.pack("<I", 8) + _s(v)
        elif isinstance(v, list):
            if all(isinstance(x, str) for x in v):
                out += struct.pack("<IIQ", 9, 8, len(v)) + b"".join(_s(x) for x in v)
            elif all(isinstance(x, bool) for x in v):
                out += struct.pack("<IIQ", 9, 7, len(v)) + b"".join(struct.pack("<?", x) for x in v)
            else:
                out += struct.pack("<IIQ", 9, 4, len(v)) + b"".join(struct.pack("<I", x) for x in v)
    off = 0
    offs = []
    for name, shape, gt, nb in tensors:
        out += _s(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        out += struct.pack("<IQ", gt, off)
        offs.append(off)
        off += (nb + align - 1) // align * align
    pad = (-len(out)) % align
    out += b"\0" * pad
    with open(path, "wb") as f:
        f.write(out)
        f.truncate(len(out) + off)


def tiny_moe(path, n_layers=4, n_expert=8, used=2, mtp=1):
    kv = {"general.architecture": "qwen35moe", "general.name": "QA-Tiny-MoE", "qwen35moe.block_count": n_layers + mtp,
          "qwen35moe.nextn_predict_layers": mtp, "qwen35moe.expert_count": n_expert,
          "qwen35moe.expert_used_count": used, "qwen35moe.embedding_length": 256,
          "qwen35moe.attention.head_count": 4, "qwen35moe.attention.head_count_kv": 2,
          "qwen35moe.attention.key_length": 64, "qwen35moe.attention.value_length": 64,
          "qwen35moe.context_length": 4096, "tokenizer.ggml.tokens": ["a", "b", "c"]}
    t = [("token_embd.weight", (256, 1000), 1, 512000), ("output.weight", (256, 1000), 1, 512000)]
    for i in range(n_layers + mtp):
        t += [(f"blk.{i}.attn_norm.weight", (256,), 0, 1024)]
        if i % 2 == 1 or i >= n_layers:
            t += [(f"blk.{i}.attn_k.weight", (256, 128), 1, 65536), (f"blk.{i}.attn_v.weight", (256, 128), 1, 65536),
                  (f"blk.{i}.attn_q.weight", (256, 256), 1, 131072)]
        else:
            t += [(f"blk.{i}.ssm_in.weight", (256, 512), 1, 262144)]
        t += [(f"blk.{i}.ffn_gate_inp.weight", (256, n_expert), 0, 256 * n_expert * 4),
              (f"blk.{i}.ffn_up_exps.weight", (256, 512, n_expert), 1, 256 * 512 * n_expert * 2),
              (f"blk.{i}.ffn_down_exps.weight", (512, 256, n_expert), 1, 256 * 512 * n_expert * 2),
              (f"blk.{i}.ffn_up_shexp.weight", (256, 512), 1, 262144)]
    write_gguf(path, kv, t)


def hw2(vram_gib=16, ram_avail_gb=48):
    g = [Gpu("renderD128", 0, "0000:04:00.0", "0xe212", "Arc Pro B50", vram_gib * GiB, 224.0, 85.0, 32.0, 8, 31.5, 26.6),
         Gpu("renderD129", 1, "0000:08:00.0", "0xe212", "Arc Pro B50", vram_gib * GiB, 224.0, 85.0, 16.0, 4, 7.88, 6.9)]
    return Hardware(g, 64 * 10**9, int(ram_avail_gb * 1e9), 76.8, False, "QA-CPU", 24, 1.1, True)


class TestGGUF(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.p = os.path.join(self.d, "qa-tiny.gguf")
        tiny_moe(self.p)

    def test_reader(self):
        g = read_gguf(self.p)
        self.assertEqual(g.arch, "qwen35moe")
        self.assertEqual(g.get("block_count"), 5)
        self.assertEqual(int(g.kv["tokenizer.ggml.tokens"]), 3)          # long arrays skipped, length kept
        t = {x.name: x for x in g.tensors}
        self.assertEqual(t["blk.0.ffn_up_exps.weight"].nbytes, 256 * 512 * 8 * 2)

    def test_profile(self):
        m = profile_from_gguf(read_gguf(self.p))
        self.assertTrue(m.is_moe and m.has_mtp)
        self.assertEqual(m.n_layers, 4)
        self.assertEqual(sorted(m.kv_elems_per_layer), [1, 3])           # only attention layers hold KV
        self.assertEqual(m.kv_bytes_per_token(), 2 * (128 + 128) * 2)
        exp = m.bytes_by_class["experts"]
        self.assertEqual(exp, 4 * 2 * 256 * 512 * 8 * 2)
        # decode reads 2/8 of the experts
        self.assertEqual(m.decode_bytes_per_token, m.gpu_static_bytes + exp // 4)
        self.assertNotIn(4, m.layer_bytes)                               # MTP block excluded

    def test_split_names(self):
        p = "/x/M-00001-of-00003.gguf"
        self.assertEqual(shard_paths(p)[-1], "/x/M-00003-of-00003.gguf")


class TestPlacement(unittest.TestCase):
    def test_layer_device_inclusive(self):
        # calibrated on orn-p2: -ts 36,13 with 48 blocks puts blocks 0-36 on SYCL0
        devs = [layer_device(i, 48, [36, 13], 2) for i in range(48)]
        self.assertEqual(devs.index(1), 37)

    @unittest.skipUnless(os.path.exists(ORN), "Ornith GGUF not present")
    def test_ornith_matches_server_log(self):
        from ae.model import load_profile
        m = load_profile(ORN)
        cfg = base_config(m, "x", 40960, RULES)
        cfg.update(devices=[0, 1], split_mode="layer", tensor_split=[36, 13], n_cpu_moe=29, ubatch=2048)
        pl, fit = placement(m, hw2(), cfg, RULES)
        MiB = 1 << 20
        # bigmodel/runs/orn-p2.server.log: SYCL0 model 12392.07 MiB, SYCL1 14293.79 MiB
        self.assertAlmostEqual(fit.per_gpu[0]["weights"] / MiB, 12392, delta=2)
        self.assertAlmostEqual(fit.per_gpu[1]["weights"] / MiB, 14294, delta=2)
        self.assertTrue(fit.ok)

    def test_draft_ubatch_lowers_the_draft_card_only(self):
        """council r5 item 3: the draft card's compute term follows the draft ubatch (1.31 MiB per token over the main
        ubatch's share); the other card and every config without draft_ubatch keep today's numbers."""
        d = tempfile.mkdtemp()
        p = os.path.join(d, "qa.gguf")
        tiny_moe(p)
        m = profile_from_gguf(read_gguf(p))
        r = Rules(json.loads(json.dumps(RULES.data)))
        r.data["buffers"] = [{"geom": m.geometry, "ubatch": 1024, "compute_mib_max": 1500.0}]
        cfg = base_config(m, "qa.gguf", 4096, r)
        self.assertNotIn("draft_ubatch", cfg)                            # no rules value: the key is absent
        cfg.update(devices=[0, 1], split_mode="layer", tensor_split=[1, 1], ubatch=1024,
                   spec={"type": "draft-mtp", "n_max": 2, "model": "m/mtp.gguf", "bytes": 1 << 20})
        _, f0 = placement(m, hw2(), cfg, r)
        MiB = 1 << 20
        cb = f0.per_gpu[0]["compute"]
        self.assertEqual(f0.per_gpu[1]["compute"], cb)                   # absent: both cards carry the same term
        _, f1 = placement(m, hw2(), dict(cfg, draft_ubatch=1024), r)     # equal to the main ubatch: no change
        self.assertEqual([g["compute"] for g in f1.per_gpu], [cb, cb])
        for dub in (512, 256):
            _, f = placement(m, hw2(), dict(cfg, draft_ubatch=dub), r)
            self.assertEqual(f.per_gpu[0], f0.per_gpu[0])                # the main-only card is untouched
            want = cb + int(1.31 * (dub - 1024) * MiB)
            self.assertEqual(f.per_gpu[1]["compute"], want)
            self.assertEqual(f.per_gpu[1]["total"], f0.per_gpu[1]["total"] - cb + want)
            self.assertLess(f.per_gpu[1]["total"], f0.per_gpu[1]["total"])
        small = Rules(json.loads(json.dumps(r.data)))
        small.data["buffers"] = [{"geom": m.geometry, "ubatch": 1024, "compute_mib_max": 100.0}]
        _, ff = placement(m, hw2(), dict(cfg, draft_ubatch=256), small)   # never below the draft buffer itself
        self.assertEqual(ff.per_gpu[1]["compute"], int(1.31 * 256 * MiB))
        _, fa = placement(m, hw2(), dict(cfg, draft_ubatch=256, spec={"type": "draft-mtp", "n_max": 2}), r)
        self.assertEqual(fa.per_gpu[1]["compute"], cb)                   # attached MTP head: no separate draft context
        r.data["facts"]["draft_compute_mib_per_ubatch_token"] = {"value": 1.0}
        _, fv = placement(m, hw2(), dict(cfg, draft_ubatch=512), r)
        self.assertEqual(fv.per_gpu[1]["compute"], cb + int(1.0 * (512 - 1024) * MiB))

    def test_draft_ubatch_from_rules_per_model(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "qa.gguf")
        tiny_moe(p)
        m = profile_from_gguf(read_gguf(p))
        r = Rules(json.loads(json.dumps(RULES.data)))
        self.assertNotIn("draft_ubatch_by_model", RULES.facts)           # ship gate not met: no model has a value
        self.assertNotIn("draft_ubatch", base_config(m, "qa.gguf", 4096, r))
        from ae.store import model_key
        r.data["facts"]["draft_ubatch_by_model"] = {"value": {model_key("qa.gguf"): 256}}
        self.assertEqual(base_config(m, "qa.gguf", 4096, r)["draft_ubatch"], 256)
        self.assertNotIn("draft_ubatch", base_config(m, "other.gguf", 4096, r))

    def test_tiered_plan_tiny(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "qa.gguf")
        tiny_moe(p, n_layers=8, n_expert=64)
        m = profile_from_gguf(read_gguf(p))
        # shrink VRAM so it must tier: total ~ 8 * 64 MiB experts
        r = Rules(json.loads(json.dumps(RULES.data)))
        r.data["facts"]["vram_usable_gib"] = {"value": 0.12}
        r.data["facts"]["vram_margin_gib"] = {"value": 0.0}
        r.data["facts"]["tiered_vram_margin_gib"] = {"value": 0.0}
        r.data["facts"]["compute_buffer_base_gib"] = {"value": 0.01}
        r.data["facts"]["compute_buffer_gib_per_1024_ubatch"] = {"value": 0.01}
        r.data["buffers"] = []
        pr = plan(m, hw2(), "qa.gguf", r, ctx=4096)
        tiered = [v for v in pr["variants"] if v.get("n_cpu_moe")]
        self.assertTrue(tiered, "expected a tiered variant")
        v = tiered[0]
        self.assertTrue(v["no_warmup"])
        self.assertIsNone(v["spec"])                                    # MTP off on tiered (measured rule)
        _, fit = placement(m, hw2(), v, r)
        self.assertTrue(fit.ok)
        # GPU1 holds its blocks fully resident (no host reads on the slow link)
        self.assertGreaterEqual(v["tensor_split"][0], v["n_cpu_moe"])

    def test_kv_policy_quantise_last(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "qa.gguf")
        tiny_moe(p)
        m = profile_from_gguf(read_gguf(p))
        pr = plan(m, hw2(), "qa.gguf", RULES, ctx=4096)
        self.assertTrue(all(v["kv_type"] == "f16" for v in pr["variants"]))

    def test_tensor_parallel_ceiling(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "qa.gguf")
        tiny_moe(p)
        m = profile_from_gguf(read_gguf(p))
        b = 10 * GiB
        one = ceiling(m, hw2(), Placement([b, 0], [0, 0]))
        par = ceiling(m, hw2(), Placement([b // 2, b // 2], [0, 0], parallel=True))
        self.assertAlmostEqual(par.decode_tps / one.decode_tps, 2.0, places=2)


class TestStartBlock(unittest.TestCase):
    """council r2 item 4: every llama.cpp candidate carries start.preload (gguf, n_cpu_moe, draft); not in config_id."""

    def test_preload_block_and_config_id(self):
        import ae.planner as P
        c = {"engine": "llamacpp", "gguf": "x/m.gguf", "n_cpu_moe": 42,
             "spec": {"type": "draft-mtp", "model": "x/mtp.gguf", "n_max": 2}}
        st = P.start_block(c)
        self.assertEqual(st, {"preload": {"gguf": "x/m.gguf", "n_cpu_moe": 42, "draft": "x/mtp.gguf", "threads": 8}})
        self.assertIsNone(P.start_block({**c, "spec": None})["preload"]["draft"])
        self.assertIsNone(P.start_block({**c, "engine": "strata"}))
        self.assertIsNone(P.start_block({**c, "tiered_by": P.SSD_SINK}))
        d = dict(c)
        P.set_start(d)
        self.assertEqual(config_id(d), config_id(c))
        self.assertIn("start", P.MEASURED_BEST_VOLATILE)


class TestSsdTier(unittest.TestCase):
    """ssd-tier layout (ITERATIONS 025d) on a synthetic QA MoE in a throw-away models root."""

    def setUp(self):
        import ae.planner as P
        import ae.ssd_index as X
        self.P, self.X = P, X
        self.root = tempfile.mkdtemp(prefix="qa-ssd-")
        os.makedirs(os.path.join(self.root, "models", "qa"))
        self.g = "models/qa/QA-Tiny-MoE-Q4_0.gguf"
        tiny_moe(os.path.join(self.root, self.g), n_layers=8, n_expert=64)
        self.m = profile_from_gguf(read_gguf(os.path.join(self.root, self.g)))
        self.old = P.MODELS_ROOT, X.MODELS_ROOT
        P.MODELS_ROOT = X.MODELS_ROOT = self.root
        self.addCleanup(self._restore)

    def _restore(self):
        self.P.MODELS_ROOT, self.X.MODELS_ROOT = self.old

    def rules(self, small_vram=True):
        r = Rules(json.loads(json.dumps(RULES.data)))
        if small_vram:                       # experts (~128 MiB) no longer fit the two cards: the model must tier
            r.data["facts"]["vram_usable_gib"] = {"value": 0.12}
            for k in ("vram_margin_gib", "tiered_vram_margin_gib"):
                r.data["facts"][k] = {"value": 0.0}
            for k in ("compute_buffer_base_gib", "compute_buffer_gib_per_1024_ubatch"):
                r.data["facts"][k] = {"value": 0.01}
        r.data["buffers"] = []
        return r

    def add_head(self, n=4096):
        with open(os.path.join(self.root, "models", "qa", "mtp-QA-Tiny-MoE-Q8_0.gguf"), "wb") as f:
            f.write(b"\0" * n)

    def ssd(self, pr):
        return [v for v in pr["variants"] if self.P.is_ssd_tier(v)]

    def test_head_off_variant_when_no_attached_head(self):
        r = self.rules()
        pr = plan(self.m, hw2(), self.g, r, ctx=4096)
        (v,) = self.ssd(pr)
        img = r.images["ae-llama-ssd"]
        self.assertEqual(v["label"], "ae-llama-ssd/ssd-tier")
        self.assertIsNone(v["spec"])
        self.assertEqual((v["n_cpu_moe"], v["split_mode"], v["tensor_split"], v["ubatch"], v["batch"], v["threads"]),
                         (0, "layer", [83, 15], 1024, 1024, 16))
        self.assertTrue(v["no_warmup"])
        self.assertEqual(v["mem_limit_gb"], r.fact("ram_tier_cap_gb"))
        self.assertEqual(v["extra_args"], ["--ssd-expert-source", "{ssd_alias_tsv}"] + img["ssd_args"])
        self.assertEqual({k: v["env"][k] for k in img["ssd_env"]}, img["ssd_env"])
        self.assertEqual(v["predicted"]["cls"], "moe-ssd-tiered")
        _, fit = placement(self.m, hw2(), v, r)
        self.assertTrue(fit.ok)
        self.assertEqual([g["experts"] for g in fit.per_gpu], [0, 0])     # the sink owns every routed expert
        self.assertEqual(fit.cpu_expert_bytes, sum(self.m.expert_bytes_per_layer.values()))

    def test_attached_head_on_gpu0_and_ranking(self):
        self.add_head()
        r = self.rules()
        # the shipped layout:ssd-tier lever is Flash-Next's (qwen4exp) A/B: another geometry ranks by latency
        pr0 = plan(self.m, hw2(), self.g, r, ctx=4096)
        self.assertFalse(any("ranked_below" in x["predicted"] for x in pr0["variants"]))
        self.assertNotEqual(pr0["candidates"][1]["label"], "ae-llama-ssd/ssd-tier+mtp")
        lev = next(l for l in r.levers if l.get("lever") == "layout:ssd-tier")
        # a paying lever on this geometry (the shipped IQ3_XXS one, 040a vs 043a, no longer pays: ratio_tg 0.8)
        r.levers.append(dict(lev, geom=self.m.geometry, ratio_tg=1.856, ratio_pp=1.0,
                             src="QA: a paying ssd-tier lever measured on this geometry (020a/010b-sized)"))
        pr = plan(self.m, hw2(), self.g, r, ctx=4096)
        (v,) = self.ssd(pr)                  # with an attached head only the head-on variant (owner: heads on by default)
        self.assertEqual(v["label"], "ae-llama-ssd/ssd-tier+mtp")
        self.assertEqual((v["spec"]["type"], v["spec"]["model"], v["spec"]["n_max"]),
                         ("draft-mtp", "models/qa/mtp-QA-Tiny-MoE-Q8_0.gguf", r.fact("ssd_mtp_n")))
        self.assertEqual(v["extra_args"][-2:], ["--spec-draft-device", "SYCL0"])
        _, fit = placement(self.m, hw2(), v, r)
        _, off = placement(self.m, hw2(), dict(v, spec=None, extra_args=[]), r)
        self.assertEqual(fit.per_gpu[0]["weights"] - off.per_gpu[0]["weights"], 4096)    # head bytes on SYCL0
        self.assertEqual(fit.per_gpu[1]["weights"], off.per_gpu[1]["weights"])
        # the measured layout lever ranks every n-cpu-moe variant after the ssd tier, whatever their latency
        tiered = [x for x in pr["variants"] if x.get("n_cpu_moe")]
        self.assertTrue(tiered and all(x["predicted"]["ranked_below"]["layout"] == "ssd-tier" for x in tiered))
        self.assertLess(min(x["predicted"]["latency_s"] for x in tiered), v["predicted"]["latency_s"])   # order is the lever's
        self.assertLess(pr["variants"].index(v), min(pr["variants"].index(x) for x in tiered))
        self.assertEqual(pr["candidates"][0]["label"], "prod/tiered")          # reference: baseline image
        self.assertEqual(pr["candidates"][1]["label"], v["label"])
        # a lever that slows prefill beyond pp_noise does not reorder
        for l in r.levers:
            if l.get("lever") == "layout:ssd-tier":
                l["ratio_pp"] = 0.9
        pr2 = plan(self.m, hw2(), self.g, r, ctx=4096)
        self.assertFalse(any("ranked_below" in x["predicted"] for x in pr2["variants"]))

    def test_models_that_fit_get_no_ssd_variant(self):
        self.add_head()
        r = self.rules(small_vram=False)
        pr = plan(self.m, hw2(), self.g, r, ctx=4096)
        self.assertEqual(self.ssd(pr), [])
        self.assertFalse(any(v["image"] == "ae-llama-ssd" for v in pr["variants"]))     # ssd_tier_only image
        r.images["ae-llama-ssd"]["features"]["ssd_tier"] = False                   # feature off: plain image again
        self.assertTrue(any(v["image"] == "ae-llama-ssd" for v in plan(self.m, hw2(), self.g, r, ctx=4096)["variants"]))

    def test_budget_args_learned_and_compute_margin(self):
        r = self.rules()
        img = r.images["ae-llama-ssd"]
        key = self.P.tier_key(self.g, img["ref"], {"spec": None})
        r.data["facts"]["ssd_tier_free_mib"] = {"value": {key: {"dev0": 10000, "dev1": 15000}}}
        self.assertEqual(self.P.tier_budget_args(r, self.g, img["ref"], {}, self.m.geometry),
                         ["--ssd-vram-budget", str((10000 - 1536) << 20), "--ssd-vram-budget-pinned", str((15000 - 1536) << 20)])
        r.data["buffers"] = [{"geom": self.m.geometry, "ubatch": 1024, "compute_mib_max": 2211.0}]   # 025e
        self.assertEqual(self.P.tier_budget_args(r, self.g, img["ref"], {}, self.m.geometry)[1], str((10000 - 2723) << 20))
        self.assertEqual(self.P.tier_budget_args(r, self.g, img["ref"], {"spec": {"type": "draft-mtp"}}), [])  # head: not learned
        r.data["buffers"] = []
        (v,) = self.ssd(plan(self.m, hw2(), self.g, r, ctx=4096))
        self.assertEqual(v["extra_args"][-4:], self.P.tier_budget_args(r, self.g, img["ref"], {}, self.m.geometry))
        r.data["facts"]["ssd_tier_ts_by_model"] = {"value": {model_key(self.g): [70, 28]}}
        (v,) = self.ssd(plan(self.m, hw2(), self.g, r, ctx=4096))
        self.assertEqual(v["tensor_split"], [70, 28])

    def test_resolve_builds_index_and_mount(self):
        self.add_head()
        (v,) = self.ssd(plan(self.m, hw2(), self.g, self.rules(), ctx=4096))
        out = tempfile.mkdtemp(prefix="qa-ae-root-")
        c = self.X.resolve(v, self.g, out)
        idx = os.path.join(out, "state", "ssd", model_key(self.g))
        self.assertEqual(c["mounts"], [f"{idx}:/ae/ssd:ro"])
        i = c["extra_args"].index("--ssd-expert-source")
        self.assertEqual(json.loads(c["extra_args"][i + 1]), ["/ae/ssd/experts.tsv"])
        self.assertNotIn("{ssd_alias_tsv}", json.dumps(c))
        self.assertIn("{ssd_alias_tsv}", v["extra_args"])                 # the planned config is not mutated
        with open(os.path.join(idx, "experts.tsv")) as f:
            rows = f.read().splitlines()
        self.assertEqual(len(rows), 1 + 9 * 2 * 64)                       # 8 + 1 MTP blocks x up/down x 64 experts
        self.assertTrue(rows[1].split("\t")[3].startswith("/m/models/qa/"))
        self.assertIs(self.X.resolve(c, self.g, out), c)                  # already resolved
        plain = dict(v, tiered_by=None)
        self.assertIs(self.X.resolve(plain, self.g, out), plain)
        argv = server_argv(c, RULES.images, "qa-ssd", 18999)
        self.assertIn(f"{idx}:/ae/ssd:ro", argv)
        self.assertIn("AE_VERIFY_MODE=union", argv)

    def test_resolve_rejects_model_without_experts(self):
        g = "models/qa/QA-Dense.gguf"
        write_gguf(os.path.join(self.root, g), {"general.architecture": "llama", "llama.block_count": 1},
                   [("blk.0.attn_q.weight", (16, 16), 1, 512)])
        cfg = {"tiered_by": "inferssd-sink", "extra_args": ["--ssd-expert-source", "{ssd_alias_tsv}"]}
        with self.assertRaises(ValueError):
            self.X.resolve(cfg, g, tempfile.mkdtemp())

    def test_iterate_budget_rewrite_and_emit(self):
        from ae import iterate, loop
        b = ["--ssd-vram-budget", "1", "--ssd-vram-budget-pinned", "2"]
        self.assertEqual(iterate.with_budget_args(["--a", "--ssd-vram-budget", "9", "--ssd-vram-budget-pinned", "9",
                                                   "--spec-draft-device", "SYCL0"], b),
                         ["--a"] + b + ["--spec-draft-device", "SYCL0"])
        self.assertEqual(iterate.with_budget_args(["--a"], []), ["--a"])
        self.add_head()
        r = self.rules()
        (v,) = self.ssd(plan(self.m, hw2(), self.g, r, ctx=4096))
        cfg = {k: x for k, x in v.items() if k not in ("label", "predicted")}
        out = tempfile.mkdtemp(prefix="qa-ae-root-")
        best = {"id": "qa0", "label": v["label"], "tg": 1.0, "pp": 2.0, "gate": {"pass": True}}
        em = loop.emit(out, model_key(self.g), {"config": cfg}, best, r)
        with open(em["config"]) as f:
            doc = json.load(f)
        self.assertTrue(doc["config"]["mounts"][0].endswith(":/ae/ssd:ro"))
        self.assertNotIn("{ssd_alias_tsv}", json.dumps(doc))
        with open(em["router_entry"]) as f:
            toml = f.read()
        self.assertIn("ready_timeout = 1200", toml)
        self.assertIn("/ae/ssd/experts.tsv", toml)


class TestRules(unittest.TestCase):
    def test_efficiency_learns(self):
        r = Rules({"facts": {}, "observations": [], "levers": []})
        self.assertEqual(r.efficiency("tg", "dense-1gpu", "llamacpp", "prod", "none")[1], "default")
        r.add_observation({"cls": "dense-1gpu", "engine": "llamacpp", "image": "prod", "split": "none",
                           "model": "a", "measured": {"tg": 30}, "ceiling": {"tg": 40}, "candidate_id": "x"})
        e, basis = r.efficiency("tg", "dense-1gpu", "llamacpp", "prod", "none")
        self.assertAlmostEqual(e, 0.75)
        r.add_observation({"cls": "dense-1gpu", "engine": "llamacpp", "image": "prod", "split": "none",
                           "model": "a", "measured": {"tg": 30}, "ceiling": {"tg": 40}, "candidate_id": "x"})
        self.assertEqual(len(r.observations), 1)                          # idempotent ingest

    def test_image_factor(self):
        r = Rules({"facts": {"baseline_image": "prod"}, "observations": [
            {"model": "m", "cls": "moe-vram", "engine": "llamacpp", "image": "prod", "split": "layer", "measured": {"pp": 1000}},
            {"model": "m", "cls": "moe-vram", "engine": "llamacpp", "image": "combo", "split": "layer", "measured": {"pp": 1500}}]})
        self.assertAlmostEqual(r.image_factor("pp", "combo", "llamacpp"), 1.5)

    def test_lever_no_tiered_crossover(self):
        r = Rules({"facts": {}, "levers": [{"lever": "spec:draft-mtp", "cls": "moe-tiered", "engine": "llamacpp",
                                            "ratio_pp": 0.5}]})
        self.assertEqual(r.lever_gain("spec:draft-mtp", "moe-vram", "llamacpp", "pp"), (1.0, 0))


class TestMeasuredBest(unittest.TestCase):
    """rules.measured_best (ITERATIONS 041a/043a): a measured config outranks every physics prediction for its model."""

    def setUp(self):
        import ae.planner as P
        self.P = P
        self.root = tempfile.mkdtemp(prefix="qa-mbest-")
        os.makedirs(os.path.join(self.root, "models", "qa"))
        self.g = "models/qa/QA-Tiny-MoE-Q4_0.gguf"
        tiny_moe(os.path.join(self.root, self.g), n_layers=8, n_expert=8)
        self.m = profile_from_gguf(read_gguf(os.path.join(self.root, self.g)))
        old = P.MODELS_ROOT
        P.MODELS_ROOT = self.root
        self.addCleanup(setattr, P, "MODELS_ROOT", old)

    def rules(self, **over):
        r = Rules(json.loads(json.dumps(RULES.data)))
        r.data.pop("measured_best", None)
        r.data["buffers"] = []
        cfg = base_config(self.m, self.g, 8192, r)
        cfg.update(image="ae-llama", devices=[0, 1], split_mode="layer", tensor_split=[5, 3], ubatch=512, batch=512,
                   threads=8)
        e = {"config": cfg, "measured": {"tg": 61.234, "tg_4k": 55.5, "pp": 987.65, "yardstick": "ae-speed-v1"},
             "src": "qa-step", "label": "ae-llama/measured-best"}
        for k, v in over.items():
            if k == "measured":
                e["measured"] = v
            else:
                e["config"][k] = v
        r.set_measured_best(model_key(self.g), e)
        return r, e

    def bare(self, r):
        r2 = Rules(json.loads(json.dumps(r.data)))
        r2.data.pop("measured_best", None)
        return r2

    def test_ranked_first_with_measured_prediction(self):
        r, e = self.rules()
        pr = plan(self.m, hw2(), self.g, r, ctx=4096)
        v = pr["variants"][0]
        self.assertEqual(v["label"], "ae-llama/measured-best")
        self.assertEqual({k: v[k] for k in e["config"]}, e["config"])
        self.assertEqual(v["ctx"], 8192)                                 # the measured ctx, >= the requested one
        p = v["predicted"]
        wl = r.fact("workload")
        self.assertEqual((p["tg"], p["pp"], p["basis"], p["measured_src"]), (61.23, 987.6, "measured-best", "qa-step"))
        self.assertEqual(p["latency_s"], round(wl["prompt"] / 987.65 + wl["gen"] / 61.234, 2))
        phys = predict(self.m, hw2(), {k: x for k, x in v.items() if k not in ("label", "predicted")}, r)
        self.assertEqual(p["physics"], {"tg": phys["tg"], "pp": phys["pp"], "latency_s": phys["latency_s"]})
        roles = {c["role"]: c for c in pr["candidates"]}
        self.assertEqual(roles["best-predicted"]["label"], "ae-llama/measured-best")
        self.assertNotEqual(roles["reference"]["label"], "ae-llama/measured-best")
        self.assertEqual(roles["reference"]["image"], r.fact("baseline_image"))
        # the rest of the plan (reference, other variants) is what the planner enumerates without the override
        base = plan(self.m, hw2(), self.g, self.bare(r), ctx=4096)
        self.assertEqual(pr["variants"][1:], base["variants"])
        self.assertEqual(pr["candidates"][0], base["candidates"][0])

    def test_other_models_and_missing_entries_unchanged(self):
        r, _ = self.rules()
        r.data["measured_best"] = {"Other-Model-abcdef": r.data["measured_best"][model_key(self.g)]}
        self.assertEqual(plan(self.m, hw2(), self.g, r, ctx=4096), plan(self.m, hw2(), self.g, self.bare(r), ctx=4096))

    def test_ignored_entries(self):
        cases = {"image unavailable": ({}, {"available_images": ["prod", "combo"]}),
                 "unknown image": ({"image": "no-such-image"}, {}),
                 "other gguf": ({"gguf": "models/qa/other.gguf"}, {}),
                 "no prefill measured": ({"measured": {"tg": 50.0, "tg_4k": 40.0, "yardstick": "ae-speed-v1"}}, {})}
        for name, (over, kw) in cases.items():
            r, e = self.rules()
            if over.get("image") == "no-such-image":
                e["config"]["image"] = "no-such-image"     # set_measured_best refuses it; written as data
            else:
                r, e = self.rules(**over)
            got = plan(self.m, hw2(), self.g, r, ctx=4096, **kw)
            self.assertFalse(any(v["label"].endswith("/measured-best") for v in got["variants"]), name)
            self.assertEqual(got, plan(self.m, hw2(), self.g, self.bare(r), ctx=4096, **kw), name)
        # measured below the requested ctx (council r5 item 1): kept at the requested ctx when the physics fit passes
        r, e = self.rules(ctx=2048)
        got = plan(self.m, hw2(), self.g, r, ctx=4096)
        v = got["variants"][0]
        self.assertEqual((v["label"], v["ctx"]), ("ae-llama/measured-best@2048", 4096))
        self.assertEqual((v["predicted"]["fit_basis"], v["predicted"]["measured_ctx"]), ("physics", 2048))
        self.assertEqual({k: v[k] for k in e["config"] if k != "ctx"}, {k: x for k, x in e["config"].items() if k != "ctx"})
        r, _ = self.rules()
        r.images["ae-llama"]["disabled"] = True
        self.assertFalse(any(v["label"].endswith("/measured-best") for v in plan(self.m, hw2(), self.g, r, ctx=4096)["variants"]))
        r, _ = self.rules()                                     # available by ref
        got = plan(self.m, hw2(), self.g, r, ctx=4096, available_images=[r.images["ae-llama"]["ref"]])
        self.assertEqual(got["variants"][0]["label"], "ae-llama/measured-best")

    def test_same_config_as_enumerated_variant_is_one_candidate(self):
        r, _ = self.rules()
        base = plan(self.m, hw2(), self.g, self.bare(r), ctx=4096)
        top = next(v for v in base["variants"] if v["image"] == "ae-llama")
        cfg = {k: v for k, v in top.items() if k not in ("label", "predicted")}
        r.data["measured_best"][model_key(self.g)]["config"] = cfg
        pr = plan(self.m, hw2(), self.g, r, ctx=4096)
        ids = [config_id(v) for v in pr["variants"]]
        self.assertEqual([config_id(v) for v in base["variants"]].count(config_id(cfg)), 1)
        self.assertEqual(ids.count(config_id(cfg)), 1)
        self.assertEqual(pr["variants"][0]["label"], "ae-llama/measured-best")
        self.assertEqual(len(pr["variants"]), len(base["variants"]))

    def test_rules_api_validates(self):
        r, e = self.rules()
        with self.assertRaises(ValueError):
            r.set_measured_best("k", dict(e, config=dict(e["config"], image="no-such-image")))
        with self.assertRaises(ValueError):
            r.set_measured_best("k", {"config": e["config"]})


class TestLearnMeasuredBest(unittest.TestCase):
    """ae/iterate.learn: a clean ae-speed v1 run that beats the stored @4K decode by more than noise is the new best."""
    G = "models/qa/QA-Absent-Q4_0.gguf"            # not on disk: learn() records no efficiency observation for it

    def setUp(self):
        from ae import iterate
        self.I = iterate
        self.ae = tempfile.mkdtemp(prefix="qa-learn-")
        os.makedirs(os.path.join(self.ae, "state", "iterations"))
        r = Rules(json.loads(json.dumps(RULES.data)), os.path.join(self.ae, "rules.json"))
        r.data.pop("measured_best", None)
        r.save()
        old = iterate.AE, iterate.probe, iterate.MODELS_ROOT
        iterate.AE, iterate.probe, iterate.MODELS_ROOT = self.ae, lambda d: hw2(), os.path.join(self.ae, "no-models")
        self.addCleanup(lambda: setattr(iterate, "AE", old[0]) or setattr(iterate, "probe", old[1])
                        or setattr(iterate, "MODELS_ROOT", old[2]))
        self.n = 0
        # speed-path tests: the G2 gate is taken as passed here (tests/test_qgate.py covers it)
        from unittest import mock
        from ae import qgate
        g = mock.patch.object(qgate, "g2_pass", return_value={"step": "qa", "cand": "qa"})
        g.start()
        self.addCleanup(g.stop)

    def rules(self):
        return Rules.load(os.path.join(self.ae, "rules.json"))

    def step(self, res: dict, engine="ae-llama-qa", ref=None, quality=True, **cfg_over):
        self.n += 1
        step = f"9{self.n:02d}-qa"
        d = os.path.join(self.ae, "state", "iterations", step)
        os.makedirs(d)
        ref = ref or RULES.images["ae-llama"]["ref"]
        cfg = {"engine": "llamacpp", "image": engine, "gguf": self.G, "devices": [0, 1], "split_mode": "layer",
               "tensor_split": [26, 22], "n_cpu_moe": 4, "ctx": 32768, "ubatch": 1024, "batch": 1024, "fa": True,
               "kv_type": "f16", "kv_offload": True, "spec": None, "threads": 16, "no_warmup": True,
               "mem_limit_gb": 31, "env": {}, "extra_args": []}
        cfg.update(cfg_over)
        doc = {"step": step, "engine": engine, "engines": {engine: {"ref": ref}},
               "models": [{"slot": "qa", "gguf": self.G, "config": cfg}]}
        mk = model_key(self.G)
        r = dict({"yardstick": "ae-speed-v1", "tg": 10.0, "tg_4k": 8.0, "pp": 100.0, "swap_in_mb": 0.0,
                  "smoke": {"score": 9}}, **res)
        with open(os.path.join(d, "plan.json"), "w") as f:
            json.dump(doc, f)
        with open(os.path.join(d, mk + ".json"), "w") as f:
            json.dump(r, f)
        with open(os.path.join(d, "decision.json"), "w") as f:
            json.dump({"rows": [{"slot": "qa", "model": mk, "quality": {"pass": quality}}]}, f)
        self.I.learn(step)
        return step, self.rules().measured_best.get(mk)

    def test_first_and_better_runs_update(self):
        # protocol C1 rule 5: a config is promoted only after TWO confirming runs (two steps, same config)
        mk = model_key(self.G)
        s1, e = self.step({})
        self.assertIsNone(e)                                              # one run: pending, not promoted
        self.assertEqual(len(self.rules().data["measured_best_pending"][mk]), 1)
        step, e = self.step({"tg": 10.4, "tg_4k": 8.2})                   # second run of the same config
        self.assertEqual(e["src"], step)
        self.assertEqual(e["label"], "ae-llama/measured-best")
        self.assertEqual(e["config"]["image"], "ae-llama")              # engine key -> rules image of the same ref
        self.assertEqual(e["config"]["gguf"], self.G)
        self.assertEqual(e["measured"], {"tg": 10.2, "tg_4k": 8.1, "pp": 100.0, "yardstick": "ae-speed-v1",
                                         "confirming_runs": 2})          # the mean of the two runs
        self.assertNotIn(mk, self.rules().data["measured_best_pending"])
        _, e2 = self.step({"tg": 12.0, "tg_4k": 8.2})                   # +1 % @4K: inside noise (3 %)
        self.assertEqual(e2["src"], step)
        s3, e3 = self.step({"tg": 9.0, "tg_4k": 8.5, "pp": 90.0}, n_cpu_moe=6)       # +5 % @4K, first run: pending
        self.assertEqual(e3["src"], step)
        step4, e4 = self.step({"tg": 9.2, "tg_4k": 8.7, "pp": 92.0}, n_cpu_moe=6)    # second run: new best
        self.assertEqual((e4["src"], e4["config"]["n_cpu_moe"], e4["measured"]["tg_4k"]), (step4, 6, 8.6))
        self.I.learn(step4)                                               # idempotent
        self.assertEqual(self.rules().measured_best[mk], e4)

    def test_two_runs_must_be_the_same_config(self):
        _, e = self.step({})
        _, e = self.step({}, n_cpu_moe=6)                                 # a different config does not confirm
        self.assertIsNone(e)

    def test_cache_unstable_run_is_not_a_confirming_run(self):
        self.step({})
        _, e = self.step({"c1": {"cache_unstable": True, "majflt_window": 12}})
        self.assertIsNone(e)
        _, e = self.step({})                                              # the clean second run
        self.assertIsNotNone(e)

    def test_rejected_runs(self):
        cases = {"error": ({"error": "boom"}, {}, {}), "swap": ({"swap_in_mb": 900.0}, {}, {}),
                 "container swap": ({"container_swap": {"peak_mb": 500}}, {}, {}),
                 "prefill only": ({"tg_4k": None}, {}, {}), "other yardstick": ({"yardstick": "legacy"}, {}, {}),
                 "quality failed": ({}, {"quality": False}, {}),
                 "ssd tier": ({}, {}, {"tiered_by": "inferssd-sink", "n_cpu_moe": 0}),
                 "unknown image ref": ({}, {"ref": "qa-unknown:tag"}, {})}
        for name, (res, kw, cfg) in cases.items():
            _, e = self.step(dict(res, tg_4k=res.get("tg_4k", 50.0)) if "tg_4k" not in res else res, **kw, **cfg)
            self.assertIsNone(e, name)
            self.assertNotIn(model_key(self.G), self.rules().data.get("measured_best_pending", {}), name)   # not even pending
        # learned facts and observations survive the measured-best update (rules.save of the same document)
        self.assertIn("ssd_tier_free_mib", self.rules().facts)


class TestQuality(unittest.TestCase):
    def test_parse_kld(self):
        txt = """====== Perplexity statistics ======
Mean PPL(Q)                   :   6.123456 ±   0.1
Mean PPL(base)                :   6.100000 ±   0.1
Mean PPL(Q)/PPL(base)         :   1.003845 ±   0.0001
====== KL divergence statistics ======
Mean    KLD:   0.001234 ±   0.000040
Maximum KLD:   0.456000
99.9%   KLD:   0.120000
99.0%   KLD:   0.030000
====== Token probability statistics ======
Same top p: 98.765 ± 0.123 %"""
        k = quality.parse_kld(txt)
        self.assertAlmostEqual(k["kld_mean"], 0.001234)
        self.assertAlmostEqual(k["kld_p99"], 0.03)
        self.assertAlmostEqual(k["top1"], 0.98765)
        self.assertAlmostEqual(k["ppl_ratio"], 1.003845)

    def test_partial_kl(self):
        p = {"a": math.log(0.7), "b": math.log(0.2)}
        self.assertAlmostEqual(quality.partial_kl(p, dict(p)), 0.0, places=9)
        q = {"a": math.log(0.2), "b": math.log(0.7)}
        self.assertGreater(quality.partial_kl(p, q), 0.3)

    def test_compare_g2_stops_at_divergence(self):
        s = lambda t: {"tok": t, "top": {t: math.log(0.9), "z": math.log(0.05)}}
        ref = [[s("1"), s("2"), s("3")]]
        cand = [[s("1"), s("9"), s("3")]]
        r = quality.compare_g2(ref, cand)
        self.assertEqual(r["positions"], 2)
        self.assertEqual(r["mean_prefix"], 1)

    def test_smoke_checks(self):
        self.assertTrue(quality.check_smoke(0, "<think>hmm</think>391"))
        self.assertTrue(quality.check_smoke(4, '```json\n{"name": "QA-Tester", "count": 3}\n```'))
        self.assertFalse(quality.check_smoke(6, "ONE TWO three"))
        self.assertTrue(quality.check_smoke(6, "ONE TWO THREE"))

    def test_gate(self):
        thr = RULES.fact("quality_gate")
        steps = [[{"tok": str(i), "top": {str(i): -0.1, "x": -3.0}} for i in range(20)] for _ in range(4)]
        ref = {"g2_steps": steps, "smoke": {"score": 9}}
        good = {"g2_steps": steps, "smoke": {"score": 9}, "g1": {"kld_mean": 0.002, "kld_p99": 0.02,
                                                                   "ppl_ratio": 1.001, "top1": 0.98}}
        self.assertTrue(quality.gate(good, ref, thr, False)["pass"])
        bad = dict(good, g1={"kld_mean": 0.2, "kld_p99": 2, "ppl_ratio": 1.2, "top1": 0.8})
        self.assertFalse(quality.gate(bad, ref, thr, False)["pass"])
        worse_smoke = dict(good, smoke={"score": 6})
        self.assertFalse(quality.gate(worse_smoke, ref, thr, False)["pass"])


class TestStore(unittest.TestCase):
    def test_seal_and_cap(self):
        st = Store(tempfile.mkdtemp())
        mk = model_key("models/x/QA-Model.gguf")
        cfgs = [{"engine": "llamacpp", "n": i} for i in range(4)]
        ids = [st.create(mk, c, {"role": "t"}) for c in cfgs]
        for cid in ids[:3]:
            st.reserve_pass(mk, cid)
        st.reserve_pass(mk, ids[0])                                      # re-queued job: same id, no new pass
        with self.assertRaises(SealError):
            st.reserve_pass(mk, ids[3])
        st.write_result(mk, ids[0], {"tg": 1})
        st.seal(mk, ids[0], "completed")
        self.assertTrue(st.verify(mk, ids[0]))
        with self.assertRaises(SealError):
            st.write_result(mk, ids[0], {"tg": 2})
        # tampering breaks the seal
        with open(os.path.join(st.cdir(mk, ids[0]), "result.json"), "a") as f:
            f.write(" ")
        self.assertFalse(st.verify(mk, ids[0]))

    def test_staleness(self):
        st = Store(tempfile.mkdtemp())
        st.set_best("m", {"model_fp": "a", "hw_fp": "h", "image": "prod", "image_id": "sha:1"})
        self.assertEqual(st.staleness("m", "a", {"prod": "sha:1"}, "h"), [])
        self.assertIn("image prod changed", st.staleness("m", "a", {"prod": "sha:2"}, "h"))
        self.assertIn("hardware changed", st.staleness("m", "a", {}, "h2"))


class TestLaunch(unittest.TestCase):
    def test_argv(self):
        cfg = {"engine": "llamacpp", "image": "prod", "gguf": "models/x.gguf", "devices": [0, 1],
               "split_mode": "layer", "tensor_split": [36, 13], "n_cpu_moe": 29, "ctx": 40960, "ubatch": 2048,
               "batch": 2048, "fa": True, "kv_type": "f16", "kv_offload": True,
               "spec": {"type": "draft-mtp", "n_max": 3}, "threads": 16, "no_warmup": True, "mem_limit_gb": 31,
               "env": {"GGML_SYCL_DEV2DEV_MEMCPY": "2"}}
        a = server_argv(cfg, RULES.images, "ae-run", 18295, "qa")
        s = " ".join(a)
        for frag in ("--name ae-run", "--device /dev/dri/renderD128", "--device /dev/dri/renderD129",
                     "-ts 36,13", "--n-cpu-moe 29", "--memory=31g", "--no-warmup", "--spec-type draft-mtp",
                     "-e GGML_SYCL_DEV2DEV_MEMCPY=2", "127.0.0.1:18295:8080", "/srv/noevia-models:/m:ro"):
            self.assertIn(frag, s)
        cfg["image"] = "combo"
        pa = " ".join(perplexity_argv(cfg, RULES.images, "ae-ppl", "/tmp/w", "t.txt", "b.kld", "kld", 4))
        self.assertIn("/app/llama", pa)
        self.assertIn("--kl-divergence", pa)
        self.assertNotIn("--spec-type", pa)

    def test_draft_ubatch_flag(self):
        """council r5 item 3: draft_ubatch adds --spec-draft-n-ubatch after the draft model; absent = today's argv."""
        cfg = {"engine": "llamacpp", "image": "prod", "gguf": "models/x.gguf", "devices": [0, 1],
               "split_mode": "layer", "tensor_split": [26, 22], "n_cpu_moe": 0, "ctx": 135168, "ubatch": 1024,
               "batch": 2048, "fa": True, "kv_type": "f16", "kv_offload": True,
               "spec": {"type": "draft-mtp", "n_max": 2, "model": "m/mtp.gguf"}, "env": {}}
        plain = server_argv(cfg, RULES.images, "ae-run", 18295, "qa")
        self.assertNotIn("--spec-draft-n-ubatch", plain)
        a = server_argv(dict(cfg, draft_ubatch=256), RULES.images, "ae-run", 18295, "qa")
        i = a.index("--spec-draft-n-ubatch")
        self.assertEqual(a[i - 2:i + 2], ["--spec-draft-ngl", "99", "--spec-draft-n-ubatch", "256"])
        self.assertEqual(a[:i] + a[i + 2:], plain)                      # nothing else moved
        head_less = dict(cfg, draft_ubatch=256, spec={"type": "draft-mtp", "n_max": 2})   # attached MTP: no draft context
        self.assertNotIn("--spec-draft-n-ubatch", server_argv(head_less, RULES.images, "ae-run", 18295, "qa"))

    def test_config_id_ignores_annotations(self):
        a = {"engine": "llamacpp", "x": 1}
        self.assertEqual(config_id(a), config_id(dict(a, label="l", predicted={"tg": 1})))


class _Fake(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/completion":
            n = body["n_predict"]
            probs = [{"id": i, "token": str(i), "logprob": -0.1,
                      "top_logprobs": [{"id": i, "token": str(i), "logprob": -0.1}, {"id": 99, "token": "z", "logprob": -3}]}
                     for i in range(n)] if body.get("n_probs") else None
            r = {"content": "QA text " * 4, "timings": {"predicted_per_second": 42.0, "prompt_per_second": 900.0,
                                                         "prompt_n": 4000, "draft_n": 10, "draft_n_accepted": 8}}
            if probs:
                r["completion_probabilities"] = probs
            self._send(r)
        else:
            answers = ["391", "29", "2, 3, 5, 7, 11", "enigneotua", '{"name": "QA-Tester", "count": 3}', "30",
                       "RED BLUE GREEN", "Au", "Yes", "210"]
            q = body["messages"][0]["content"]
            i = [s[0] for s in quality.SMOKE].index(q)
            self._send({"choices": [{"message": {"content": answers[i]}}]})


class TestBench(unittest.TestCase):
    def test_measure_against_fake_server(self):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            bench.Client(url).wait_healthy(10)
            r = bench.measure(url, log=lambda *_: None, quick=True)
        finally:
            srv.shutdown()
        self.assertEqual(r["tg"], 42.0)
        self.assertEqual(r["pp"], 900.0)
        self.assertAlmostEqual(r["draft_acceptance"], 0.8)
        self.assertEqual(r["smoke"]["score"], 10)
        self.assertTrue(r["g2_has_probs"])
        g = quality.compare_g2(r["g2_steps"], r["g2_steps"])
        self.assertEqual(g["top1"], 1.0)
        self.assertAlmostEqual(g["kl_mean"], 0.0, places=9)

    def test_synth_deterministic(self):
        self.assertEqual(bench.synth_text(50, 1), bench.synth_text(50, 1))
        self.assertNotEqual(bench.synth_text(50, 1), bench.synth_text(50, 2))


class TestProbe(unittest.TestCase):
    def test_pcie_link_uses_root_port(self):
        d = tempfile.mkdtemp()
        root = os.path.join(d, "pci0000:00", "0000:00:06.0")
        sw = os.path.join(root, "0000:02:00.0")
        ep = os.path.join(sw, "0000:03:01.0", "0000:04:00.0")
        os.makedirs(ep)
        for p, s, w in ((root, "32.0 GT/s PCIe", "8"), (sw, "32.0 GT/s PCIe", "8"), (ep, "2.5 GT/s PCIe", "1")):
            for fn, v in (("current_link_speed", s), ("current_link_width", w)):
                with open(os.path.join(p, fn), "w") as f:
                    f.write(v)
        self.assertEqual(pcie_link(ep), (32.0, 8))


if __name__ == "__main__":
    unittest.main()


class TestMemWatchdog(unittest.TestCase):
    def test_trips_and_removes_container(self):
        import time
        from ae import runner
        calls = []
        orig_mi, orig_docker = runner.meminfo, runner.docker
        runner.meminfo = lambda: {"MemAvailable": int(10e9)}
        runner.docker = lambda *a, **k: calls.append(a)
        try:
            with runner.MemWatchdog(["ae-run"], floor_gb=18) as wd:
                time.sleep(1.5)
        finally:
            runner.meminfo, runner.docker = orig_mi, orig_docker
        self.assertIsNotNone(wd.tripped)
        self.assertIn(("rm", "-f", "ae-run"), calls)

    def test_preflight(self):
        from ae import runner
        orig = runner.meminfo
        runner.meminfo = lambda: {"MemAvailable": int(30e9)}
        try:
            self.assertTrue(runner.preflight(RULES, 0)[0])        # 30 >= 18 + 8
            self.assertFalse(runner.preflight(RULES, 10)[0])      # 30 < 36
        finally:
            runner.meminfo = orig
