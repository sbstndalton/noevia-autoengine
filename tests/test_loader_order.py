"""Council r4 (r3 item 10 shrunk): cachectl preload reads the load-bound bytes in file order, then the draft. That only
reads ahead of the loader while the loader uploads its buffer contexts in (lazy, buffer-type name) order with the
tensors of each context in creation order, so CPU_REPACK, then SYCL0 before SYCL1. These tests fail if the fork's
loader changes that order; re-check rust/cachectl preload_plan before updating them."""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ae import c1                                                    # noqa: E402

SRC = os.path.join(ROOT, "engine", "llama", "src")


def read(name: str) -> str:
    with open(os.path.join(SRC, name)) as f:
        return f.read()


class LoaderContextOrder(unittest.TestCase):
    def test_ctx_map_key_order(self):
        h = read("llama-model-loader.h")
        m = re.search(r"struct ctx_key_comparator \{(.*?)\n    \};", h, re.S)
        self.assertIsNotNone(m, "ctx_key_comparator is gone from llama-model-loader.h")
        body = re.sub(r"\s+", " ", m.group(1))
        self.assertIn("if (lhs.lazy != rhs.lazy) { return lhs.lazy < rhs.lazy; }", body)
        self.assertIn("return strcmp(ggml_backend_buft_name(lhs.buft), ggml_backend_buft_name(rhs.buft)) < 0;", body)
        self.assertRegex(h, r"std::map<ctx_key, ggml_context_ptr, ctx_key_comparator> ctx_map;")

    def test_load_loop_follows_ctx_map(self):
        s = read("llama-model.cpp")
        # ctx_bufs is filled in ctx_map order ...
        self.assertEqual(len(re.findall(r"for \(auto & \[ctx_key, ctx_ptr\] : ml\.ctx_map\)", s)), 1)
        i_load = s.index("    // load tensor data\n    for (auto & [ctx, bufs] : ctx_bufs) {")
        i_fill = s.index("for (auto & [ctx_key, ctx_ptr] : ml.ctx_map)")
        between = s[i_fill:i_load]
        # ... and only reordered without mmap (the live configs all mmap)
        reorders = re.findall(r"std::(?:stable_)?(?:partition|sort|reverse|rotate|shuffle)\(ctx_bufs", between)
        self.assertEqual(reorders, ["std::stable_partition(ctx_bufs"])
        self.assertRegex(between, r"if \(!ml\.use_mmap\) \{\s*std::stable_partition\(ctx_bufs")
        self.assertNotRegex(between, r"ctx_bufs\.(?:insert|emplace)\(")

    def test_tensors_upload_in_context_order(self):
        s = read("llama-model-loader.cpp")
        i = s.index("bool llama_model_loader::load_all_data(")
        body = s[i:s.index("\n}\n", i)]
        self.assertIn("for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {", body)

    def test_buffer_names_sort_as_preload_assumes(self):
        names = ["SYCL1", "CPU_REPACK", "SYCL0", "CPU_Mapped", "SYCL_Host"]
        self.assertEqual(sorted(names, key=lambda n: n.encode()), ["CPU_Mapped", "CPU_REPACK", "SYCL0", "SYCL1", "SYCL_Host"])

    def test_load_order_from_log(self):
        line = ("0.06.100.000 I load_all_data: AE_LOAD_TIMING upload loop {s} s (tensor_set 1.0 s, staging waits 0.000 s, "
                "file reads 0.000 s), 9 tensors of a {g} GiB model (2 files), in place 0.00 GiB, per buffer: {b} 1.000 s 1.00 GiB\n")
        log = "".join(line.format(s=1, g=g, b=b) for g, b in
                      (("70.12", "CPU_Mapped"), ("70.12", "CPU_REPACK"), ("70.12", "SYCL0"), ("70.12", "SYCL1"), ("1.10", "SYCL1")))
        self.assertEqual(c1.load_order(c1.cold_from_log(log)), ["CPU_Mapped", "CPU_REPACK", "SYCL0", "SYCL1"])
        self.assertEqual(c1.load_order({}), [])


if __name__ == "__main__":
    unittest.main()
