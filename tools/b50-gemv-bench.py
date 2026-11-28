#!/usr/bin/env python3
"""Model-free GEMV weight throughput on the existing ggml SYCL backend."""
import argparse
import ctypes as C
import hashlib
import json
import os
import statistics
import time


class InitParams(C.Structure):
    _fields_ = [("mem_size", C.c_size_t), ("mem_buffer", C.c_void_p), ("no_alloc", C.c_bool)]


class Ggml:
    def __init__(self):
        ggml = C.CDLL("/app/libggml.so", mode=C.RTLD_GLOBAL)
        ptr = C.c_void_p
        i64 = C.c_int64
        size = C.c_size_t
        for alias, name, result, arguments in (
            ("open", "ggml_backend_init_by_name", ptr, [C.c_char_p, C.c_char_p]),
            ("close", "ggml_backend_free", None, [ptr]),
            ("context", "ggml_init", ptr, [InitParams]),
            ("free_context", "ggml_free", None, [ptr]),
            ("tensor", "ggml_new_tensor_2d", ptr, [ptr, C.c_int, i64, i64]),
            ("mul", "ggml_mul_mat", ptr, [ptr, ptr, ptr]),
            ("graph", "ggml_new_graph_custom", ptr, [ptr, size, C.c_bool]),
            ("expand", "ggml_build_forward_expand", None, [ptr, ptr]),
            ("alloc", "ggml_backend_alloc_ctx_tensors", ptr, [ptr, ptr]),
            ("alloc_buffer", "ggml_backend_alloc_buffer", ptr, [ptr, size]),
            ("clear_buffer", "ggml_backend_buffer_clear", None, [ptr, C.c_uint8]),
            ("free_buffer", "ggml_backend_buffer_free", None, [ptr]),
            ("set", "ggml_backend_tensor_set", None, [ptr, ptr, size, size]),
            ("get", "ggml_backend_tensor_get", None, [ptr, ptr, size, size]),
            ("nbytes", "ggml_nbytes", size, [ptr]),
            ("quant", "ggml_quantize_chunk", size, [C.c_int, ptr, ptr, i64, i64, i64, ptr]),
            ("compute", "ggml_backend_graph_compute", C.c_int, [ptr, ptr]),
            ("submit", "ggml_backend_graph_compute_async", C.c_int, [ptr, ptr]),
            ("sync", "ggml_backend_synchronize", None, [ptr]),
        ):
            fn = getattr(ggml, name)
            fn.restype, fn.argtypes = result, arguments
            setattr(self, alias, fn)


def benchmark(g, backend, args, quant):
    kind = {"q4_k": 12, "q8_0": 8, "q6_k": 14}[quant]
    ctx = g.context(InitParams(1 << 20, None, True))
    if not ctx:
        raise RuntimeError("ggml metadata allocation failed")
    buf = ballast = None
    try:
        w = g.tensor(ctx, kind, args.cols, args.rows)
        x = g.tensor(ctx, 0, args.cols, 1)
        y = g.mul(ctx, w, x)
        graph = g.graph(ctx, 16, False)
        g.expand(graph, y)
        if args.ballast_mib and args.late:
            ballast = allocate_ballast(g, backend, args.ballast_mib)
        buf = g.alloc(ctx, backend)
        if not buf:
            raise RuntimeError("ggml device allocation failed")

        # Quantize one deterministic nonzero row, then tile it over a cache-cold matrix.
        row_type = C.c_float * args.cols
        source = row_type(*[((i * 7) % 251 - 125) / 127 for i in range(args.cols)])
        input_row = row_type(*[((i * 11) % 113 - 56) / 61 for i in range(args.cols)])
        weight_bytes = g.nbytes(w)
        quantized = C.create_string_buffer(weight_bytes // args.rows)
        if g.quant(kind, source, quantized, 0, 1, args.cols, None) != len(quantized):
            raise RuntimeError("quantized row size mismatch")
        w_data = quantized.raw * args.rows
        g.set(w, C.c_char_p(w_data), 0, weight_bytes)
        g.set(x, input_row, 0, C.sizeof(input_row))
        if args.ballast_mib and not args.late:
            ballast = allocate_ballast(g, backend, args.ballast_mib)

        def timed(op):
            start = time.perf_counter_ns()
            if op(backend, graph) != 0:
                raise RuntimeError(f"graph compute failed for {quant}")
            return time.perf_counter_ns() - start

        first_ns = timed(g.compute)
        for _ in range(4):
            timed(g.compute)
        samples = [timed(g.compute) for _ in range(args.samples)]
        result = (C.c_float * args.rows)()
        g.get(y, result, 0, C.sizeof(result))
        if not all(result[0] == x for x in result) or not abs(result[0]) < 1000 or result[0] == 0:
            raise RuntimeError(f"unexpected GEMV output for {quant}: {result[:4]}")
        ns = statistics.median(samples)
        # Each async call is drained before the next sample, outside the measured interval.
        submit_ns = []
        for _ in range(20):
            submit_ns.append(timed(g.submit))
            g.sync(backend)
        return {
            "quant": quant, "cols": args.cols, "rows": args.rows,
            "weight_bytes": weight_bytes, "first_ms": first_ns / 1e6,
            "median_ms": ns / 1e6, "effective_weight_GBps": weight_bytes / ns,
            "enqueue_us": statistics.median(submit_ns) / 1e3,
            "opt": os.environ.get("GGML_SYCL_ENABLE_OPT", "1"),
            "dmmv": os.environ.get("GGML_SYCL_PRIORITIZE_DMMV", "0"),
            "ballast_mib": args.ballast_mib, "weight_allocated_late": args.late,
            "output_sha256": hashlib.sha256(bytes(result)).hexdigest(),
            "first_output_f32": result[0],
        }
    finally:
        if buf:
            g.free_buffer(buf)
        if ballast:
            g.free_buffer(ballast)
        g.free_context(ctx)


def allocate_ballast(g, backend, mib):
    buffer = g.alloc_buffer(backend, mib << 20)
    if not buffer:
        raise RuntimeError("ballast allocation failed")
    g.clear_buffer(buffer, 1)
    return buffer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cols", type=int, default=5120)
    parser.add_argument("--rows", type=int, default=17408)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--ballast-mib", type=int, default=0)
    parser.add_argument("--late", action="store_true")
    parser.add_argument("quants", nargs="+", choices=["q4_k", "q8_0", "q6_k"])
    args = parser.parse_args()
    if not 256 <= args.cols <= 8192 or args.cols % 256 or not 1 <= args.rows <= 124160:
        parser.error("expected cols 256..8192 divisible by 256 and rows 1..124160")
    if not 1 <= args.samples <= 500 or not 0 <= args.ballast_mib <= 8000:
        parser.error("expected 1..500 samples and ballast of 0..8000 MiB")
    api = Ggml()
    backend = api.open(b"SYCL0", None)
    if not backend:
        raise RuntimeError("SYCL0 backend unavailable")
    try:
        for quant in args.quants:
            print(json.dumps(benchmark(api, backend, args, quant)), flush=True)
    finally:
        api.close(backend)


if __name__ == "__main__":
    main()
