#!/usr/bin/env python3
"""sycl/tools/q36_port.py - the mechanical part of the strata-q36 SYCL port.

    python3 sycl/tools/q36_port.py src/qwen35/q36_engine.cu sycl/src/qwen35/q36_engine.dp.cpp
    python3 sycl/tools/q36_port.py src/qwen35/q36_kernels.cuh sycl/src/qwen35/q36_kernels.dp.hpp

Rewrites the CUDA launch syntax (k<<<g, b, shm, s>>>(args) -> Q36_LAUNCH(s, g, b, (k), args)), the __shared__ arrays
(-> Q36_SHARED) and the CUDA includes; everything else maps through sycl/src/qwen35/q36_cuda_compat.hpp.  The hand
edits of the port (multi-device layer split, the forced eager mode) are applied on top of this output as a patch
(sycl/src/qwen35/q36_engine.port.patch) so the port can be regenerated when upstream changes.
"""
import re
import sys


def split_top(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{<" and not (ch == "<" and False):
            depth += ch in "([{"
        if ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    return out


def port_launches(src):
    res, i = "", 0
    pat = re.compile(r"([A-Za-z_][\w:]*(?:<[^<>;]*>)?)\s*<<<")
    while True:
        m = pat.search(src, i)
        if not m:
            res += src[i:]
            return res
        j = src.index(">>>", m.end())
        cfg = split_top(src[m.end():j].replace("\\\n", " "))
        g, b = cfg[0], cfg[1]
        st = cfg[3] if len(cfg) > 3 else "nullptr"
        k = j + 3
        while src[k] in " \t":
            k += 1
        assert src[k] == "(", src[m.start():k + 20]
        # empty argument list?
        rest = src[k + 1:]
        empty = rest.lstrip().startswith(")")
        res += src[i:m.start()] + "Q36_LAUNCH(%s, %s, %s, (%s)%s" % (st, g, b, m.group(1), "" if empty else ", ")
        i = k + 1
    return res


def port_shared(src):
    def rep(m):
        indent, ty, decls = m.group(1), m.group(2), m.group(3)
        out = []
        for d in split_top(decls):
            dm = re.match(r"(\**)\s*(\w+)\s*((?:\[[^\]]+\])+)$", d.strip())
            assert dm, d
            stars, name, dims = dm.groups()
            out.append("%sQ36_SHARED(%s%s%s, %s);" % (indent, ty, stars, dims, name))
        return "\n".join(out)
    return re.sub(r"^([ \t]*)__shared__\s+((?:const\s+)?[\w:]+(?:\s*\*)?)\s+([^;]+);", rep, src, flags=re.M)


def main():
    src = open(sys.argv[1]).read()
    src = re.sub(r'#include <(cublas_v2|cuda_fp16|cuda_runtime|cuda)\.h>\n', "", src)
    src = src.replace('#include "q36_kernels.cuh"', '#include "q36_kernels.dp.hpp"')
    if sys.argv[1].endswith(".cuh"):
        src = src.replace("#pragma once\n", '#pragma once\n#include "q36_cuda_compat.hpp"\n', 1)
    else:
        src = src.replace('#include "strata/artifact/gguf_reader.hpp"',
                          '#include "q36_cuda_compat.hpp"\n#include "strata/artifact/gguf_reader.hpp"', 1)
    src = port_shared(src)
    src = port_launches(src)
    open(sys.argv[2], "w").write(src)


if __name__ == "__main__":
    main()
