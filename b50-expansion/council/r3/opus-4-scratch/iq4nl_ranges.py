# Header-only: print file, absolute offset, nbytes, dims of IQ4_NL *_exps tensors below layer ncm (the CPU_REPACK set).
import sys, re, struct, importlib.util
src = open(sys.argv[1]).read().split("def tensors(path):")[0]
g = {}; exec(src, g)
rd, rstr, skip_val, QS, TN = g["rd"], g["rstr"], g["skip_val"], g["QS"], g["TN"]
ncm = int(sys.argv[3])
for p in sys.argv[2].split(","):
    with open(p, "rb") as f:
        f.read(4); rd(f, "I"); (nt,) = rd(f, "Q"); (nkv,) = rd(f, "Q"); align = 32
        for _ in range(nkv):
            k = rstr(f); (t,) = rd(f, "I")
            if k == "general.alignment": (align,) = rd(f, "I")
            else: skip_val(f, t)
        infos = []
        for _ in range(nt):
            name = rstr(f); (nd,) = rd(f, "I"); dims = rd(f, "Q"*nd); (ty,) = rd(f, "I"); (off,) = rd(f, "Q")
            infos.append((name, dims, ty, off))
        base = (f.tell() + align - 1) // align * align
    for name, dims, ty, off in infos:
        m = re.match(r"blk\.(\d+)\.ffn_\w+_exps", name)
        if m and int(m.group(1)) < ncm and TN.get(ty) == "IQ4_NL":
            ne = 1
            for d in dims: ne *= d
            bs, ts = QS[ty]
            print(p, base + off, ne // bs * ts, *dims)
