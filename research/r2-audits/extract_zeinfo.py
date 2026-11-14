# Extract every zebin's .ze_info (YAML) from a SYCL AOT shared library (spir64_gen bundle).
#   python3 -I extract_zeinfo.py libggml-sycl.so OUTDIR   -> OUTDIR/NNN.yaml
import mmap, struct, sys, os
f = open(sys.argv[1], 'rb'); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
os.makedirs(sys.argv[2], exist_ok=True)
i, n = 1, 0
while True:
    i = m.find(b'\x7fELF', i)
    if i < 0:
        break
    if m[i + 4] == 2 and struct.unpack_from('<H', m, i + 18)[0] == 205:  # ELF64, EM_INTELGT
        shoff, = struct.unpack_from('<Q', m, i + 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from('<HHH', m, i + 0x3a)
        secs = [struct.unpack_from('<IIQQQQIIQQ', m, i + shoff + k * shentsize) for k in range(shnum)]
        so = secs[shstrndx][4]
        def nm(o):
            e = m.find(b'\0', i + so + o); return m[i + so + o:e].decode()
        for s in secs:
            if nm(s[0]) == '.ze_info':
                open(f'{sys.argv[2]}/{n:03d}.yaml', 'wb').write(m[i + s[4]:i + s[4] + s[5]]); n += 1
    i += 4
print(n, 'ze_info sections')
