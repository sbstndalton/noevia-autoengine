#!/usr/bin/env python3
"""Convert an engine MoE-cache trace (LLAMA_MOE_CACHE_TRACE, magic MCT1) into the AECT0001 routing trace read by expert_usage.py.
A record with n_ids == n_used * T is T tokens of one layer; T <= 8 is treated as decode (incl. MTP verify rows), larger as prefill.
usage: mct1_to_aect.py in.mct out.bin   |   mct1_to_aect.py --selftest"""
import sys, struct, io
def convert(fin, fout):
    b = fin.read(); assert b[:4] == b"MCT1", "not MCT1"
    p = 4; n_layer, n_used, n_group = struct.unpack_from("<III", b, p); p += 12
    for _ in range(n_group):
        dev, n_exp, nl = struct.unpack_from("<III", b, p); p += 12 + 4 * nl
        p += 8 * 5                                   # f64 split, split_sum, u64 group host bytes, device host bytes, alignment
        nt, = struct.unpack_from("<I", b, p); p += 4 + 8 * nt
    out = io.BytesIO(); out.write(b"AECT0001"); mode = None; dec = pre = 0
    while p + 12 <= len(b):
        il, nu, nid = struct.unpack_from("<iii", b, p); p += 12
        if p + 4 * nid > len(b): break
        ids = struct.unpack_from("<%di" % nid, b, p); p += 4 * nid
        T = nid // nu
        for t in range(T if T <= 8 else 0):
            if mode != 1: out.write(b"\x01" + struct.pack("<QQB", 0, 0, 1)); mode = 1
            out.write(b"\x02" + struct.pack("<HB", il, nu) + struct.pack("<%dH" % nu, *ids[t * nu:(t + 1) * nu])); dec += 1
        if T > 8:
            if mode != 0: out.write(b"\x01" + struct.pack("<QQB", 0, 0, 0)); mode = 0
            out.write(b"\x03" + struct.pack("<HIB", il, T, nu) + struct.pack("<%dH" % (T * nu), *ids)); pre += 1
    fout.write(out.getvalue()); return dec, pre
if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        hdr = b"MCT1" + struct.pack("<III", 2, 2, 1) + struct.pack("<III", 0, 8, 2) + struct.pack("<II", 0, 1) + struct.pack("<ddQQQ", 1.0, 1.0, 1, 1, 1) + struct.pack("<I", 1) + struct.pack("<Q", 100)
        rec = lambda il, nu, ids: struct.pack("<iii", il, nu, len(ids)) + struct.pack("<%di" % len(ids), *ids)
        src = hdr + rec(0, 2, [1, 2]) + rec(1, 2, [3, 4, 5, 6]) + rec(0, 2, list(range(20)))
        o = io.BytesIO(); print(convert(io.BytesIO(src), o)); assert o.getvalue()[:8] == b"AECT0001"; print("selftest ok")
    else:
        print(convert(open(sys.argv[1], "rb"), open(sys.argv[2], "wb")))
