#!/usr/bin/env python3
"""Planning helper for the ladder step `ctx` (long-context filled-prompt needle test).

  ctx-plan.py native GGUF                    print the native maximum context (GGUF key <arch>.context_length)
  ctx-plan.py plan CONF GGUF [--thinking] [--big] [--sizes a,b,..]
        one line per rung, tab separated: SIZE  EST_MIN  TIMEOUT_S  IDLE_S  NOTE.  Lines starting with "#" are notes.
        Default walk: 131072 (the floor), then the native maximum if it is larger (32768 is covered by the other steps).
        A size above the native maximum is never planned (no context extension). A rung whose estimate passes
        90 minutes is cut down to the largest size that stays under it, and the note says so.
  ctx-plan.py est CONF GGUF SIZE [--thinking] [--big]      the same line for one size (no cap applied)
  ctx-plan.py table                          Context rows for MODEL-SCORECARD.md from results/ctx/*/*/result.json

Time estimate: prompt-processing speed measured for this conf (an earlier ctx run if there is one, else the
`timing` step's 14K row, the numbers MODEL-SCORECARD.md quotes; else the same model's Q8 conf; else an assumed
1500 tok/s, flagged). Long prompts are slower per token, so the speed is scaled by 1/(1 + fill/131072). The estimate is an upper one: it allows
the full answer cap; the first 17 real runs took a third to a half of it.
"""
import glob, json, math, os, re, struct, sys

LAD = os.path.dirname(os.path.abspath(__file__))
FLOOR = 128000            # the owner's "128K" floor, in tokens
WALK = [131072]  # owner 2026-11-17: the 128K floor is always tested; 65536 only on request (--steps ctx-65536)
MAX_EST_MIN = 90
T = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}


def gguf_native(path):
    """(architecture, context_length) from the GGUF header. Same reader as ggufmeta.py."""
    def rs(f):
        n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode('utf-8', 'replace')
    def rv(f, t):
        if t == 8: return rs(f)
        if t == 9:
            et, n = struct.unpack('<IQ', f.read(12))
            if et in T: f.seek(struct.calcsize(T[et]) * n, 1); return None
            for _ in range(n): rv(f, et)
            return None
        return struct.unpack(T[t], f.read(struct.calcsize(T[t])))[0]
    with open(path, 'rb') as f:
        if f.read(4) != b'GGUF': raise SystemExit("not a GGUF file: " + path)
        _ver, _nt, nkv = struct.unpack('<IQQ', f.read(20)); arch = None; ctx = {}
        for _ in range(nkv):
            k = rs(f); t, = struct.unpack('<I', f.read(4)); v = rv(f, t)
            if k == 'general.architecture': arch = v
            if k.endswith('.context_length'): ctx[k] = v
    key = (arch or '') + '.context_length'
    if key not in ctx:
        raise SystemExit("no %s in %s (found %s)" % (key, path, sorted(ctx)))
    return arch, int(ctx[key])


def derate(fill): return 1.0 + fill / 131072.0     # fitted to the first runs (LFM3, Qwen3.5, Gemma 4 at 58K to 233K); slightly on the slow side


def speeds(conf):
    """(prefill tok/s, at prompt tokens, decode tok/s, where the numbers come from)"""
    best = None
    for p in glob.glob(os.path.join(LAD, 'results', 'ctx', conf, '*', 'result.json')):
        try: r = json.load(open(p))
        except Exception: continue
        if r.get('prefill_tps') and r.get('prompt_tokens') and r.get('decode_tps') and r.get('kv_location') == 'gpu':
            if best is None or r['prompt_tokens'] > best[1]:
                best = (float(r['prefill_tps']), int(r['prompt_tokens']), float(r['decode_tps']), 'ctx run at %d prompt tokens' % r['prompt_tokens'])
    if best: return best
    sib = re.sub(r'-(qat-)?q\d+$', '-q8', conf)
    for c, why in ((conf, 'timing step of this conf'), (sib, 'timing step of %s (same model, other quant)' % sib)):
        try:
            s = [x for x in json.load(open(os.path.join(LAD, 'results', 'timing', c, 'results.json')))['summary'] if x.get('prefill_tps')][-1]
            return float(s['prefill_tps']), int(s['prompt_tokens']), float(s.get('decode_tps') or 25.0), why
        except Exception:
            continue
    return 1500.0, 14000, 25.0, 'ASSUMED 1500 tok/s (no measurement for this conf)'


def estimate(conf, size, thinking=False, big=False):
    s0, f0, d0, why = speeds(conf)
    fill = int(size * 0.90)
    eff = s0 * derate(f0) / derate(fill)
    out = 4096 if thinking else 1536
    dec = d0 / (1.0 + fill / 131072.0)
    est_s = 60 + 45 + fill / eff + out / dec + 30          # start and load, prompt building, prompt, answer, teardown
    if big: est_s *= 3                                     # models that spill into RAM (--fit) are several times slower
    est_min = int(math.ceil(est_s * 1.25 / 60.0)) + 1
    timeout = max(1800, int(est_s * 4) + 900)
    return est_min, timeout, 900, "prompt speed from %s: %.0f tok/s at %d tokens, scaled to %.0f tok/s at %d" % (why, s0, f0, eff, fill)


def plan(conf, gguf, thinking, big, sizes=None):
    _arch, native = gguf_native(gguf)
    out = ["# native maximum context: %d" % native]
    if native < FLOOR:
        out.append("# native maximum is %d, cannot meet the 128K floor without extension" % native)
    if sizes is None:
        sizes = [s for s in WALK if s <= native]
        if native > WALK[-1] or native not in sizes: sizes.append(native)
        if native < WALK[-1]: out.append("# 131072 is above the native maximum; the last rung is the native maximum %d" % native)
    prev = 32768
    for s in sorted(set(sizes)):
        if s > native:
            out.append("# %d skipped: above the native maximum %d (no context extension)" % (s, native)); continue
        est, tmo, idle, note = estimate(conf, s, thinking, big)
        if est > MAX_EST_MIN:
            c = (s // 4096) * 4096
            while c > prev and estimate(conf, c, thinking, big)[0] > MAX_EST_MIN: c -= 4096
            if c <= prev:
                out.append("# %d dropped: even %d would pass the %d minute limit" % (s, prev + 4096, MAX_EST_MIN)); continue
            out.append("# %d cut down to %d: the estimate for %d is %d min, over the %d minute limit" % (s, c, s, est, MAX_EST_MIN))
            s = c; est, tmo, idle, note = estimate(conf, s, thinking, big)
        out.append("%d\t%d\t%d\t%d\t%s" % (s, est, tmo, idle, note)); prev = s
    return out


def table():
    rows = []
    for d in sorted(glob.glob(os.path.join(LAD, 'results', 'ctx', '*'))):
        conf = os.path.basename(d); res = []
        for p in glob.glob(os.path.join(d, '*', 'result.json')):
            try: res.append(json.load(open(p)))
            except Exception: pass
        if not res: continue
        native = res[0].get('native_max')
        loaded = [r for r in res if r.get('loaded')]; passed = [r for r in res if r.get('status') == 'pass']
        L = max(loaded, key=lambda r: r['ctx']) if loaded else None
        P = max(passed, key=lambda r: r['ctx']) if passed else None
        fails = "; ".join("%d: %s" % (r['ctx'], r.get('reason')) for r in sorted(res, key=lambda r: r['ctx']) if r.get('status') != 'pass')
        kv = lambda r: ("GPU" if r.get('kv_location') == 'gpu' else "system RAM") + " (%s)" % r.get('kv_type', 'f16')
        rows.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            conf, native, L['ctx'] if L else "none", ("%d (%d of %d needles, %d prompt tokens)" % (P['ctx'], P['recalled'], P['n_needles'], P['prompt_tokens'])) if P else "none",
            kv(P or L) if (P or L) else "-", ("%.1f s" % P['first_answer_s']) if P and P.get('first_answer_s') is not None else "-",
            ("%.1f tok/s" % P['decode_tps']) if P and P.get('decode_tps') else "-",
            ("%.0f tok/s" % P['prefill_tps']) if P and P.get('prefill_tps') else "-", fails or "-"))
    print("| Conf | Native maximum | Largest that loaded | Largest that passed the needle test | KV cache | First answer at that size | Decode at that size | Prompt processing at that size | Failed rungs |\n|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__); sys.exit(2)
    flags = {x for x in a if x.startswith('--') and x != '--sizes'}
    sizes = None
    if '--sizes' in a:
        i = a.index('--sizes'); sizes = [int(x) for x in a[i + 1].split(',')]; del a[i:i + 2]
    pos = [x for x in a if not x.startswith('--')]
    if pos[0] == 'native': print(gguf_native(pos[1])[1])
    elif pos[0] == 'plan': print("\n".join(plan(pos[1], pos[2], '--thinking' in flags, '--big' in flags, sizes)))
    elif pos[0] == 'est': print("%d\t%d\t%d\t%d\t%s" % ((int(pos[3]),) + estimate(pos[1], int(pos[3]), '--thinking' in flags, '--big' in flags)))
    elif pos[0] == 'table': table()
    else: print(__doc__); sys.exit(2)
