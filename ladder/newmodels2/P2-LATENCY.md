# P2 SYCL latency

SYCL service alone on port 18001; no production load was generated. The Noevia planning root said production Fast was on watch; no production load was repeated.

Sequential streaming requests, max_tokens 128, temperature 0, 900-second timeout. TTFT is time from request start to the first SSE delta with nonempty content. Decode rate is server timings predicted_per_second (or predicted_n / predicted_ms). Prompt prefixes are repeated and cache reuse is enabled; measurements may benefit from prefix caching.

| Size | Real prompt tokens (runs) | TTFT median (range), s | Decode median, tokens/s | n | Date-time UTC (runs) |
|---|---|---|---|---|---|
| 1K | 1114, 1114, 1114 | unavailable | 52.49 | 0 | 2026-11-16T11:50:29+00:00, 2026-11-16T11:50:31+00:00, 2026-11-16T11:50:34+00:00 |
| 4K | 4369, 4369, 4369 | unavailable | 51.03 | 0 | 2026-11-16T11:50:37+00:00, 2026-11-16T11:50:40+00:00, 2026-11-16T11:50:42+00:00 |
| 14K | 15219, 15219, 15219 | unavailable | 47.30 | 0 | 2026-11-16T11:50:48+00:00, 2026-11-16T11:50:51+00:00, 2026-11-16T11:50:54+00:00 |

All nine requests completed, but none emitted a nonempty content delta before the 128-token limit; therefore content-based TTFT is unavailable and n counts available TTFT measurements (0), while each decode median uses three runs. The server preset has reasoning enabled.

Per-request results (total time includes the full stream):

```json
[
  {
    "size": "1K",
    "run": 1,
    "utc": "2026-11-16T11:50:29+00:00",
    "prompt_tokens": 1114,
    "completion_tokens": 128,
    "ttft_s": null,
    "total_s": 2.849392595991958,
    "decode_tps": 52.51740310952649,
    "timings": {
      "cache_n": 7,
      "prompt_n": 1107,
      "prompt_ms": 412.657,
      "prompt_per_token_ms": 0.3727705510388437,
      "prompt_per_second": 2682.615343978171,
      "predicted_n": 128,
      "predicted_ms": 2418.246,
      "predicted_per_token_ms": 19.041307086614175,
      "predicted_per_second": 52.51740310952649
    },
    "error": null
  },
  {
    "size": "1K",
    "run": 2,
    "utc": "2026-11-16T11:50:31+00:00",
    "prompt_tokens": 1114,
    "completion_tokens": 128,
    "ttft_s": null,
    "total_s": 2.4537538810109254,
    "decode_tps": 52.48970664453557,
    "timings": {
      "cache_n": 1113,
      "prompt_n": 1,
      "prompt_ms": 25.324,
      "prompt_per_token_ms": 25.324,
      "prompt_per_second": 39.488232506713,
      "predicted_n": 128,
      "predicted_ms": 2419.522,
      "predicted_per_token_ms": 19.051354330708662,
      "predicted_per_second": 52.48970664453557
    },
    "error": null
  },
  {
    "size": "1K",
    "run": 3,
    "utc": "2026-11-16T11:50:34+00:00",
    "prompt_tokens": 1114,
    "completion_tokens": 128,
    "ttft_s": null,
    "total_s": 2.452315231988905,
    "decode_tps": 52.392458291271545,
    "timings": {
      "cache_n": 1113,
      "prompt_n": 1,
      "prompt_ms": 22.942,
      "prompt_per_token_ms": 22.942,
      "prompt_per_second": 43.588178885886144,
      "predicted_n": 128,
      "predicted_ms": 2424.013,
      "predicted_per_token_ms": 19.08671653543307,
      "predicted_per_second": 52.392458291271545
    },
    "error": null
  },
  {
    "size": "4K",
    "run": 1,
    "utc": "2026-11-16T11:50:37+00:00",
    "prompt_tokens": 4369,
    "completion_tokens": 128,
    "ttft_s": null,
    "total_s": 3.5346529530070256,
    "decode_tps": 51.04401078917658,
    "timings": {
      "cache_n": 1096,
      "prompt_n": 3273,
      "prompt_ms": 1029.984,
      "prompt_per_token_ms": 0.3146911090742438,
      "prompt_per_second": 3177.7192655419894,
      "predicted_n": 128,
      "predicted_ms": 2488.049,
      "predicted_per_token_ms": 19.590937007874015,
      "predicted_per_second": 51.04401078917658
    },
    "error": null
  },
  {
    "size": "4K",
    "run": 2,
    "utc": "2026-11-16T11:50:40+00:00",
    "prompt_tokens": 4369,
    "completion_tokens": 128,
    "ttft_s": null,
    "total_s": 2.533381271001417,
    "decode_tps": 51.032196494047916,
    "timings": {
      "cache_n": 4368,
      "prompt_n": 1,
      "prompt_ms": 28.049,
      "prompt_per_token_ms": 28.049,
      "prompt_per_second": 35.65189489821384,
      "predicted_n": 128,
      "predicted_ms": 2488.625,
      "predicted_per_token_ms": 19.59547244094488,
      "predicted_per_second": 51.032196494047916
    },
    "error": null
  },
  {
    "size": "4K",
    "run": 3,
    "utc": "2026-11-16T11:50:42+00:00",
    "prompt_tokens": 4369,
    "completion_tokens": 128,
    "ttft_s": null,
    "total_s": 2.5392229050048627,
    "decode_tps": 50.83979739339955,
    "timings": {
      "cache_n": 4368,
      "prompt_n": 1,
      "prompt_ms": 23.879,
      "prompt_per_token_ms": 23.879,
      "prompt_per_second": 41.877800577913646,
      "predicted_n": 128,
      "predicted_ms": 2498.043,
      "predicted_per_token_ms": 19.669629921259844,
      "predicted_per_second": 50.83979739339955
    },
    "error": null
  },
  {
    "size": "14K",
    "run": 1,
    "utc": "2026-11-16T11:50:48+00:00",
    "prompt_tokens": 15219,
    "completion_tokens": 128,
    "ttft_s": null,
    "total_s": 6.163458499999251,
    "decode_tps": 47.36872336441766,
    "timings": {
      "cache_n": 4351,
      "prompt_n": 10868,
      "prompt_ms": 3437.177,
      "prompt_per_token_ms": 0.3162658262789842,
      "prompt_per_second": 3161.897103349638,
      "predicted_n": 128,
      "predicted_ms": 2681.094,
      "predicted_per_token_ms": 21.110976377952756,
      "predicted_per_second": 47.36872336441766
    },
    "error": null
  },
  {
    "size": "14K",
    "run": 2,
    "utc": "2026-11-16T11:50:51+00:00",
    "prompt_tokens": 15219,
    "completion_tokens": 128,
    "ttft_s": null,
    "total_s": 2.763193893013522,
    "decode_tps": 47.26592666337914,
    "timings": {
      "cache_n": 15218,
      "prompt_n": 1,
      "prompt_ms": 31.507,
      "prompt_per_token_ms": 31.507,
      "prompt_per_second": 31.738978639667373,
      "predicted_n": 128,
      "predicted_ms": 2686.925,
      "predicted_per_token_ms": 21.156889763779528,
      "predicted_per_second": 47.26592666337914
    },
    "error": null
  },
  {
    "size": "14K",
    "run": 3,
    "utc": "2026-11-16T11:50:54+00:00",
    "prompt_tokens": 15219,
    "completion_tokens": 128,
    "ttft_s": null,
    "total_s": 2.7580618770152796,
    "decode_tps": 47.29771753132729,
    "timings": {
      "cache_n": 15218,
      "prompt_n": 1,
      "prompt_ms": 27.678,
      "prompt_per_token_ms": 27.678,
      "prompt_per_second": 36.12977816316208,
      "predicted_n": 128,
      "predicted_ms": 2685.119,
      "predicted_per_token_ms": 21.142669291338585,
      "predicted_per_second": 47.29771753132729
    },
    "error": null
  }
]
```

Exact command used (run from the Mac):

```sh
ssh ms02 'bash -s' <<'REMOTE'
P2_SCRIPT=$(cat <<'PY'
import datetime, json, os, signal, statistics, time, urllib.request
from pathlib import Path
url = 'http://10.69.0.133:18001/v1/chat/completions'
model = 'gemma-4-E4B-it-qat-UD-Q4_K_XL-sycl'
paragraph = 'The quiet garden has a narrow stone path, green trees, and a small pond. Birds move between the branches while the afternoon light falls across the grass. '
rows = []
def timeout_handler(signum, frame):
    raise TimeoutError('900-second request timeout')
signal.signal(signal.SIGALRM, timeout_handler)
for label, count in [('1K', 35), ('4K', 140), ('14K', 490)]:
    for run in range(1, 4):
        prompt = paragraph * count + '\nSummarize the scene in a detailed, factual paragraph.'
        payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'stream': True, 'stream_options': {'include_usage': True}, 'max_tokens': 128, 'temperature': 0}
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        start = time.monotonic(); first = None; usage = None; timings = None; error = None
        signal.alarm(900)
        try:
            with urllib.request.urlopen(req, timeout=900) as response:
                for line in response:
                    if not line.startswith(b'data:'): continue
                    data = line[5:].strip()
                    if data == b'[DONE]': break
                    if not data: continue
                    chunk = json.loads(data)
                    for choice in chunk.get('choices', []):
                        if first is None and (choice.get('delta') or {}).get('content'):
                            first = time.monotonic() - start
                    if chunk.get('usage'): usage = chunk['usage']
                    if chunk.get('timings'): timings = chunk['timings']
        except Exception as exc:
            error = '%s: %s' % (type(exc).__name__, exc)
        finally:
            signal.alarm(0)
        total = time.monotonic() - start
        rate = None
        if timings:
            rate = timings.get('predicted_per_second')
            if rate is None and timings.get('predicted_ms'):
                rate = timings.get('predicted_n', 0) * 1000 / timings['predicted_ms']
        row = {'size': label, 'run': run, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), 'prompt_tokens': (usage or {}).get('prompt_tokens'), 'completion_tokens': (usage or {}).get('completion_tokens'), 'ttft_s': first, 'total_s': total, 'decode_tps': rate, 'timings': timings, 'error': error}
        rows.append(row)
        print(json.dumps(row), flush=True)
lines = ['# P2 SYCL latency', '', 'SYCL service alone on port 18001; no production load was generated. The Noevia planning root said production Fast was on watch; no production load was repeated.', '', 'Sequential streaming requests, max_tokens 128, temperature 0, 900-second timeout. TTFT is time from request start to the first SSE delta with nonempty content. Decode rate is server timings predicted_per_second (or predicted_n / predicted_ms). Prompt prefixes are repeated and cache reuse is enabled; measurements may benefit from prefix caching.', '', '| Size | Real prompt tokens (runs) | TTFT median (range), s | Decode median, tokens/s | n | Date-time UTC (runs) |', '|---|---|---|---|---|---|']
for label in ['1K', '4K', '14K']:
    group = [r for r in rows if r['size'] == label]
    tt = [r['ttft_s'] for r in group if r['ttft_s'] is not None]
    rates = [r['decode_tps'] for r in group if r['decode_tps'] is not None]
    fmt = lambda x: '%.2f' % x
    t = (fmt(statistics.median(tt)) + ' (' + fmt(min(tt)) + '–' + fmt(max(tt)) + ')') if tt else 'unavailable'
    d = fmt(statistics.median(rates)) if rates else 'unavailable'
    lines.append('| %s | %s | %s | %s | %s | %s |' % (label, ', '.join(str(r['prompt_tokens']) for r in group), t, d, len(tt), ', '.join(r['utc'] for r in group)))
lines += ['', 'All nine requests completed, but none emitted a nonempty content delta before the 128-token limit; therefore content-based TTFT is unavailable and n counts available TTFT measurements (0), while each decode median uses three runs. The server preset has reasoning enabled.

Per-request results (total time includes the full stream):', '', '```json', json.dumps(rows, indent=2), '```', '', 'Exact command used (run from the Mac):', '', "```sh", "ssh ms02 'bash -s' <<'REMOTE'", "P2_SCRIPT=$(cat <<'PY'", os.environ['P2_SCRIPT'], 'PY', ')', 'export P2_SCRIPT', "python3 -c 'import os; exec(os.environ[\"P2_SCRIPT\"])'", 'REMOTE', '```', '']
p = Path.home() / 'noevia-work/agents/newmodels2/P2-LATENCY.md'
with p.open('x') as f: f.write('\n'.join(lines))
print('REPORT', p, flush=True)
PY
)
export P2_SCRIPT
python3 -c 'import os; exec(os.environ["P2_SCRIPT"])'
REMOTE
```

## Corrected first-token timing (B50 manager, 2026-11-16 ~11:58Z)
The first run returned no first-token numbers because the preset reasons first and the 128-token limit was spent on reasoning. Re-measured with a first-token rule that counts reasoning or content, plus a run with reasoning off. 3 streaming runs per size, same port, nothing else on GPU1 or GPU0:
- 1K (1147-1149 prompt tokens): TTFT 0.43-0.50 s (reasoning off / on); decode 52.2-52.5 tokens/s
- 4K (4444-4453 prompt tokens): TTFT 1.39-1.46 s; decode 50.3-50.7 tokens/s
- 14K (15245-15252 prompt tokens): TTFT 4.88-4.94 s; decode 46.4-46.9 tokens/s
Reasoning on/off makes no measurable difference to TTFT; the reasoning preset costs only the first-answer wording, not latency.
