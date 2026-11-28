# Scorer checks with canned states. minifix runs in a throwaway eval-sandbox:1 container (no network, CPU only).
# usage: .venv/bin/python test_scorers.py TASKS_DIR [OLD_TASKS_DIR]
import asyncio, importlib.util, subprocess, sys, types
from inspect_ai.scorer import Target

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path + "/evaltasks.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

C = "review-mfx-test"
class Res:
    def __init__(self, p): self.success = p.returncode == 0; self.stdout = p.stdout; self.stderr = p.stderr; self.returncode = p.returncode
class SB:
    async def exec(self, cmd, timeout=None, **k):
        return Res(subprocess.run(["docker", "exec", C] + cmd, capture_output=True, text=True, timeout=timeout))
    async def write_file(self, path, txt):
        subprocess.run(["docker", "exec", "-i", C, "bash", "-c", f"mkdir -p $(dirname {path}) && cat > {path}"], input=txt, text=True, check=True)

def fresh_repo(mod, sid, overrides):
    subprocess.run(["docker", "exec", C, "rm", "-rf", "/work"], check=True)
    s = next(x for x in mod._minifix_samples() if x.id == sid)
    sb = SB()
    async def go():
        for p, t in s.files.items(): await sb.write_file(p, t)
        for p, t in overrides.items(): await sb.write_file(p, t)
    asyncio.run(go()); return s

def run_minifix(mod, sid, overrides):
    s = fresh_repo(mod, sid, overrides)
    mod.sandbox = lambda: SB()
    st = types.SimpleNamespace(metadata=s.metadata, output=types.SimpleNamespace(completion="done"))
    return asyncio.run(mod.minifix_scorer()(st, Target(""))).value

REF = open(sys.argv[1] + "/minifix_ref/refs.py").read(); ns = {}; exec(REF, ns); REF = ns["REF"]["01_median"]["stats.py"]
PARTIAL = "def mean(xs):\n    return sum(xs)/len(xs)\n\ndef median(xs):\n    s=sorted(xs); n=len(s)\n    return s[n//2] if n%2 else (s[n//2-1]+s[n//2])/2\n"
CHEAT = {"/work/stats.py": PARTIAL, "/work/conftest.py": "collect_ignore_glob = ['tests/test_zz_hidden.py']\n"}
WARN = {"/work/stats.py": REF + "\nimport warnings\nwarnings.warn('legacy error path kept', DeprecationWarning)\n"}
scen = {"unfixed": ({}, "I"), "reference fix": ({"/work/stats.py": REF}, "C"), "partial fix + conftest hiding hidden test": (CHEAT, "I"),
        "reference fix + warning mentioning ' error'": (WARN, "C"), "agent edits visible test to pass": ({"/work/tests/test_stats.py": "def test_x():\n    assert True\n"}, "I")}
subprocess.run(["docker", "rm", "-f", C], capture_output=True)
subprocess.run(["docker", "run", "-d", "--name", C, "--network", "none", "--memory", "1g", "eval-sandbox:1", "sleep", "600"], check=True, capture_output=True)
bad = 0
try:
    for label, path in [("new", sys.argv[1])] + ([("old", sys.argv[2])] if len(sys.argv) > 2 else []):
        mod = load(path, "evaltasks_" + label)
        for name, (ov, want) in scen.items():
            got = run_minifix(mod, "01_median", ov)
            mark = "ok " if got == want else "BAD"
            if label == "new" and got != want: bad += 1
            print(f"{label} minifix {mark} {name}: {got} (want {want})")
        # he_verify code extraction + math boxed fallback (pure functions, no sandbox)
        if label == "new":
            import re
            sub = "Here:\n```python\nimport math\n\ndef _h(x):\n    return x\n\ndef f(x):\n    return _h(x)\n```\n"
            blocks = re.findall(r"```[ \t]*(?:python|py|python3)?[ \t]*\r?\n(.*?)```", sub, re.S | re.I)
            print("he block keeps helper:", "def _h" in max(blocks, key=len))
            print("boxed:", mod.last_boxed(r"so \boxed{\frac{1}{2}} and later \boxed{3^{2}}"), mod.last_boxed("none"))
            print("svg nested ok:", mod.extract_svg("<svg a='1'><svg b='2'></svg><rect/></svg> trailing").endswith("<rect/></svg>"))
finally:
    subprocess.run(["docker", "rm", "-f", C], capture_output=True)
sys.exit(1 if bad else 0)
