# canned-answer checks for ctxtest.score_answer (no server needed): python3 -I test_ctxtest.py
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ctxtest import score_answer
N = [("AmberRiver", "012345"), ("SilverTower", "987654"), ("HiddenGarden", "555000")]
O = [n for n, _ in N]
cases = {
    "plain": ('{"AmberRiver": "012345", "SilverTower": "987654", "HiddenGarden": "555000"}', [1, 1, 1]),
    "project prefix + fence": ('```json\n{"Project AmberRiver": "012345", "Project SilverTower": "987654", "Project HiddenGarden": "555000"}\n```', [1, 1, 1]),
    "numbers, leading zero invalid JSON": ('{"Project AmberRiver": 012345, "Project SilverTower": 987654, "Project HiddenGarden": 555000}', [1, 1, 1]),
    "numbers, valid JSON lost zero": ('{"AmberRiver": 12345, "SilverTower": 987654, "HiddenGarden": 555000}', [1, 1, 1]),
    "truncated": ('{"Project AmberRiver": "012345", "Project SilverTower": "98', [1, 0, 0]),
    "wrong code": ('{"AmberRiver": "012346", "SilverTower": "987654", "HiddenGarden": "555000"}', [0, 1, 1]),
    "spaced names": ('{"Amber River": "012345", "silver tower": "987654"}', [1, 1, 0]),
    "nested": ('{"projects": {"AmberRiver": "012345", "SilverTower": "987654", "HiddenGarden": "555000"}}', [1, 1, 1]),
    "list of objects": ('[{"project": "AmberRiver", "code": "012345"}, {"project": "Project SilverTower", "vault_code": "987654"}]', [1, 1, 0]),
    "prose": ("AmberRiver: 012345\nSilverTower -> 987654\nHiddenGarden code is 555001", [1, 1, 0]),
    "empty": ("", [0, 0, 0]),
    "7-digit not a code": ('AmberRiver: 0123456', [0, 0, 0]),
}
bad = 0
for name, (ans, want) in cases.items():
    got = [int(x) for x in score_answer(ans, N, O)]
    if got != want:
        bad += 1; print("FAIL", name, got, "want", want)
print("ok" if not bad else f"{bad} failed", len(cases), "cases"); sys.exit(1 if bad else 0)
