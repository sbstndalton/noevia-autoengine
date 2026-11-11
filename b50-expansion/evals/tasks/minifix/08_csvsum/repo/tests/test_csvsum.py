import subprocess, sys
from pathlib import Path

def test_cli(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("name,amount\na,1.5\nb,2\n")
    out = subprocess.run([sys.executable, str(Path(__file__).parent.parent / "csvsum.py"), str(p), "amount"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert float(out.stdout.strip()) == 3.5
