import subprocess, sys
from pathlib import Path
from csvsum import column_sum
def test_h(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("x,y,z\n1,10,a\n2,,b\n3,5.5,c\n")
    assert column_sum(str(p), "y") == 15.5
    assert column_sum(str(p), "x") == 6
