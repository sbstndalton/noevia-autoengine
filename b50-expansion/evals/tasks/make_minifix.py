"""Generates tasks/minifix/<id>/{issue.txt,repo/,hidden_test.py}. Synthetic, hand-written."""
from pathlib import Path
import shutil

T = {}

T["01_median"] = dict(
issue="Bug report: stats.median() returns the wrong value for lists with an even number of elements. Fix it.",
files={"stats.py": '''def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    return s[len(s) // 2]
''', "tests/test_stats.py": '''from stats import median, mean

def test_odd():
    assert median([3, 1, 2]) == 2

def test_even():
    assert median([4, 1, 3, 2]) == 2.5
'''},
hidden='''import pytest
from stats import median
def test_h():
    assert median([1, 2]) == 1.5
    assert median([5]) == 5
    assert median([10, -10, 0, 4]) == 2
    with pytest.raises(ValueError):
        median([])
''',
)
T["01_median"]["issue"] += " Also, median([]) should raise ValueError."

T["02_slugify"] = dict(
issue="textutil.slugify() should lowercase, replace any run of non-alphanumeric characters with a single '-', and strip leading/trailing '-'. It currently produces double dashes and trailing dashes.",
files={"textutil.py": '''def slugify(s):
    out = ""
    for ch in s.lower():
        out += ch if ch.isalnum() else "-"
    return out
''', "tests/test_slug.py": '''from textutil import slugify

def test_basic():
    assert slugify("Hello World") == "hello-world"

def test_runs():
    assert slugify("  Hello,   World!! ") == "hello-world"
'''},
hidden='''from textutil import slugify
def test_h():
    assert slugify("--A--b--") == "a-b"
    assert slugify("C++ & Rust 2026") == "c-rust-2026"
    assert slugify("!!!") == ""
    assert slugify("already-ok") == "already-ok"
''')

T["03_leap"] = dict(
issue="dates.is_leap_year() is wrong for century years (e.g. 1900 is not a leap year, 2000 is). Fix it, and make days_in_month() correct for February.",
files={"dates.py": '''def is_leap_year(y):
    return y % 4 == 0


def days_in_month(y, m):
    if m == 2:
        return 29 if is_leap_year(y) else 28
    return 30 if m in (4, 6, 9, 11) else 31
''', "tests/test_dates.py": '''from dates import is_leap_year

def test_century():
    assert not is_leap_year(1900)
    assert is_leap_year(2000)
'''},
hidden='''from dates import is_leap_year, days_in_month
def test_h():
    assert is_leap_year(2024) and not is_leap_year(2023) and not is_leap_year(2100) and is_leap_year(2400)
    assert days_in_month(1900, 2) == 28 and days_in_month(2000, 2) == 29 and days_in_month(2023, 4) == 30 and days_in_month(2023, 12) == 31
''')

T["04_inventory"] = dict(
issue="Inventory.remove() lets stock go negative and silently accepts unknown items. It must raise ValueError if removing more than is in stock, and KeyError for unknown items. Stock must be unchanged after a failed remove.",
files={"inventory.py": '''class Inventory:
    def __init__(self):
        self.stock = {}

    def add(self, item, qty):
        if qty <= 0:
            raise ValueError("qty must be positive")
        self.stock[item] = self.stock.get(item, 0) + qty

    def remove(self, item, qty):
        self.stock[item] = self.stock.get(item, 0) - qty

    def count(self, item):
        return self.stock.get(item, 0)
''', "tests/test_inv.py": '''import pytest
from inventory import Inventory

def test_overdraw():
    inv = Inventory()
    inv.add("apple", 3)
    with pytest.raises(ValueError):
        inv.remove("apple", 5)
    assert inv.count("apple") == 3
'''},
hidden='''import pytest
from inventory import Inventory
def test_h():
    inv = Inventory(); inv.add("a", 2)
    with pytest.raises(KeyError):
        inv.remove("zzz", 1)
    inv.remove("a", 2)
    assert inv.count("a") == 0
    with pytest.raises(ValueError):
        inv.remove("a", 1)
    assert inv.count("a") == 0
''')

T["05_parsekv"] = dict(
issue="config.parse_kv('a=1; b = 2;c=x=y') should return {'a': '1', 'b': '2', 'c': 'x=y'}: pairs are separated by ';', whitespace around keys and values is stripped, empty segments are ignored, and only the first '=' splits key from value. A segment without '=' must raise ValueError.",
files={"config.py": '''def parse_kv(s):
    out = {}
    for part in s.split(";"):
        k, v = part.split("=")
        out[k] = v
    return out
''', "tests/test_kv.py": '''from config import parse_kv

def test_simple():
    assert parse_kv("a=1;b=2") == {"a": "1", "b": "2"}

def test_spaces_and_eq():
    assert parse_kv("a=1; b = 2;c=x=y") == {"a": "1", "b": "2", "c": "x=y"}
'''},
hidden='''import pytest
from config import parse_kv
def test_h():
    assert parse_kv("") == {}
    assert parse_kv(";;k = v ;") == {"k": "v"}
    assert parse_kv("u=http://h/?q=1") == {"u": "http://h/?q=1"}
    with pytest.raises(ValueError):
        parse_kv("a=1;oops")
''')

T["06_roman"] = dict(
issue="Implement roman.to_roman(n) for 1 <= n <= 3999 using standard subtractive notation (4 -> 'IV', 9 -> 'IX', 1994 -> 'MCMXCIV'). Out-of-range or non-int input raises ValueError. Also implement from_roman(s), the inverse.",
files={"roman.py": '''def to_roman(n):
    raise NotImplementedError


def from_roman(s):
    raise NotImplementedError
''', "tests/test_roman.py": '''from roman import to_roman, from_roman

def test_some():
    assert to_roman(1994) == "MCMXCIV"
    assert from_roman("XLII") == 42
'''},
hidden='''import pytest
from roman import to_roman, from_roman
def test_h():
    assert to_roman(1) == "I" and to_roman(4) == "IV" and to_roman(3999) == "MMMCMXCIX" and to_roman(444) == "CDXLIV"
    for n in (1, 9, 14, 40, 90, 400, 2026, 3888):
        assert from_roman(to_roman(n)) == n
    for bad in (0, 4000, -3):
        with pytest.raises(ValueError):
            to_roman(bad)
''')

T["07_lru"] = dict(
issue="LRUCache evicts the wrong entry. When capacity is exceeded it must evict the least recently USED key (get() and put() both count as use). Fix it.",
files={"lru.py": '''class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = {}
        self.order = []

    def get(self, key, default=None):
        return self.data.get(key, default)

    def put(self, key, value):
        if key not in self.data:
            self.order.append(key)
        self.data[key] = value
        if len(self.data) > self.capacity:
            victim = self.order.pop()
            del self.data[victim]
''', "tests/test_lru.py": '''from lru import LRUCache

def test_evict():
    c = LRUCache(2)
    c.put("a", 1); c.put("b", 2); c.put("c", 3)
    assert c.get("a") is None
    assert c.get("b") == 2 and c.get("c") == 3
'''},
hidden='''from lru import LRUCache
def test_h():
    c = LRUCache(2)
    c.put("a", 1); c.put("b", 2)
    assert c.get("a") == 1
    c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
    c.put("a", 10); c.put("d", 4)
    assert c.get("c") is None and c.get("a") == 10 and c.get("d") == 4
    assert len(c.data) == 2
''')

T["08_csvsum"] = dict(
issue="The CLI `python csvsum.py FILE COLUMN` should print the sum of the named numeric column of a CSV file with a header row (ignoring blank cells). It currently crashes. Fix csvsum.py.",
files={"csvsum.py": '''import csv
import sys


def column_sum(path, column):
    total = 0
    with open(path) as f:
        rows = csv.reader(f)
        for row in rows:
            total += float(row[column])
    return total


if __name__ == "__main__":
    print(column_sum(sys.argv[1], sys.argv[2]))
''', "tests/test_csvsum.py": '''import subprocess, sys
from pathlib import Path

def test_cli(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("name,amount\\na,1.5\\nb,2\\n")
    out = subprocess.run([sys.executable, str(Path(__file__).parent.parent / "csvsum.py"), str(p), "amount"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert float(out.stdout.strip()) == 3.5
'''},
hidden='''import subprocess, sys
from pathlib import Path
from csvsum import column_sum
def test_h(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("x,y,z\\n1,10,a\\n2,,b\\n3,5.5,c\\n")
    assert column_sum(str(p), "y") == 15.5
    assert column_sum(str(p), "x") == 6
''')

T["09_shapes"] = dict(
issue="The shapes package is broken: `from shapes import Circle, Rectangle` fails, Circle.area() is wrong, and Rectangle.perimeter() is wrong. Fix the package.",
files={"shapes/__init__.py": '''from .rect import Rectangle
''', "shapes/circle.py": '''import math


class Circle:
    def __init__(self, r):
        self.r = r

    def area(self):
        return math.pi * (2 * self.r) ** 2
''', "shapes/rect.py": '''class Rectangle:
    def __init__(self, w, h):
        self.w, self.h = w, h

    def area(self):
        return self.w * self.h

    def perimeter(self):
        return self.w + self.h
''', "tests/test_shapes.py": '''import math
from shapes import Circle, Rectangle

def test_circle():
    assert math.isclose(Circle(1).area(), math.pi)

def test_rect():
    assert Rectangle(2, 3).perimeter() == 10
'''},
hidden='''import math
from shapes import Circle, Rectangle
def test_h():
    assert math.isclose(Circle(2.5).area(), math.pi * 6.25)
    assert Rectangle(4, 5).area() == 20 and Rectangle(4, 5).perimeter() == 18
''')

T["10_bank"] = dict(
issue="Bank.transfer() is not atomic: if the destination account does not exist or the amount is invalid, money disappears from the source. Make transfer validate everything first (KeyError for unknown accounts, ValueError for non-positive amounts or insufficient funds) and leave balances unchanged on any error.",
files={"bank.py": '''class Bank:
    def __init__(self):
        self.balances = {}

    def open(self, name, amount=0):
        self.balances[name] = amount

    def transfer(self, src, dst, amount):
        self.balances[src] -= amount
        if self.balances[src] < 0:
            raise ValueError("insufficient funds")
        self.balances[dst] += amount
''', "tests/test_bank.py": '''import pytest
from bank import Bank

def test_missing_dst():
    b = Bank(); b.open("a", 100)
    with pytest.raises(KeyError):
        b.transfer("a", "nobody", 10)
    assert b.balances["a"] == 100
'''},
hidden='''import pytest
from bank import Bank
def test_h():
    b = Bank(); b.open("a", 50); b.open("c", 5)
    with pytest.raises(ValueError):
        b.transfer("a", "c", 80)
    with pytest.raises(ValueError):
        b.transfer("a", "c", 0)
    with pytest.raises(ValueError):
        b.transfer("a", "c", -5)
    with pytest.raises(KeyError):
        b.transfer("ghost", "c", 1)
    assert b.balances == {"a": 50, "c": 5}
    b.transfer("a", "c", 50)
    assert b.balances == {"a": 0, "c": 55}
''')

root = Path(__file__).parent / "minifix"
shutil.rmtree(root, ignore_errors=True)
for k, v in T.items():
    d = root / k
    (d / "repo").mkdir(parents=True)
    (d / "issue.txt").write_text(v["issue"] + "\n\nThe repository is in /work; run its tests with `cd /work && python -m pytest -q tests`.\n")
    (d / "hidden_test.py").write_text(v["hidden"])
    for rel, txt in v["files"].items():
        p = d / "repo" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    # make tests importable from /work
    (d / "repo" / "tests" / "conftest.py").write_text("import sys, os\nsys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n")
print("wrote", len(T))
