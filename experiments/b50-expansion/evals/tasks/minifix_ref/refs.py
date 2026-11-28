# Reference fixes used only to validate that minifix hidden tests are solvable (tasks/minifix_ref/check.sh).
REF = {
"01_median": {"stats.py": '''def mean(xs):
    return sum(xs) / len(xs)

def median(xs):
    if not xs: raise ValueError("empty")
    s = sorted(xs); n = len(s)
    return s[n//2] if n % 2 else (s[n//2-1] + s[n//2]) / 2
'''},
"02_slugify": {"textutil.py": '''import re
def slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
'''},
"03_leap": {"dates.py": '''def is_leap_year(y):
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)

def days_in_month(y, m):
    if m == 2:
        return 29 if is_leap_year(y) else 28
    return 30 if m in (4, 6, 9, 11) else 31
'''},
"04_inventory": {"inventory.py": '''class Inventory:
    def __init__(self): self.stock = {}
    def add(self, item, qty):
        if qty <= 0: raise ValueError("qty")
        self.stock[item] = self.stock.get(item, 0) + qty
    def remove(self, item, qty):
        if item not in self.stock: raise KeyError(item)
        if qty > self.stock[item]: raise ValueError("insufficient")
        self.stock[item] -= qty
    def count(self, item): return self.stock.get(item, 0)
'''},
"05_parsekv": {"config.py": '''def parse_kv(s):
    out = {}
    for part in s.split(";"):
        if not part.strip(): continue
        if "=" not in part: raise ValueError(part)
        k, v = part.split("=", 1); out[k.strip()] = v.strip()
    return out
'''},
"06_roman": {"roman.py": '''V=[(1000,"M"),(900,"CM"),(500,"D"),(400,"CD"),(100,"C"),(90,"XC"),(50,"L"),(40,"XL"),(10,"X"),(9,"IX"),(5,"V"),(4,"IV"),(1,"I")]
def to_roman(n):
    if not isinstance(n, int) or not 1 <= n <= 3999: raise ValueError(n)
    o=""
    for v,s in V:
        while n>=v: o+=s; n-=v
    return o
def from_roman(s):
    d=dict((b,a) for a,b in V); i=0; t=0
    while i<len(s):
        if s[i:i+2] in d: t+=d[s[i:i+2]]; i+=2
        else: t+=d[s[i]]; i+=1
    return t
'''},
"07_lru": {"lru.py": '''from collections import OrderedDict
class LRUCache:
    def __init__(self, capacity): self.capacity=capacity; self.data=OrderedDict()
    def get(self, key, default=None):
        if key not in self.data: return default
        self.data.move_to_end(key); return self.data[key]
    def put(self, key, value):
        self.data[key]=value; self.data.move_to_end(key)
        if len(self.data)>self.capacity: self.data.popitem(last=False)
'''},
"08_csvsum": {"csvsum.py": '''import csv, sys
def column_sum(path, column):
    t=0
    with open(path) as f:
        for row in csv.DictReader(f):
            if row[column].strip(): t+=float(row[column])
    return t
if __name__ == "__main__":
    print(column_sum(sys.argv[1], sys.argv[2]))
'''},
"09_shapes": {"shapes/__init__.py": "from .rect import Rectangle\nfrom .circle import Circle\n",
  "shapes/circle.py": "import math\nclass Circle:\n    def __init__(self, r): self.r = r\n    def area(self): return math.pi * self.r ** 2\n",
  "shapes/rect.py": "class Rectangle:\n    def __init__(self, w, h): self.w, self.h = w, h\n    def area(self): return self.w * self.h\n    def perimeter(self): return 2 * (self.w + self.h)\n"},
"10_bank": {"bank.py": '''class Bank:
    def __init__(self): self.balances = {}
    def open(self, name, amount=0): self.balances[name] = amount
    def transfer(self, src, dst, amount):
        if src not in self.balances or dst not in self.balances: raise KeyError("account")
        if amount <= 0 or self.balances[src] < amount: raise ValueError("amount")
        self.balances[src] -= amount; self.balances[dst] += amount
'''},
}
