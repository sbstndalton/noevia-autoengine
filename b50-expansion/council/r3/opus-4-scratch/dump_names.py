import sys, importlib.util
spec = importlib.util.spec_from_file_location("g", sys.argv[1]); g = importlib.util.module_from_spec(spec)
src = open(sys.argv[1]).read().split("ncm=int(sys.argv[2])")[0]
exec(src, g.__dict__)
for p in sys.argv[2].split(","):
    for name, *_ in g.tensors(p): print(name)
