import sys
from experiment import run, prepare, init

if len(sys.argv) < 2:
    raise SystemExit("Pass cropped line image paths")
items = [prepare(p) for p in sys.argv[1:]]
pred = run(init(), items, [0.65])["multi", 0.65]
for path, text in zip(sys.argv[1:], pred, strict=True):
    print(path, text)
