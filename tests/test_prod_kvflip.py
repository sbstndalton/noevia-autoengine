"""prod_kvflip tests: the compose edit only (no docker). Run: ~/bin/devrun python3 -m unittest tests.test_prod_kvflip"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import prod_kvflip as k  # noqa: E402

LINE = '    command: [--models-preset, /config/models.ini, --models-max, "1", --metrics, --no-kv-offload, --n-gpu-layers, auto]\n'


class T(unittest.TestCase):
    def test_flip_exact(self):
        out = k.flipped(LINE)
        self.assertIn("--kv-offload, --cache-type-k, f16, --cache-type-v, f16, --n-gpu-layers", out)
        self.assertNotIn("--no-kv-offload", out)

    def test_refuses_zero_or_two(self):
        with self.assertRaises(SystemExit):
            k.flipped(LINE.replace("--no-kv-offload,", ""))
        with self.assertRaises(SystemExit):
            k.flipped(LINE + LINE)


if __name__ == "__main__":
    unittest.main()
