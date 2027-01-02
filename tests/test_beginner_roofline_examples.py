"""Exact CPU examples printed in roofline and profiling lessons."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]

class BeginnerRooflineExamples(unittest.TestCase):
    def test_exact_snippets(self):
        cases=[
            ('GPU_TUNING.md','k = n = 4096','1 33570816 1.0 0.5\n32 34078720 31.51 15.75\n256 37748736 227.56 100.0\n'),
            ('HARDWARE_DEPTH.md','logical_bytes = 12 * n','120.0 160.0 0.0625\n120.0 30.0 0.3333\n'),
            ('HARDWARE_DEPTH.md','split_bytes = 24 * elements','24000000 16000000 1.5\n1.333 25.0\n'),
        ]
        for name,fragment,expected in cases:
            with self.subTest(name=name,fragment=fragment):
                snippets=re.findall(r"```python\n(.*?)\n```",(ROOT/name).read_text(encoding="utf-8"),re.S)
                selected=[code for code in snippets if fragment in code]
                self.assertEqual(len(selected),1)
                self.assertEqual(subprocess.check_output([sys.executable,'-I','-c',selected[0]],text=True,timeout=10),expected)
