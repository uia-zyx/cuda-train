"""Run CPU address and occupancy models exactly as printed in the course."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]

class BeginnerHardwareExamples(unittest.TestCase):
    def test_exact_snippets(self):
        text = (ROOT / 'HARDWARE_DEPTH.md').read_text(encoding='utf-8')
        cases = {
            'def sectors(stride': '4 0 4 100.0\n4 4 5 80.0\n8 0 8 50.0\n32 0 32 12.5\n',
            'def conflict(stride': '0 1\n1 1\n2 2\n16 16\n32 32\n33 1\n',
            'def occupancy(regs': '64 32 (3, 50.0)\n32 32 (3, 50.0)\n64 16 (4, 66.7)\n32 16 (6, 100.0)\n',
        }
        code_blocks = re.findall(r'```python\n(.*?)\n```', text, re.S)
        for key, expected in cases.items():
            selected = [code for code in code_blocks if key in code]
            self.assertEqual(len(selected), 1, key)
            self.assertEqual(subprocess.check_output([sys.executable, '-I', '-c', selected[0]], text=True, timeout=10), expected)

if __name__ == '__main__':
    unittest.main()
