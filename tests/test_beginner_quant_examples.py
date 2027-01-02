"""Exact CPU teaching snippets for GPTQ, AWQ and SmoothQuant."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]

class BeginnerQuantExamples(unittest.TestCase):
    def test_exact_snippets(self):
        text = (ROOT / 'QUANTIZATION.md').read_text(encoding='utf-8')
        cases = {
            '4.2.': ('samples =', '[1, 1] [1, 0] 0.12\n1.0 0.05\n'),
            '4.3.': ('def int4', '2.9 2.9\n3.471429 2.828571\n'),
            '4.4.': ('def quant', '16 16.0\n18.285714 16.0\n'),
            '4.5.': ('def fake_weight', '1 0.5\n0.6 1 0.5\n0.4 0 0.0\n'),
            '4.6.': ('def restore', '1 0.001327 2.251327\n4 0.03602 0.030918\nchosen on calibration: 1\n'),
        }
        for chapter, (fragment, expected) in cases.items():
            body = text.split('### ' + chapter, 1)[1]
            body = re.split(r'\n(?:### 4\.\d+\.|## 5\.)', body, maxsplit=1)[0]
            snippets = [x for x in re.findall(r'```python\n(.*?)\n```', body, re.S) if fragment in x]
            self.assertEqual(len(snippets), 1, chapter)
            code = snippets[0]
            self.assertEqual(subprocess.check_output([sys.executable,'-I','-c',code],text=True,timeout=10), expected)
            if chapter == '4.3.':
                subprocess.check_call([sys.executable,'-I','-c',code+'\nassert int4([0,0]) == [0,0]\nassert dot([1,2],[3,4]) == 11'])
            if chapter == '4.5.':
                subprocess.check_call([sys.executable,'-I','-c',code+'\nassert fake_weight(-3) == 0 and fake_weight(3) == 1\nassert loss(fake_weight(w_with), target) == 0'])
            if chapter == '4.6.':
                subprocess.check_call([sys.executable,'-I','-c',code+'\nassert restore(4,1) == 1 and chosen == 1\nassert mse(held_out,4) < mse(held_out,1)'])
            if chapter == '4.4.':
                subprocess.check_call([sys.executable,'-I','-c',code+'\nassert quant([0,0]) == [0,0]\nassert math.isclose(dot(xx,ww),dot(x,w))'])

if __name__ == '__main__':
    unittest.main()
