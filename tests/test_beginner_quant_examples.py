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
            if chapter == '4.4.':
                subprocess.check_call([sys.executable,'-I','-c',code+'\nassert quant([0,0]) == [0,0]\nassert math.isclose(dot(xx,ww),dot(x,w))'])

if __name__ == '__main__':
    unittest.main()
