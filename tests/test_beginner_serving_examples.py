"""Exact browser-runnable introductory serving examples; no GPU measurement."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]

class BeginnerServingExamples(unittest.TestCase):
    def test_exact_snippets(self):
        cases = {
            'lessons/14-serving/START_HERE.md': ['0.2 0.5 2.0 0.1'],
            'lessons/14-serving/DEEP_DIVE.md': ['([4.0, 1.0, 5.0, 5.0], 5.0)', '5 3'],
            'METRICS.md': ['470.0 150 1800', '0.4 0.3 0.6'],
        }
        for path, outputs in cases.items():
            content = (ROOT / path).read_text(encoding='utf-8')
            if path == 'METRICS.md':
                content = content.split('## 4. Инференс и кластеры', 1)[1].split('## 5.', 1)[0]
            snippets = re.findall(r'```python\n(.*?)\n```', content, re.S)
            self.assertEqual(len(snippets), len(outputs), path)
            for snippet, expected in zip(snippets, outputs):
                with self.subTest(path=path, expected=expected):
                    run = subprocess.run([sys.executable, '-I', '-c', snippet], check=True, capture_output=True, text=True, timeout=10)
                    self.assertIn(expected, run.stdout)

if __name__ == '__main__':
    unittest.main()
