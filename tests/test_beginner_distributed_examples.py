"""Run exact introductory distributed-training snippets, no GPU required."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]

class BeginnerDistributedExamples(unittest.TestCase):
    def test_exact_snippets(self):
        text = (ROOT / 'DISTRIBUTED_TRAINING_DEPTH.md').read_text(encoding='utf-8')
        cases = {
            '01': '(1, 1, 0, 1) [5, 13]',
            '02': '2.0 1.5 -0.15',
            '05': '[64, 40.0, 36.0, 32.0] [112.0, 49.0, 38.5, 28.0]',
            '10': '[[4, 6], [4, 6]] [[4], [6]] [4, 6]',
        }
        for chapter, expected in cases.items():
            body = text.split('## ' + chapter + '.', 1)[1]
            body = re.split(r'\n## \d{2}\. ', body, maxsplit=1)[0]
            snippets = re.findall(r'```python\n(.*?)\n```', body, re.S)
            self.assertEqual(len(snippets), 1, chapter)
            run = subprocess.run([sys.executable, '-I', '-c', snippets[0]],
                capture_output=True, check=True, text=True, timeout=10)
            self.assertIn(expected, run.stdout, chapter)

if __name__ == '__main__':
    unittest.main()
