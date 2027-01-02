"""Run exact introductory cluster snippets on CPU; no Kubernetes/GPU required."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
class BeginnerClusterExamples(unittest.TestCase):
    def test_exact_snippets(self):
        text = (ROOT / 'CLUSTER_SERVING_DEPTH.md').read_text(encoding='utf-8')
        cases = {
            '02': "['A', 'C']\n",
            '05': 'loading False None None\nready True True True\ndraining True False True\nstuck True False False\n',
            '10': '3000.0 5 5\n',
            '11': '2 1 False\n2 2 True\n',
        }
        for chapter, expected in cases.items():
            body = text.split('## ' + chapter + '.', 1)[1]
            body = re.split(r'\n## \d{2}\. ', body, maxsplit=1)[0]
            snippets = re.findall(r'```python\n(.*?)\n```', body, re.S)
            self.assertEqual(len(snippets), 1, chapter)
            run = subprocess.run([sys.executable, '-I', '-c', snippets[0]], capture_output=True, check=True, text=True, timeout=10)
            self.assertEqual(expected, run.stdout, chapter)
            if chapter == '10':
                for queues, expected in [('[600, 600]', '600.0 1 2\n'),('[6000, 6000]', '6000.0 10 6\n')]:
                    changed=snippets[0].replace('[2400, 3600]', queues)
                    self.assertEqual(subprocess.check_output([sys.executable, '-I', '-c', changed], text=True, timeout=10),expected)

if __name__ == '__main__':
    unittest.main()
