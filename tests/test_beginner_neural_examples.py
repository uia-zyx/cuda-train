"""Run exact introductory neural-network examples from the reader."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]

class BeginnerNeuralExamples(unittest.TestCase):
    def test_exact_examples(self):
        markdown = (ROOT / 'NEURAL_NETWORKS_FROM_ZERO.md').read_text(encoding='utf-8')
        expected = ['[0.245, 0.665, 0.09] 0.408', '0.25 (2.953125, 0.002197)', '42.0 42.0 32.9476', 'simple 0.0',
                    '[0.330238, 0.669762] [0.660477, 2.679046]']
        snippets = re.findall(r'```python\n(.*?)\n```', markdown, re.S)
        self.assertEqual(len(snippets), len(expected))
        for snippet, output in zip(snippets, expected):
            with self.subTest(output=output):
                result = subprocess.run([sys.executable, '-I', '-c', snippet],
                                        check=True, capture_output=True, text=True, timeout=10)
                self.assertIn(output, result.stdout)
    def test_independent_data_example(self):
        markdown = (ROOT / 'DATA_TOKENIZATION.md').read_text(encoding='utf-8')
        section = markdown.split('## 10. Утечка данных и правильное разделение',1)[1].split('## 11.',1)[0]
        snippet = re.search(r'```python\n(.*?)\n```', section, re.S).group(1)
        result = subprocess.run([sys.executable,'-I','-c',snippet],check=True,capture_output=True,text=True,timeout=10)
        self.assertIn('1.0 0.5',result.stdout)

    def test_exact_optimizer_first_step(self):
        markdown = (ROOT / 'TRAINING.md').read_text(encoding='utf-8')
        snippets = re.findall(r'```python\n(.*?)\n```', markdown, re.S)
        expected = ['1.6 1.9 1.898','[0.0, 0.05, 0.1, 0.088284, 0.06, 0.031716, 0.02]','4.666667 5.5 1.533333','[0.6, 0.8] 1.0', '78.23 104.31', '0.0 1e-08', '16 32 32', '[13, -1] 11 [22, -11] [35, -12]']
        self.assertEqual(len(snippets), len(expected))
        for snippet, output in zip(snippets,expected):
            with self.subTest(output=output):
                result = subprocess.run([sys.executable, '-I', '-c', snippet],check=True,capture_output=True,text=True,timeout=10)
                self.assertIn(output, result.stdout)


if __name__ == '__main__':
    unittest.main()
