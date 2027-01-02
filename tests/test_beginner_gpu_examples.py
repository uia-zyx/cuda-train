"""Run the beginner CPU-only examples verbatim from the course, not GPU code."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class BeginnerGpuExamples(unittest.TestCase):
    def test_exact_tutorial_python(self):
        expected = {
            'lessons/09-linear-algebra/START_HERE.md': '[[19, 22, 29], [43, 50, 67]]',
            'lessons/09-linear-algebra/DEEP_DIVE.md': '48 104',
            'lessons/05-memory/DEEP_DIVE.md': '[0, 0, 0, 0]',
            'lessons/12-triton/START_HERE.md': '[True, True, False, False]',
            'lessons/12-triton/DEEP_DIVE.md': '[[58, 64], [139, 154]]',
        }
        for path, output in expected.items():
            source = (ROOT / path).read_text(encoding='utf-8')
            snippets = re.findall(r'```python\n(.*?)\n```', source, re.S)
            with self.subTest(path=path):
                self.assertEqual(len(snippets), 1)
                result = subprocess.run([sys.executable, '-I', '-c', snippets[0]],
                                        check=True, capture_output=True, text=True, timeout=10)
                self.assertIn(output, result.stdout)


if __name__ == '__main__':
    unittest.main()
