"""Exact first-principles FSDP/TP/PP/CP snippets, CPU only."""
from pathlib import Path
import re
import subprocess
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]
class BeginnerParallelExamples(unittest.TestCase):
    def test_exact_snippets(self):
        text = (ROOT / 'DISTRIBUTED_TRAINING_DEPTH.md').read_text(encoding='utf-8')
        cases = {
            '06': ('shard0 =', '[2, 3, 4, 5] 40 68\n[2.0, 3.0, 4.0, 5.0] [1.8, 2.7] [3.6, 4.5]\n'),
            '07': ('x = [1, 2]', '[13, 16] [13, 16] [11, 17] [[1, 2], [2, 4]]\n'),
            '08': ('stages = 2', 'GPU 0 1 2 3 4 -\nGPU 1 - 1 2 3 4\n5 20.0\n'),
            '09': ('scores =', '1.5 6.0 4.0\n'),
        }
        for chapter,(fragment,expected) in cases.items():
            body = text.split('## ' + chapter + '.',1)[1]
            body = re.split(r'\n## \d{2}\. ',body,maxsplit=1)[0]
            snippets = [x for x in re.findall(r'```python\n(.*?)\n```',body,re.S) if fragment in x]
            self.assertEqual(len(snippets),1,chapter)
            self.assertEqual(subprocess.check_output([sys.executable,'-I','-c',snippets[0]],text=True,timeout=10),expected)
            if chapter=='08':
                alt=snippets[0].replace('stages = 2','stages = 4').replace('micro = 4','micro = 8')
                self.assertEqual(subprocess.check_output([sys.executable,'-I','-c',alt],text=True,timeout=10).splitlines()[-1],'11 27.3')
            if chapter=='09':
                alt=snippets[0].replace('[[1000, 1000], [1000 + math.log(4)]]','[[1000, 1000], []]').replace('[[1, 3], [5]]','[[1, 3], []]').replace('math.isclose(answer, 4.0)','math.isclose(answer, 2.0)')
                self.assertEqual(subprocess.check_output([sys.executable,'-I','-c',alt],text=True,timeout=10),'2.0 4.0 2.0\n')
if __name__ == '__main__':
    unittest.main()
