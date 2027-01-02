"""Run CPU compatibility and asynchronous-status models exactly as printed."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
class BeginnerCompileExamples(unittest.TestCase):
    def test_exact_snippets(self):
        text=(ROOT/'HARDWARE_DEPTH.md').read_text(encoding='utf-8')
        cases={
            'def choose_code': "(8, 6) ('cubin', (8, 6))\n(8, 9) ('cubin', (8, 9))\n(9, 0) ('JIT', (8, 6))\n('cubin', (8, 6))\n('no compatible code', None)\n('no compatible code', None)\n",
            'def check_request': "launch failed\nexecution failed\ncopy failed\nready: still compare result\n",
        }
        code_blocks=re.findall(r'```python\n(.*?)\n```',text,re.S)
        for key,expected in cases.items():
            selected=[code for code in code_blocks if key in code]
            self.assertEqual(len(selected),1,key)
            self.assertEqual(subprocess.check_output([sys.executable,'-I','-c',selected[0]],text=True,timeout=10),expected)
            if key=='def choose_code':
                subprocess.check_call([sys.executable,'-I','-c',selected[0]+'\nassert choose_code((8,6),[(8,9)],(8,6))==("JIT",(8,6))\nassert choose_code((8,9),[(8,6),(8,9)],None)==("cubin",(8,9))'])
if __name__=='__main__':
    unittest.main()
