"""Exact CPU bit-level examples. No GPU/kernel performance claims."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
class BeginnerFP4Examples(unittest.TestCase):
    def test_exact_snippets(self):
        text=(ROOT/'QUANTIZATION.md').read_text(encoding='utf-8').split('## 3.',1)[1].split('## 4.',1)[0]
        cases={
            'def decode_fp4': '0000 0.0\n0001 0.5\n0010 1.0\n0011 1.5\n0100 2.0\n0101 3.0\n0110 4.0\n0111 6.0\n1000 -0.0\n1001 -0.5\n1010 -1.0\n1011 -1.5\n1100 -2.0\n1101 -3.0\n1110 -4.0\n1111 -6.0\n',
            'def encode_fp4': '0000\n0010\n0010\n0110\n1110\n0111\n1000\n',
            'packed = bytes': '6309 [3, 6, 9]\n',
            'mx_scale_byte': '128 [6, 1, 0] [8.0, 1.0, 0.0]\n3e [7, 1, 0] [10.5, 0.875, 0.0]\n',
        }
        code_blocks=re.findall(r'```python\n(.*?)\n```',text,re.S)
        for key,expected in cases.items():
            selected=[code for code in code_blocks if key in code]
            self.assertEqual(len(selected),1,key)
            self.assertEqual(subprocess.check_output([sys.executable,'-I','-c',selected[0]],text=True,timeout=10),expected)
            if key=='def encode_fp4':
                subprocess.check_call([sys.executable,'-I','-c',selected[0]+'\nassert encode_fp4(-0.0)==8 and encode_fp4(-99)==15\nassert encode_fp4(0.75)==2'])
            if key=='def decode_fp4':
                subprocess.check_call([sys.executable,'-I','-c',selected[0]+'\nimport math\nassert math.copysign(1,decode_fp4(8))==-1 and decode_fp4(15)==-6'])
            if key=='mx_scale_byte':
                subprocess.check_call([sys.executable,'-I','-c',selected[0]+'\nassert mx_scale_byte==128 and nv_scale_byte==0x3e'])
if __name__=='__main__':
    unittest.main()
