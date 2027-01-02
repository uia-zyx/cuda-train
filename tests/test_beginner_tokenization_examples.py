"""Execute the exact beginner Unicode, incremental UTF-8 and BPE snippets."""
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]

class BeginnerTokenizationExamples(unittest.TestCase):
    def test_exact_snippets(self):
        text=(ROOT/'DATA_TOKENIZATION.md').read_text(encoding="utf-8")
        cases={
            'letter = "Я"': '1071 Я 042F\n1 2 False\nTrue\n1\n',
            'number = ord("Я")': '1071 208 175 d0af\nЯ\n',
            'decoder = codecs.getincrementaldecoder': "''\n'Я'\n'!'\nЯ!\n",
            'def merge_pair': '(97, 98) 3 256 [[256, 256], [256, 97]]\n(256, 97) 1 257 [[256, 256], [257]]\n[256, 257]\n',
        }
        code_blocks=re.findall(r"```python\n(.*?)\n```",text,re.S)
        for key,expected in cases.items():
            selected=[code for code in code_blocks if key in code]
            self.assertEqual(len(selected),1,key)
            self.assertEqual(subprocess.check_output([sys.executable,'-I','-c',selected[0]],text=True,timeout=10),expected)
            if key=='def merge_pair':
                # Verify displayed toy rules and encoded text against the
                # existing full lab with its independent ByteBPE class.
                lab=str(ROOT/'lessons/10-transformers/data_tokenization_lab.py')
                check='\nimport runpy\nmodel=runpy.run_path('+repr(lab)+')["ByteBPE"]()\nassert model.train(["abab","aba"],2)==corpus\nassert model.merges==rules\nassert model.encode("ababa")==new_ids\nassert model.decode(new_ids)=="ababa"\n'
                subprocess.check_output([sys.executable,'-I','-c',selected[0]+check],text=True,timeout=10)
            elif key.startswith('decoder'):
                check='\ntry:\n    codecs.getincrementaldecoder("utf-8")(errors="strict").decode(bytes([208]),final=True)\nexcept UnicodeDecodeError:\n    pass\nelse:\n    raise AssertionError("truncation must fail")\n'
                subprocess.check_output([sys.executable,'-I','-c',selected[0]+check],text=True,timeout=10)
