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

    def test_viterbi_trace_and_independent_oracle(self):
        text = (ROOT / 'DATA_TOKENIZATION.md').read_text(encoding='utf-8')
        matches = [code for code in re.findall(r"```python\n(.*?)\n```", text, re.S)
                   if 'def viterbi_trace' in code]
        self.assertEqual(len(matches), 1)
        snippet = matches[0]
        expected = "['a', 'ba']\n[0.0, 2.303, 1.897, 2.9]\n[None, (0, 'a'), (0, 'ab'), (1, 'ba')]\n"
        self.assertEqual(subprocess.check_output([sys.executable, '-I', '-c', snippet],
                                                 text=True, timeout=10), expected)
        lab = str(ROOT / 'lessons/10-transformers/data_tokenization_lab.py')
        oracle = """
import itertools, runpy
lab = runpy.run_path(LAB_PATH)["unigram_segment"]

def all_paths(text, probabilities):
    if not text:
        return [([], 1.0)]
    paths = []
    for piece, weight in probabilities.items():
        if text.startswith(piece):
            for tail, tail_weight in all_paths(text[len(piece):], probabilities):
                paths.append(([piece] + tail, weight * tail_weight))
    return paths

for n in range(6):
    for letters in itertools.product("ab", repeat=n):
        word = "".join(letters)
        possible = all_paths(word, p)
        highest = max(weight for _, weight in possible)
        best_paths = [path for path, weight in possible
                      if math.isclose(weight, highest, rel_tol=1e-12)]
        parts, table, _ = viterbi_trace(word, p)
        assert parts in best_paths
        assert math.isclose(table[-1], -math.log(highest), abs_tol=1e-12)
        full_parts, full_cost = lab(word, p)
        assert full_parts == parts
        assert math.isclose(full_cost, table[-1], abs_tol=1e-12)
        assert "".join(parts) == word

paths = all_paths("aba", p)
assert math.isclose(sum(weight for _, weight in paths), 0.071)
assert len(paths) == 3
exercise = {"a":.10, "b":.10, "ab":.60, "ba":.10, "x":.10}
assert viterbi_trace("aba", exercise)[0] == ["ab", "a"]
for encode in (viterbi_trace, lab):
    try:
        encode("z", p)
    except ValueError:
        pass
    else:
        raise AssertionError("unsegmentable text must fail")
"""
        code = snippet + "\nLAB_PATH=" + repr(lab) + "\n" + oracle
        self.assertEqual(subprocess.check_output([sys.executable, '-I', '-c', code],
                                                 text=True, timeout=10), expected)
