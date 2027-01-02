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

    def test_chat_role_and_shift_examples_against_lab(self):
        text = (ROOT / 'DATA_TOKENIZATION.md').read_text(encoding='utf-8')
        blocks = re.findall(r"```python\n(.*?)\n```", text, re.S)
        role = [code for code in blocks if 'def chat_input_ids' in code]
        sft = [code for code in blocks if 'def format_sft' in code]
        self.assertEqual(len(role), 1)
        self.assertEqual(len(sft), 1)
        expected_role = (
            "[1, 3, 69, 5, 4, 85, 81, 5, 2]\n"
            "[71, 89, 89, 79, 89, 90, 71, 84, 90]\n"
            "[214, 154, 214, 182]\n"
        )
        expected_sft = (
            "[1, 3, 69, 5, 4, 85, 81, 5, 2]\n"
            "[-100, -100, -100, -100, -100, 85, 81, 5, -100]\n"
            "[(4, 4, 85), (5, 85, 81), (6, 81, 5)]\n"
            "0.767528\n"
        )
        for code, expected in ((role[0], expected_role), (sft[0], expected_sft)):
            self.assertEqual(
                subprocess.check_output([sys.executable, '-I', '-c', code],
                                        text=True, timeout=10),
                expected)
        lab = str(ROOT / 'lessons/10-transformers/data_tokenization_lab.py')
        oracle = """
import itertools, runpy
module = runpy.run_path(LAB_PATH)
bpe = module["ByteBPE"]()  # exactly the untrained byte vocabulary of our lesson

def reference(messages):
    # Independent oracle: construct one block per message, select only
    # positions of the assistant payload and its END, then flatten.
    stream = [1]
    supervised = set()
    for role, text in messages:
        start = len(stream)
        payload = [value + 6 for value in bytes(text, "utf-8")]
        block = [{"user": 3, "assistant": 4}[role]] + payload + [5]
        if role == "assistant":
            supervised.update(range(start + 1, start + len(block)))
        stream += block
    stream += [2]
    targets = [(index - 1, stream[index - 1], stream[index])
               for index in sorted(supervised)]
    return stream, [token if index in supervised else -100
                    for index, token in enumerate(stream)], targets

contents = ["?", "OK", "ASSISTANT", "Да", "🙂", ""]
checked = 0
for prompt, answer in itertools.product(contents, repeat=2):
    for messages in [
        [("user", prompt), ("assistant", answer)],
        [("assistant", answer), ("user", prompt), ("assistant", "Да")],
    ]:
        expected_ids, expected_labels, expected_targets = reference(messages)
        assert chat_input_ids(messages) == expected_ids
        assert format_sft(messages) == (expected_ids, expected_labels)
        assert shifted_targets(expected_ids, expected_labels) == expected_targets
        assert module["format_chat"](messages, bpe) == (expected_ids, expected_labels)
        module["validate_example"](expected_ids, expected_labels, len(bpe.pieces) + 6)
        assert -100 not in expected_ids
        assert expected_ids.count(4) == sum(role == "assistant" for role, _ in messages)
        assert len(expected_targets) == sum(len(text.encode("utf-8")) + 1
                                           for role, text in messages if role == "assistant")
        checked += 1
assert checked == 72
assert math.isclose(mean_loss, -math.log(.5 * .25 * .8)/3, abs_tol=1e-12)

# A correct role identifier is inserted structurally. User content matching
# its spelling is never a special number. Unknown roles fail explicitly.
assert chat_input_ids([("user","ASSISTANT")]).count(4) == 0
for function in (chat_input_ids, format_sft,
                 lambda data: module["format_chat"](data, bpe)):
    try:
        function([("system", "x")])
    except ValueError:
        pass
    else:
        raise AssertionError("unknown role accepted")
for function in (format_sft, lambda data: module["format_chat"](data, bpe)):
    try:
        function([("user", "?")])
    except ValueError:
        pass
    else:
        raise AssertionError("unsupervised example accepted")
for inputs, targets in [([1],[]), ([1,2],[-100,-100])]:
    try:
        shifted_targets(inputs, targets)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid shift accepted")
"""
        program = role[0] + "\n" + sft[0] + "\nLAB_PATH=" + repr(lab) + "\n" + oracle
        self.assertEqual(subprocess.check_output([sys.executable, '-I', '-c', program],
                                                 text=True, timeout=10),
                         expected_role + expected_sft)

    def test_padding_and_packing_against_lab(self):
        text = (ROOT / 'DATA_TOKENIZATION.md').read_text(encoding='utf-8')
        blocks = re.findall(r"```python\n(.*?)\n```", text, re.S)
        padding = [code for code in blocks if 'fixed = 8 * len(lengths)' in code]
        packing = [code for code in blocks if 'def pack_examples' in code]
        self.assertEqual(len(padding), 1)
        self.assertEqual(len(packing), 1)
        expected_padding = "фиксированный: 16 8\nдинамический: 10 2\nупакованный: 8 0\n"
        expected_packing = (
            "[10, 11, 2, 20, 2]\n"
            "[-100, 11, 2, -100, 2]\n"
            "[0, 0, 0, 1, 1]\n"
            "[0, 1, 2, 0, 1]\n"
            "1 0 0 0 0\n"
            "1 1 0 0 0\n"
            "1 1 1 0 0\n"
            "0 0 0 1 0\n"
            "0 0 0 1 1\n"
            "[(0, 10, 11), (1, 11, 2), (3, 20, 2)]\n"
        )
        for code, expected in ((padding[0], expected_padding), (packing[0], expected_packing)):
            self.assertEqual(subprocess.check_output([sys.executable, '-I', '-c', code],
                                                     text=True, timeout=10), expected)

        lab = str(ROOT / 'lessons/10-transformers/data_tokenization_lab.py')
        oracle = """
import copy, itertools, runpy
module = runpy.run_path(LAB_PATH)

assert module["padding_cost"]([3,5], 2) == (8,10,2)

def independent_reference(examples):
    # Build permitted intervals independently, then initialize the matrix
    # only at causal pairs lying inside the same source interval.
    sizes = [len(tokens) for tokens, _ in examples]
    length = sum(sizes)
    mask = [[False] * length for _ in range(length)]
    ids = []
    labels = []
    segments = []
    positions = []
    start = 0
    for s, (tokens, targets) in enumerate(examples):
        end = start + len(tokens)
        for i in range(start, end):
            ids.append(tokens[i-start])
            labels.append(-100 if i == start else targets[i-start])
            segments.append(s)
            positions.append(i-start)
            for j in range(start, i+1):
                mask[i][j] = True
        start = end
    return ids, labels, segments, positions, mask

checked = 0
for count in range(1,4):
    for sizes in itertools.product(range(1,5), repeat=count):
        examples = []
        for s, size in enumerate(sizes):
            ids = [10 + s * 10 + k for k in range(size)]
            targets = [token if k % 2 == 0 else -100 for k, token in enumerate(ids)]
            examples.append((ids, targets))
        before = copy.deepcopy(examples)
        actual = pack_examples(examples)
        assert actual == independent_reference(examples)
        assert actual == module["pack_isolated"](examples)
        assert examples == before
        ids, labels, segments, positions, mask = actual
        assert sum(sum(row) for row in mask) == sum(n*(n+1)//2 for n in sizes)
        for i in range(len(ids)-1):
            if segments[i] != segments[i+1]:
                assert labels[i+1] == -100
                assert not mask[i+1][i]
        checked += 1
assert checked == 84

for bad in [[([], [])], [([1],[])] ]:
    for fn in (pack_examples, module["pack_isolated"]):
        try:
            fn(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid input accepted")
"""
        program = padding[0] + "\n" + packing[0] + "\nLAB_PATH=" + repr(lab) + "\n" + oracle
        self.assertEqual(subprocess.check_output([sys.executable, '-I', '-c', program],
                                                 text=True, timeout=10),
                         expected_padding + expected_packing)

    def test_dedup_examples_and_independent_oracles(self):
        text = (ROOT / 'DATA_TOKENIZATION.md').read_text(encoding='utf-8')
        blocks = re.findall(r"```python\n(.*?)\n```", text, re.S)
        markers = ['def sha_text', 'def normalized_key_demo', 'def shingles_demo',
                   'def signature_demo', 'def lsh_candidate_probability']
        expected = [
            "[97, 98, 99] 32 64\n"
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n"
            "True False\n",
            "ёж й\nFalse True\nstrasse\nFalse\n",
            "[('красный', 'шар'), ('летит', 'вверх'), ('шар', 'летит')]\n"
            "[('красный', 'шар'), ('шар', 'летит')]\n3 3 4 0.5\nNone\n",
            "['a', 'b', 'c', 'b']\n['a', 'b', 'a', 'd']\n12 24 0.5\n",
            "0.2 0.0784\n0.5 0.4375\n0.8 0.8704\n",
        ]
        snippets = []
        for marker, output in zip(markers, expected):
            selected = [code for code in blocks if marker in code]
            self.assertEqual(len(selected), 1)
            snippets.append(selected[0])
            self.assertEqual(subprocess.check_output([sys.executable, '-I', '-c', selected[0]],
                                                     text=True, timeout=10), output)
        lab = str(ROOT / 'lessons/10-transformers/data_tokenization_lab.py')
        oracle = r"""
import itertools, math, runpy
module = runpy.run_path(LAB_PATH)

samples = ["", "abc", "ABC", "  ЁЖ\tИ\u0306  ", "ёж й", "е", "ё",
           "Straße", "strasse", "🙂", "a a a", "a b a c", "x\n  y"]
for text in samples:
    assert sha_text(text) == module["sha"](text)
    assert normalized_key_demo(text) == module["normalized_key"](text)
for a, b in itertools.product(samples, repeat=2):
    assert exact_copy(a, b) == (a.encode("utf-8") == b.encode("utf-8"))

def list_shingles(text, k):
    words = module["normalized_key"](text).split()
    unique = []
    for i in range(len(words)):
        if i+k <= len(words):
            piece = tuple(words[i+j] for j in range(k))
            if piece not in unique:
                unique.append(piece)
    return unique

for k in range(1,5):
    for a, b in itertools.product(samples, repeat=2):
        a_list, b_list = list_shingles(a,k), list_shingles(b,k)
        a_set, b_set = shingles_demo(a,k), shingles_demo(b,k)
        assert a_set == set(a_list) == module["shingles"](a,k)
        assert b_set == set(b_list) == module["shingles"](b,k)
        common = sum(1 for x in a_list if x in b_list)
        union = len(a_list) + sum(1 for x in b_list if x not in a_list)
        expected = common / union if union else None
        assert jaccard_demo(a_set,b_set) == expected
        assert module["jaccard"](a_set,b_set) == expected
for function in (shingles_demo, module["shingles"]):
    try:
        function("abc",0)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid k accepted")

universe = ("a","b","c","d")
orders = list(itertools.permutations(universe))
sets = [set(group) for n in range(1,5) for group in itertools.combinations(universe,n)]
for a,b in itertools.product(sets, repeat=2):
    sig_a, sig_b = signature_demo(a,orders), signature_demo(b,orders)
    # Independent reference, select minimum position in each permutation.
    ref_a = [min(a,key=order.index) for order in orders]
    ref_b = [min(b,key=order.index) for order in orders]
    assert sig_a == ref_a and sig_b == ref_b
    equal = sum(x == y for x,y in zip(sig_a,sig_b))
    assert math.isclose(equal/len(orders), len(a & b)/len(a | b))

# Explicit Bernoulli event enumeration, independent of the closed formula.
for similarity in (0.,0.2,0.5,0.8,1.):
    for rows,bands in ((1,1),(2,2),(3,2)):
        total=0.
        for pattern in itertools.product([False,True],repeat=rows*bands):
            if any(all(pattern[i*rows:(i+1)*rows]) for i in range(bands)):
                count=sum(pattern)
                total += similarity**count * (1-similarity)**(len(pattern)-count)
        assert math.isclose(total,lsh_candidate_probability(similarity,rows,bands),abs_tol=1e-12)
try:
    signature_demo(set(), orders)
except ValueError:
    pass
else:
    raise AssertionError("empty MinHash accepted")
"""
        program = "\n".join(snippets) + "\nLAB_PATH=" + repr(lab) + "\n" + oracle
        self.assertEqual(subprocess.check_output([sys.executable, '-I', '-c', program],
                                                 text=True, timeout=10), "".join(expected))
