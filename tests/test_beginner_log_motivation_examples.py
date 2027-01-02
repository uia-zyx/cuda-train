"""Execute the lesson's new exact beginner logarithm examples and independent checks."""
from decimal import Decimal, localcontext
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]

class LogarithmMotivationTests(unittest.TestCase):
    def test_historical_teaching_table(self):
        with localcontext() as ctx:
            ctx.prec=50
            values={
                2345:"3.370143",6789:"3.831806",
                15920100:"7.201946",15920200:"7.201949",
                15920300:"7.201951",
            }
            for n, wanted in values.items():
                self.assertEqual(str(Decimal(n).log10().quantize(Decimal("0.000001"))), wanted)
            self.assertEqual(Decimal(values[2345])+Decimal(values[6789]),Decimal(values[15920200]))
            self.assertEqual(2345*6789,15920205)
            self.assertEqual(abs(2345*6789-15920200),5)

    def test_exact_snippets_and_independent_oracles(self):
        text=(ROOT/'MATH_FROM_ZERO.md').read_text(encoding="utf-8")
        chapter=text.split("## 2. Степени, корни, логарифмы и экспонента",1)[1].split("## 3. Сумма, среднее, произведение",1)[0]
        blocks=re.findall(r"```python\n(.*?)\n```",chapter,re.S)
        markers=['power_ratio = 100','def linear_probes','def reduction_demo',
                 'def next_power_of_two','product_p = p ** count']
        expected=[
            "20.0 6.0 3.0\n7.27 8\n",
            "(999999, 1000000)\n(999999, 20)\n",
            "(36, 7, 3)\n(15, 4, 3)\n",
            "5 3 8\n8 3 8\n9 4 16\n1000 10 1024\n53\n",
            "0.0 0.0\n-4605.17 -3912.02\nTrue\n",
        ]
        snippets=[]
        for marker,wanted in zip(markers,expected):
            chosen=[code for code in blocks if marker in code]
            self.assertEqual(len(chosen),1,marker)
            code=chosen[0];snippets.append(code)
            output=subprocess.check_output([sys.executable,'-I','-c',code],text=True,timeout=10)
            if marker=='def next_power_of_two':
                rows=output.splitlines(keepends=True)
                self.assertEqual("".join(rows[:-1]),wanted)
                self.assertAlmostEqual(float(rows[-1]),53.0)
            else:
                self.assertEqual(output,wanted,marker)
        oracle=r"""
import math
from decimal import Decimal, localcontext

# Brute force truth for present/absent search targets, including empty arrays.
for n in range(65):
    v=list(range(0,n*2,2))
    for target in range(-1, n*2+2):
        expected=v.index(target) if target in v else -1
        found, probes=binary_probes(v,target)
        assert found==expected and probes<=n.bit_length()
        assert linear_probes(v,target)[0]==expected

# Independent closed form and iterative doubling for integer capacity.
for n in list(range(1,257))+[2**53-1,2**53,2**53+1,2**100-1,2**100+1]:
    expected=1
    while expected<n:
        expected*=2
    assert next_power_of_two(n)==expected

# Tree meets N-1 additions and rounds = bit length of N-1 for N>=1.
for n in range(1,129):
    values=list(range(1,n+1))
    result,adds,rounds=reduction_demo(values)
    assert result==sum(values) and adds==n-1 and rounds==(n-1).bit_length()

for fn,value in [(next_power_of_two,0),(reduction_demo,[])]:
    try:
        fn(value)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid input accepted")

# Arbitrary-precision independent comparison survives binary float underflow.
with localcontext() as ctx:
    ctx.prec=40
    a=Decimal("0.01")**1000
    b=Decimal("0.02")**1000
    assert a>0 and b>a
    assert math.isclose(float(a.ln()),log_p)
    assert math.isclose(float(b.ln()),log_q)
assert 1.1**7<2<=1.1**8
"""
        program="\n".join(snippets)+"\n"+oracle
        subprocess.check_output([sys.executable,'-I','-c',program],text=True,timeout=10)

    def test_new_diagrams_and_stable_lesson_id(self):
        build=runpy.run_path(str(ROOT/'site/build.py'))
        for name in ['math-log-history-lookup.svg','math-log-scale-uses.svg',
                     'math-log-binary-search-cost.svg','math-log-reduction-rounds.svg']:
            path=ROOT/'docs/diagrams'/name
            build['validate_svg'](path)
            self.assertTrue(build['svg_has_colour'](path),name)
        manifest=json.loads((ROOT/'site/curriculum.json').read_text(encoding='utf-8'))
        rows=[x for x in manifest if x['id']=='math-2c98c9cc5215']
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['heading'],'2. Степени, корни, логарифмы и экспонента')
        text=(ROOT/'MATH_FROM_ZERO.md').read_text(encoding='utf-8')
        chapter=text.split("## 2. Степени, корни, логарифмы и экспонента",1)[1].split("## 3. Сумма, среднее, произведение",1)[0]
        html=build['md_html'](chapter,ROOT,ROOT/'MATH_FROM_ZERO.md')
        headings=build['heading_index'](html)
        self.assertIn('Зачем люди придумали логарифмы',headings[0]['title'])
        for name in ['math-log-history-lookup.svg','math-log-scale-uses.svg',
                     'math-log-binary-search-cost.svg','math-log-reduction-rounds.svg']:
            self.assertIn(name,html)
        self.assertGreaterEqual(html.count('data-diagram-colour="yes"'),4)
