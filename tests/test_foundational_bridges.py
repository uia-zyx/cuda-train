"""Run exact executable lesson snippets and independent coverage checks."""
from pathlib import Path
import contextlib
import io
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
TEXT=(ROOT/'FOUNDATIONAL_BRIDGES.md').read_text(encoding="utf-8")
PYTHON=re.findall(r"```python\n(.*?)\n```",TEXT,re.S)
CPP=re.findall(r"```cpp\n(.*?)\n```",TEXT,re.S)

class FoundationalBridgesTest(unittest.TestCase):
    def test_exact_python(self):
        expected=[
            "11\n12\n",
            "[[0, 8], [1, 9], [2], [3], [4], [5], [6], [7]]\n"
            "[[0], [1], [2], []]\n[[], [], [], []]\n",
            "5\n1 2\n",
            "16909060\n04 03 02 01 01 02 03 04\n16909060\n67305985\n",
        ]
        self.assertEqual(len(PYTHON),len(expected))
        for code,out in zip(PYTHON,expected):
            self.assertEqual(subprocess.check_output([sys.executable,'-I','-c',code],text=True,timeout=10),out)

    def test_grid_stride_and_flatten_independent_oracle(self):
        space={}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(PYTHON[1],space)
            exec(PYTHON[2],space)
        f=space['assignments']; flatten=space['flatten']
        for n in range(65):
            for blocks in range(1,5):
                for threads in range(1,9):
                    rows=f(n,blocks,threads)
                    expected=[[] for _ in range(blocks*threads)]
                    for index in range(n):
                        expected[index%(blocks*threads)].append(index)
                    self.assertEqual(rows,expected)
                    self.assertEqual(sorted(i for row in rows for i in row),list(range(n)))
        for args in [(-1,1,1),(1,0,1),(1,1,0)]:
            with self.assertRaises(ValueError): f(*args)
        for rows in range(1,8):
            for cols in range(1,8):
                oracle=[(r,c) for r in range(rows) for c in range(cols)]
                for expected,(r,c) in enumerate(oracle):
                    self.assertEqual(flatten(r,c,rows,cols),expected)
                for r,c in [(-1,0),(0,-1),(rows,0),(0,cols)]:
                    with self.assertRaises(ValueError): flatten(r,c,rows,cols)

    def test_exact_cpp(self):
        compiler=shutil.which("g++") or shutil.which("clang++")
        if compiler is None: self.skipTest("C++17 compiler unavailable")
        self.assertEqual(len(CPP),4)
        with tempfile.TemporaryDirectory() as td:
            for i,code in enumerate(CPP):
                src=Path(td)/f"example{i}.cpp"; exe=Path(td)/f"example{i}"
                src.write_text(code,encoding="utf-8")
                subprocess.run([compiler,"-std=c++17","-pthread","-Wall","-Wextra","-pedantic-errors",str(src),"-o",str(exe)],check=True,timeout=60)
                result=subprocess.check_output([str(exe)],text=True,timeout=10)
                if i<3:
                    self.assertEqual(result,["7 9\n8\n","6 13\n","12\n"][i])
                else:
                    # Do not make the common x86 layout into a universal ABI contract.
                    size,alignment,offset=map(int,result.split())
                    self.assertGreaterEqual(size,5)
                    self.assertGreaterEqual(alignment,1)
                    self.assertGreaterEqual(offset,1)
                    self.assertLessEqual(offset+4,size)

    def test_diagrams(self):
        paths=re.findall(r"\]\((docs/diagrams/bridge-[\w-]+\.svg)\)",TEXT)
        self.assertEqual(len(paths),4)
        for path in paths:
            doc=ET.parse(ROOT/path).getroot()
            self.assertTrue(doc.attrib.get('viewBox'))
            self.assertIsNotNone(doc.find('{http://www.w3.org/2000/svg}title'))
            self.assertIsNotNone(doc.find('{http://www.w3.org/2000/svg}desc'))
            colors={node.attrib.get('fill') for node in doc.iter()}
            self.assertTrue({'#dbeafe','#ffedd5'}<=colors,(path,colors))

if __name__=="__main__":
    unittest.main()
