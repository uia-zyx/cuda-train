"""Execute all independent CPU mathematics labs and validate question data."""
import json, runpy, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LESSONS=sorted((ROOT/"lessons").glob("[0-9][0-9]-*"))
class MathLabsTests(unittest.TestCase):
    def test_all_labs(self):
        self.assertEqual(len(LESSONS),15)
        for d in LESSONS:
            with self.subTest(lesson=d.name):
                runpy.run_path(str(d/"math_lab.py"),run_name="__main__")
    def test_quizzes(self):
        for d in LESSONS:
            with self.subTest(lesson=d.name):
                q=json.loads((d/"quiz.json").read_text())
                self.assertGreaterEqual(len(q),3)
                for item in q:
                    self.assertEqual(len(item["options"]),4)
                    self.assertEqual(len(set(item["options"])),4)
                    self.assertTrue(0<=item["correct"]<4)
                    self.assertTrue(item["explanation"].strip())
