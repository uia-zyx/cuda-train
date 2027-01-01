"""Execute all independent CPU mathematics labs and validate question data."""
import json, runpy, unittest, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LESSONS=sorted((ROOT/"lessons").glob("[0-9][0-9]-*"))
class MathLabsTests(unittest.TestCase):
    def test_all_labs(self):
        self.assertEqual(len(LESSONS),15)
        for d in LESSONS:
            with self.subTest(lesson=d.name):
                runpy.run_path(str(d/"math_lab.py"),run_name="__main__")
    def test_additional_engineering_labs(self):
        for rel in ("03-math/cs_lab.py","03-math/python_basics.py","08-profiling/metrics_lab.py","10-transformers/llm_algorithms.py","14-serving/cluster_lab.py","15-capstone/model_adapter_lab.py","09-linear-algebra/quantization_lab.py","11-pytorch/optimizer_lab.py","15-capstone/neural_networks_lab.py","15-capstone/architecture_lab.py","03-math/math_depth_lab.py","05-memory/hardware_depth_lab.py","10-transformers/data_tokenization_lab.py"):
            with self.subTest(lab=rel):
                runpy.run_path(str(ROOT/"lessons"/rel),run_name="__main__")
    def test_evaluation_production_lab(self):
        subprocess.run([sys.executable,str(ROOT/"lessons/15-capstone/evaluation_production_lab.py")],check=True)
    def test_engine_profiling_lab(self):
        subprocess.run([sys.executable,str(ROOT/"lessons/14-serving/engine_profiling_lab.py")],check=True)
    def test_python_torch_depth_lab(self):
        subprocess.run([sys.executable,str(ROOT/"lessons/11-pytorch/python_torch_depth_lab.py")],check=True)
    def test_distributed_training_depth_lab(self):
        subprocess.run([sys.executable,str(ROOT/"lessons/13-distributed/distributed_training_depth_lab.py")],check=True)
    def test_cluster_serving_lab(self):
        subprocess.run([sys.executable,str(ROOT/"lessons/14-serving/cluster_serving_lab.py")],check=True)
    def test_vision_networks_depth_lab(self):
        subprocess.run([sys.executable,str(ROOT/"lessons/15-capstone/vision_networks_depth_lab.py")],check=True)
    def test_multimodal_depth_lab(self):
        subprocess.run([sys.executable,str(ROOT/"lessons/10-transformers/multimodal_depth_lab.py")],check=True)
    def test_gpu_kernels_depth_lab(self):
        subprocess.run([sys.executable,str(ROOT/"lessons/06-primitives/gpu_kernels_depth_lab.py")],check=True)
    def test_tiny_transformer_depth_lab(self):
        subprocess.run([sys.executable,str(ROOT/"lessons/10-transformers/tiny_transformer_depth_lab.py")],check=True)
    def test_finetuning_alignment_depth_lab(self):
        subprocess.run([sys.executable,str(ROOT/"lessons/11-pytorch/finetuning_alignment_depth_lab.py")],check=True)
    def test_performance_interview_labs(self):
        subprocess.run([sys.executable,str(ROOT/"lessons/15-capstone/performance_interview_labs.py")],check=True)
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
