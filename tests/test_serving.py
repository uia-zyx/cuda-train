"""Exercise the real streaming HTTP client without external services or GPU."""
import json,sys,threading,unittest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lessons/14-serving"))
from benchmark import request,percentile

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_POST(self):
        data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert data["stream"] is True
        self.send_response(200);self.send_header("Content-Type","text/event-stream");self.end_headers()
        events=[{"choices":[{"delta":{"role":"assistant"}}]},
                {"choices":[{"delta":{"content":"hello"}}]},
                {"choices":[{"delta":{"content":" world"}}]}]
        if self.path!="/no-usage":events.append({"choices":[],"usage":{"completion_tokens":2}})
        for event in events:self.wfile.write(("data: "+json.dumps(event)+"\n\n").encode())
        if self.path!="/incomplete":self.wfile.write(b"data: [DONE]\n\n")

class ServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.base=f"http://127.0.0.1:{cls.server.server_address[1]}"
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.thread.join();cls.server.server_close()
    def test_usage(self):
        out=request(self.base+"/ok","test","test",4)
        self.assertEqual(out["completion_tokens"],2)
        self.assertEqual(out["chars"],11)
        self.assertGreaterEqual(out["ttft_s"],0)
        self.assertGreaterEqual(out["latency_s"],out["ttft_s"])
    def test_missing_usage(self):
        self.assertIsNone(request(self.base+"/no-usage","test","test",4)["completion_tokens"])
    def test_incomplete_stream(self):
        with self.assertRaises(RuntimeError):request(self.base+"/incomplete","test","test",4)
    def test_quantiles(self):
        self.assertIsNone(percentile([],.5))
        self.assertEqual(percentile([1,3],.5),2)
        self.assertAlmostEqual(percentile([2,4,6],.95),5.8)
