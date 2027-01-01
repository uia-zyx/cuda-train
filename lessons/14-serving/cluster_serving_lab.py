"""CPU-only, local educational simulation and HTTP health/drain contract.
Not an LLM server and not a production scheduler; no external data/services.
"""
import argparse
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import ceil
import signal
import threading
import time
import unittest
from urllib.request import urlopen, Request
from urllib.error import HTTPError


@dataclass(frozen=True)
class Job:
    id: int
    arrival: int
    work: int


def p95(values):
    return sorted(values)[ceil(.95 * len(values))-1] if values else None


def simulate(jobs, workers=1, capacity=8, warmup=0):
    """Integer tick model, FIFO queue, equal workers, no token/GPU estimates.
    Completion frees worker at its exact end tick; new arrivals wait if full.
    """
    if workers < 1 or capacity < 0 or warmup < 0:
        raise ValueError("invalid capacity")
    jobs = sorted(jobs, key=lambda x: (x.arrival, x.id))
    if any(j.work <= 0 or j.arrival < 0 for j in jobs) or len({j.id for j in jobs}) != len(jobs):
        raise ValueError("invalid jobs")
    pending, running = deque(), {}
    waits, completed, rejected = [], [], []
    arrivals = deque(jobs)
    maximum_queue = 0

    def assign(tick):
        if tick < warmup:
            return
        while pending and len(running) < workers:
            job = pending.popleft()
            waits.append(tick-job.arrival)
            running[job.id] = (job,tick+job.work)

    t = 0
    while arrivals or pending or running:
        for i,(job,end) in list(running.items()):
            if end <= t:
                completed.append(i)
                del running[i]
        assign(t)
        while arrivals and arrivals[0].arrival == t:
            job = arrivals.popleft()
            if t >= warmup and len(running) < workers and not pending:
                waits.append(0)
                running[job.id]=(job,t+job.work)
            elif len(pending) < capacity:
                pending.append(job)
            else:
                rejected.append(job.id)
        maximum_queue=max(maximum_queue,len(pending))
        t += 1
    assert len(completed)+len(rejected)==len(jobs)
    return {"offered":len(jobs),"completed":len(completed),"rejected":len(rejected),
            "p95_wait_ticks":p95(waits),"max_queue":maximum_queue,"final_tick":max(0,t-1)}


def desired_replicas(current, mean_tokens, target, min_replicas=2, max_replicas=6):
    """Simplified arithmetic only; real HPA also uses policies, readiness and metrics."""
    if current<=0 or target<=0 or mean_tokens<0 or min_replicas>max_replicas:
        raise ValueError("invalid scaling input")
    return min(max_replicas,max(min_replicas,ceil(current*mean_tokens/target)))


def node_fit(free_gpus, requested):
    if requested<1:
        raise ValueError("positive GPU request required")
    return any(free>=requested for free in free_gpus)


@dataclass
class Health:
    warm_until: float
    max_active: int = 2
    draining: bool = False
    active: int = 0

    def __post_init__(self):
        self.lock=threading.Lock()

    def status(self, now):
        with self.lock:
            started = now >= self.warm_until
            return {"started":started,"ready":started and not self.draining,
                    "live":True,"active":self.active}

    def admit(self, now):
        with self.lock:
            if now < self.warm_until or self.draining or self.active >= self.max_active:
                return False
            self.active +=1
            return True

    def finish(self):
        with self.lock:
            if self.active<=0:
                raise RuntimeError("no admitted task")
            self.active-=1

    def drain(self):
        with self.lock:
            self.draining=True


def make_handler(health):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # do not log payload or query strings

        def respond(self,status,payload,content_type="application/json"):
            data=(json.dumps(payload) if isinstance(payload,dict) else payload).encode()
            self.send_response(status)
            self.send_header("Content-Type",content_type)
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):
                pass

        def do_GET(self):
            s=health.status(time.monotonic())
            flags={"/startup":s["started"],"/ready":s["ready"],"/live":s["live"]}
            if self.path in flags:
                ok=flags[self.path]
                self.respond(200 if ok else 503,{"ok":ok})
            elif self.path=="/metrics":
                self.respond(200,"# TYPE lab_active_requests gauge\n"
                             f"lab_active_requests {s['active']}\n"
                             "# TYPE llm_queued_tokens gauge\nllm_queued_tokens 0\n",
                             "text/plain; version=0.0.4")
            else:
                self.respond(404,{"error":"unknown path"})

        def do_POST(self):
            if self.path!="/infer":
                self.respond(404,{"error":"unknown path"})
                return
            try:
                size=int(self.headers.get("Content-Length","0"))
                if not 0<size<=1024:
                    raise ValueError
                data=json.loads(self.rfile.read(size))
                ticks=data["ticks"]
                if type(ticks) is not int or not 1<=ticks<=5:
                    raise ValueError
            except (ValueError,TypeError,KeyError):
                self.respond(400,{"error":"expected ticks integer 1..5"})
                return
            if not health.admit(time.monotonic()):
                self.respond(503,{"error":"not accepting work"})
                return
            try:
                time.sleep(ticks*.2)  # synthetic CPU delay, bounded 1s, no GPU.
                self.respond(200,{"synthetic":True,"ticks":ticks})
            finally:
                health.finish()
    return Handler


class LocalServer(ThreadingHTTPServer):
    daemon_threads=False
    def get_request(self):
        conn,address=super().get_request()
        conn.settimeout(3)
        return conn,address


def serve(port,warmup):
    if warmup < 0:
        raise ValueError("warmup >= 0")
    health=Health(time.monotonic()+warmup)
    stop=threading.Event()
    def drain(_signum,_frame):
        health.drain()
        stop.set()
    signal.signal(signal.SIGTERM,drain)
    signal.signal(signal.SIGINT,drain)
    # Intentionally loopback only; not a deployed inference server.
    with LocalServer(("127.0.0.1",port),make_handler(health)) as server:
        server.timeout=.2
        print(f"CPU health simulation listening on http://127.0.0.1:{port}",flush=True)
        while not stop.is_set():
            server.handle_request()
        # server_close waits for existing non-daemon bounded worker threads.


def experiment():
    jobs=[Job(i,i//3,3+(i%4)) for i in range(30)]
    for name,workers,warmup in [("one",1,0),("two",2,0),("two-cold",2,6)]:
        print(name,json.dumps(simulate(jobs,workers,capacity=8,warmup=warmup),sort_keys=True))


class Tests(unittest.TestCase):
    def test_capacity(self):
        jobs=[Job(i,0,2) for i in range(5)]
        r=simulate(jobs,workers=1,capacity=2)
        self.assertEqual((r["completed"],r["rejected"],r["max_queue"]), (3,2,2))
        self.assertEqual(r["p95_wait_ticks"],4)

    def test_parallel(self):
        jobs=[Job(i,0,2) for i in range(4)]
        self.assertEqual(simulate(jobs,workers=2)["final_tick"],4)
        self.assertEqual(simulate(jobs,workers=1)["final_tick"],8)

    def test_warmup(self):
        r=simulate([Job(1,0,3)],warmup=5)
        self.assertEqual((r["p95_wait_ticks"],r["final_tick"]),(5,8))

    def test_limit_zero(self):
        self.assertEqual(simulate([Job(0,0,1),Job(1,0,1)],capacity=0)["rejected"],1)

    def test_determinism(self):
        jobs=[Job(i,i//3,3+i%4) for i in range(30)]
        self.assertEqual(simulate(jobs),simulate(jobs))
        self.assertEqual(simulate(jobs)["offered"],30)

    def test_scale(self):
        self.assertEqual(desired_replicas(2,3000,1200),5)
        self.assertEqual(desired_replicas(2,99999,1200),6)
        self.assertEqual(desired_replicas(2,0,1200),2)

    def test_fragments(self):
        self.assertFalse(node_fit([1,1],2))
        self.assertTrue(node_fit([1,2],2))

    def test_health(self):
        h=Health(3)
        self.assertFalse(h.status(2)["ready"])
        self.assertTrue(h.status(2)["live"])
        self.assertFalse(h.admit(2))
        self.assertTrue(h.admit(3))
        self.assertTrue(h.admit(3))
        self.assertFalse(h.admit(3))
        h.drain()
        self.assertFalse(h.status(4)["ready"])
        self.assertEqual(h.status(4)["active"],2)
        h.finish();h.finish()
        self.assertFalse(h.admit(5))

    def test_http(self):
        h=Health(time.monotonic()+60)
        with LocalServer(("127.0.0.1",0),make_handler(h)) as server:
            worker=threading.Thread(target=server.serve_forever)
            worker.start()
            base=f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(base+"/live",timeout=2) as res:
                    self.assertEqual(res.status,200)
                with self.assertRaises(HTTPError) as err:
                    urlopen(base+"/ready",timeout=2)
                self.assertEqual(err.exception.code,503)
                with h.lock:
                    h.warm_until=0
                with urlopen(base+"/startup",timeout=2) as res:
                    self.assertEqual(res.status,200)
                with urlopen(base+"/ready",timeout=2) as res:
                    self.assertEqual(res.status,200)
                req=Request(base+"/infer",data=b'{"ticks":1}',method="POST")
                with urlopen(req,timeout=2) as res:
                    self.assertTrue(json.load(res)["synthetic"])
                with urlopen(base+"/metrics",timeout=2) as res:
                    self.assertIn(b"lab_active_requests",res.read())
                h.drain()
                with self.assertRaises(HTTPError) as err:
                    urlopen(req,timeout=2)
                self.assertEqual(err.exception.code,503)
            finally:
                server.shutdown()
                worker.join()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action")
    sub.add_parser("experiment")
    serve_parser=sub.add_parser("serve")
    serve_parser.add_argument("--port",type=int,default=8080)
    serve_parser.add_argument("--warmup",type=float,default=3)
    args=parser.parse_args()
    if args.action=="experiment":
        experiment()
    elif args.action=="serve":
        serve(args.port,args.warmup)
    else:
        unittest.main(argv=["cluster_serving_lab.py"],verbosity=2)
