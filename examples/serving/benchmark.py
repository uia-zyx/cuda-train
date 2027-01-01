"""Actual OpenAI-compatible streaming request benchmark. Run only on an authorized endpoint.
No token estimate when the server omits usage; TTFT is time to first nonempty text chunk."""
import argparse,concurrent.futures,json,os,statistics,time,urllib.request
def percentile(xs,q):
    if not xs: return None
    s=sorted(xs);p=(len(s)-1)*q;lo=int(p);hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(p-lo)
def request(url,model,prompt,max_tokens):
    data={"model":model,"messages":[{"role":"user","content":prompt}],"temperature":0,
          "max_tokens":max_tokens,"stream":True,"stream_options":{"include_usage":True}}
    headers={"Content-Type":"application/json"}
    if os.getenv("OPENAI_API_KEY"):headers["Authorization"]="Bearer "+os.environ["OPENAI_API_KEY"]
    body=json.dumps(data).encode();start=time.perf_counter();first=None;tokens=None;chars=0;finish=False
    with urllib.request.urlopen(urllib.request.Request(url,data=body,headers=headers),timeout=120) as res:
        for raw in res:
            line=raw.decode("utf-8").strip()
            if not line.startswith("data:"):continue
            val=line[5:].strip()
            if val=="[DONE]":finish=True;break
            event=json.loads(val)
            if event.get("error"):raise RuntimeError("API returned error")
            if event.get("usage") is not None:tokens=event["usage"].get("completion_tokens")
            for c in event.get("choices",[]):
                text=c.get("delta",{}).get("content") or ""
                if text and first is None:first=time.perf_counter()-start
                chars+=len(text)
    if not finish:raise RuntimeError("stream ended without DONE")
    return {"ttft_s":first,"latency_s":time.perf_counter()-start,"completion_tokens":tokens,"chars":chars}
def main():
    p=argparse.ArgumentParser();p.add_argument("--url",default="http://127.0.0.1:8000/v1/chat/completions");p.add_argument("--model",required=True)
    p.add_argument("--concurrency",type=int,default=4);p.add_argument("--requests",type=int,default=8);p.add_argument("--max-tokens",type=int,default=64)
    a=p.parse_args()
    if not 1<=a.concurrency<=64 or not 1<=a.requests<=1000 or not 1<=a.max_tokens<=4096:raise SystemExit("bounds exceeded")
    prompt="Explain why GPU memory bandwidth matters, in two sentences."
    start=time.perf_counter();ok=[];failed=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futures=[ex.submit(request,a.url,a.model,prompt,a.max_tokens) for _ in range(a.requests)]
        for f in concurrent.futures.as_completed(futures):
            try:ok.append(f.result())
            except Exception as e:failed+=1;print("request failed:",type(e).__name__)
    elapsed=time.perf_counter()-start
    ttft=[x["ttft_s"] for x in ok if x["ttft_s"] is not None]
    lat=[x["latency_s"] for x in ok];known=all(x["completion_tokens"] is not None for x in ok) and bool(ok)
    print(json.dumps({"completed":len(ok),"failed":failed,"elapsed_s":elapsed,
      "concurrency":a.concurrency,"ttft_p50_s":percentile(ttft,.5),"ttft_p95_s":percentile(ttft,.95),
      "latency_p50_s":percentile(lat,.5),"latency_p95_s":percentile(lat,.95),
      "aggregate_output_tokens_s":sum(x["completion_tokens"] for x in ok)/elapsed if known else None},indent=2))
    if failed:raise SystemExit(1)
if __name__=="__main__":main()
