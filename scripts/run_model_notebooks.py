"""Execute every model notebook in a fresh real Jupyter Python kernel.
Usage: python scripts/run_model_notebooks.py [output-directory]
Dependencies: numpy, matplotlib, nbformat, nbclient, ipykernel.
No training data/network/GPU required. Executed notebooks stay outside source.
"""
import json
import os
import pathlib
import sys
import tempfile
import time

# Avoid over-subscribing BLAS threads on small educational matrices.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
import nbformat
from nbclient import NotebookClient

root = pathlib.Path(__file__).resolve().parents[1]
args=[a for a in sys.argv[1:] if a!="--inprocess"]
inprocess="--inprocess" in sys.argv
output = pathlib.Path(args[0]).resolve() if args else pathlib.Path(tempfile.mkdtemp(prefix="model-notebooks-"))
output.mkdir(parents=True,exist_ok=True)
results={}
for path in sorted((root/"notebooks").glob("[0-9][0-9]-*.ipynb")):
    nb=nbformat.read(path,as_version=4)
    nbformat.validate(nb)
    assert all(c.get("execution_count") is None and not c.get("outputs") for c in nb.cells if c.cell_type=="code")
    # Capture the per-notebook verified metrics without editing source files.
    nb.cells.append(nbformat.v4.new_code_cell("import json; print('COURSE_METRICS='+json.dumps(metrics,allow_nan=False))"))
    start=time.monotonic()
    if inprocess:
        # Restricted systems may block both TCP and Unix sockets. This is
        # still an actual ipykernel/IPython kernel, using in-process channels.
        from ipykernel.inprocess.manager import InProcessKernelManager
        km=InProcessKernelManager();km.start_kernel()
        client=km.client();client.start_channels()
        def execute(source):
            client.execute(source)
            outputs=[];count=None
            while True:
                message=client.get_iopub_msg(timeout=120)
                typ=message["msg_type"];content=message["content"]
                if typ=="execute_input":count=content["execution_count"]
                elif typ=="stream":outputs.append(nbformat.v4.new_output("stream",name=content["name"],text=content["text"]))
                elif typ=="display_data":outputs.append(nbformat.v4.new_output("display_data",data=content["data"],metadata=content.get("metadata",{})))
                elif typ=="execute_result":outputs.append(nbformat.v4.new_output("execute_result",data=content["data"],metadata=content.get("metadata",{}),execution_count=content["execution_count"]))
                elif typ=="error":raise RuntimeError("\n".join(content["traceback"]))
                elif typ=="status" and content["execution_state"]=="idle":break
            return count,outputs
        try:
            execute("%matplotlib inline")
            for c in nb.cells:
                if c.cell_type=="code":c.execution_count,c.outputs=execute(c.source)
        finally:
            client.stop_channels();km.shutdown_kernel()
    else:
        NotebookClient(nb,timeout=120,kernel_name="python3",resources={"metadata":{"path":str(output)}}).execute()
    metrics_line=next(line for o in nb.cells[-1].outputs if o.output_type=="stream"
                      for line in o.text.splitlines() if line.startswith("COURSE_METRICS="))
    metrics=json.loads(metrics_line.split("=",1)[1])
    images=sum("image/png" in o.get("data",{}) for c in nb.cells if c.cell_type=="code" for o in c.outputs)
    nbformat.write(nb,output/path.name)
    results[path.stem]={"seconds":round(time.monotonic()-start,3),"metrics":metrics,"png_outputs":images}
    print(path.name,results[path.stem],flush=True)
    (output/"metrics.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")
assert len(results)==12,results.keys()
print("12/12 real Jupyter kernel notebook executions passed:",output)
