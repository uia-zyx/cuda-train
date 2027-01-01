"""Standard-library checks for generated content and Markdown safety."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from build import md_html, url_for, read_quiz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    ROOT = parser.parse_args().root.resolve()
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)
        subprocess.run([sys.executable,str(HERE/"build.py"),"--root",str(ROOT),"--out",str(dest)],check=True)
        for f in ("index.html","style.css","app.js","data.js","icon.svg",".nojekyll"):
            assert (dest/f).is_file(), f
        data = json.loads((dest/"data.js").read_text(encoding="utf-8").removeprefix("window.COURSE=").strip().removesuffix(";"))
        assert len(data["lessons"])==15
        assert [x["number"] for x in data["lessons"]]==list(range(1,16))
        assert all({"theory","practice"} <= {s["key"] for s in l["sections"]} for l in data["lessons"])
        assert all(l["code"] for l in data["lessons"])
        assert all(q["options"][q["correct"]] for l in data["lessons"] for q in l["quiz"])
        src=ROOT/"lessons/03-math/README.md"
        source="## Test\n\n| A | B |\n| --- | --- |\n| a | b |\n\n```cpp\n#include <cstdio>\n```\n\n<script>alert(1)</script> [bad](javascript:alert)"
        rendered=md_html(source,ROOT,src)
        assert "<table>" in rendered and "&lt;cstdio&gt;" in rendered and "<script>" not in rendered and 'href="javascript:' not in rendered
        assert url_for(ROOT,src,"reference.py")=="#lesson/03-math/code/reference.py"
        assert url_for(ROOT,src,"../04-cuda-runtime/README.md")=="#lesson/04-cuda-runtime/theory"
        assert url_for(ROOT,src,"../../PLAN.md")=="#doc/PLAN.md"
        bad=dest/"bad.json"
        bad.write_text('[{"question":"x","options":["a","b"],"correct":4,"explanation":"x"}]')
        try:
            read_quiz(bad)
            raise AssertionError("Invalid quiz must fail")
        except ValueError:
            pass
    print("Static site build and content tests PASS")
