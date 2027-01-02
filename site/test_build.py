"""Standard-library checks for generated content and Markdown safety."""
import argparse
import json
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from build import md_html, url_for, read_quiz, validate_svg, diagram_html, copy_diagrams, svg_has_colour, REPOSITORY, self_link

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    ROOT = parser.parse_args().root.resolve()
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)
        subprocess.run([sys.executable,str(HERE/"build.py"),"--root",str(ROOT),"--out",str(dest)],check=True)
        for f in ("index.html","style.css","app.js","editor.js","playground.js","terms.js","visuals.js","data.js","icon.svg",".nojekyll"):
            assert (dest/f).is_file(), f
        data = json.loads((dest/"data.js").read_text(encoding="utf-8").removeprefix("window.COURSE=").strip().removesuffix(";"))
        index=(dest/"index.html").read_text(encoding="utf-8")
        assert "Compute Atlas" in index and "АТЛАС ВЫЧИСЛЕНИЙ" in index
        assert f'https://github.com/{REPOSITORY}"' in index
        assert self_link("https://github.com/uia-zyx/cuda-train-fork")=="https://github.com/uia-zyx/cuda-train-fork"
        assert self_link("https://colab.research.google.com/github/uia-zyx/cuda-train/blob/main/notebooks/x.ipynb").endswith(f"/github/{REPOSITORY}/blob/main/notebooks/x.ipynb")
        assert 'const KEY = "cuda-train:v1"' in (dest/"app.js").read_text(encoding="utf-8")
        for name in ("data.js","editor.js","playground.js","terms.js","app.js","style.css","visuals.js","icon.svg"):
            stamp=hashlib.sha256((dest/name).read_bytes()).hexdigest()[:16]
            assert f'"./{name}?v={stamp}"' in index
        assert len(data["lessons"])==15
        ruler = next(x for x in data["curriculum"] if 'math-slide-rule.svg' in x["html"])
        assert 'data-visual="slide-rule"' in ruler["html"] and 'math-log-linear-scale.svg' in ruler["html"]
        rounding = next(x for x in data["curriculum"] if 'math-basic-rounding.svg' in x["html"])
        assert 'data-diagram-colour="yes"' in rounding["html"]
        assert svg_has_colour(ROOT/"docs/diagrams/math-basic-rounding.svg")
        assert not svg_has_colour(ROOT/"docs/diagrams/cpp-clarity-array.svg")
        if (ROOT/"site"/"curriculum.json").is_file():
            curriculum=data["curriculum"]
            assert len(curriculum)>=200
            assert len({l["id"] for l in curriculum})==len(curriculum)
            assert len({l["text"] for l in curriculum})==len(curriculum)
            assert [l["number"] for l in curriculum]==list(range(1,len(curriculum)+1))
            assert all(len(l["text"].split())>=45 and l["check"].strip() and l["answer"].strip() and l["html"] for l in curriculum)
            assert {"architectures","frontier","cuda135"} <= {l["module"] for l in curriculum}
            assert all("<script>" not in l["html"] and 'href="javascript:' not in l["html"] for l in curriculum)
            glossary=data["glossary"]
            if (ROOT/"site"/"learning_context.json").is_file():
                authored=json.loads((ROOT/"site"/"learning_context.json").read_text(encoding="utf-8"))
                actual={l["id"]:l["context"] for l in curriculum if "context" in l}
                actual_terms={t["term"]:t["context"] for t in glossary if "context" in t}
                assert actual==authored["lessons"] and actual_terms==authored["terms"]
                assert len(actual)>=101 and len(actual_terms)>=53
                assert data["contextCoverage"]=={"lessons":len(actual),"totalLessons":len(curriculum),"terms":len(actual_terms),"totalTerms":len(glossary)}
                assert all(x["id"] in actual for x in curriculum[:85])
                assert "log₂ N / log₂(x) / log2 / log₂" in actual_terms
                bridges=[l for l in curriculum if l["id"].startswith("bridge-")]
                assert len(bridges)>=5 and all(l["id"] in actual for l in bridges)
                models=[l for l in curriculum if l["module"]=="models-scratch"]
                assert len(models)>=16 and all(l["id"] in actual for l in models)
                notebook_lessons=[l for l in models if f"colab.research.google.com/github/{REPOSITORY}/blob/main/notebooks/" in l["html"]]
                assert len(notebook_lessons)>=12
                assert len(list((ROOT/"notebooks").glob("[0-9][0-9]-*.ipynb")))==12
            assert len(glossary)>=200 and len({t["term"].casefold() for t in glossary})==len(glossary)
            assert all(0<=i<len(glossary) for l in curriculum for i in l["terms"])
            lifetime=next(l for l in curriculum if l["title"]=="Lifetime асинхронных буферов")
            assert "Lifetime" in {glossary[i]["term"] for i in lifetime["terms"]}
            assert sum(bool(l["terms"]) for l in curriculum) >= len(curriculum)*.8


        if (ROOT/"NEURAL_NETWORKS_FROM_ZERO.md").is_file():
            chapters=[d for d in data["docs"] if d.get("track")=="NEURAL_NETWORKS_FROM_ZERO.md"]
            assert [d["chapter"] for d in chapters]==list(range(1,21))
            assert all(d["html"] and d["text"] for d in chapters)
        assert [x["number"] for x in data["lessons"]]==list(range(1,16))
        assert all({"theory","practice"} <= {s["key"] for s in l["sections"]} for l in data["lessons"])
        for lesson in data["lessons"]:
            if (ROOT/"lessons"/lesson["id"]/"START_HERE.md").is_file():
                assert lesson["sections"][0]["key"]=="start", "Введение должно быть первым разделом"

        assert all(l["code"] for l in data["lessons"])
        assert all(q["options"][q["correct"]] for l in data["lessons"] for q in l["quiz"])
        src=ROOT/"lessons/03-math/README.md"
        source="## Test\n\n| A | B |\n| --- | --- |\n| a | b |\n\n```cpp\n#include <cstdio>\n```\n\n<script>alert(1)</script> [bad](javascript:alert)"
        rendered=md_html(source,ROOT,src)
        assert "<table>" in rendered and "&lt;cstdio&gt;" in rendered and "<script>" not in rendered and 'href="javascript:' not in rendered
        headings=md_html("### Глава\n### Глава\n### Глава-1\n#### Подглава",ROOT,src)
        anchors=re.findall(r'<h[2-6] id="([^"]+)"',headings)
        assert len(anchors)==len(set(anchors))==4, anchors
        assert url_for(ROOT,src,"reference.py")=="#lesson/03-math/code/reference.py"
        assert url_for(ROOT,ROOT/"CLUSTER_SERVING_DEPTH.md","lessons/14-serving/gpu-worker.yaml")=="#lesson/14-serving/code/gpu-worker.yaml"
        serving=next(x for x in data["lessons"] if x["id"]=="14-serving")
        assert {"gpu-worker.yaml","gpu-hpa.yaml","prometheus-adapter-rules.yaml","cluster_serving_lab.py"} <= {x["name"] for x in serving["code"]}
        assert url_for(ROOT,src,"../04-cuda-runtime/README.md")=="#lesson/04-cuda-runtime/theory"
        assert url_for(ROOT,src,"START_HERE.md")=="#lesson/03-math/start"

        assert url_for(ROOT,src,"../../PLAN.md")=="#doc/PLAN.md"
        bad=dest/"bad.json"
        bad.write_text('[{"question":"x","options":["a","b"],"correct":4,"explanation":"x"}]')
        try:
            read_quiz(bad)
            raise AssertionError("Invalid quiz must fail")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as temp:
        base=Path(temp).resolve()
        source=base/"lessons"/"01-environment"/"VISUAL.md"
        source.parent.mkdir(parents=True)
        folder=base/"docs"/"diagrams"
        folder.mkdir(parents=True)
        svg=folder/"gpu.svg"
        svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 80"><defs><marker id="arrow" markerWidth="8" markerHeight="8"><path d="M0 0L8 4L0 8Z" fill="#222"/></marker></defs><rect x="5" y="5" width="60" height="50" fill="#eee"/><line x1="20" y1="20" x2="50" y2="20" marker-end="url(#arrow)"/><text x="10" y="60">CPU &amp; GPU</text></svg>',encoding="utf-8")
        validate_svg(svg)
        rendered=md_html("![Память](../../docs/diagrams/gpu.svg)",base,source)
        assert '<img src="./diagrams/gpu.svg"' in rendered
        assert 'data-diagram-colour="no"' in rendered and not svg_has_colour(svg)
        colour_svg=folder/"colour.svg"
        colour_svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"><path stroke="#174e9e" d="M0 0L10 10"/></svg>', encoding="utf-8")
        validate_svg(colour_svg)
        assert svg_has_colour(colour_svg)
        assert 'data-diagram-colour="yes"' in diagram_html(base,source,"colour","../../docs/diagrams/colour.svg")
        colour_svg.unlink()
        assert "<svg" not in rendered
        for href in ("https://example.com/gpu.svg","javascript:alert","../../README.md","../../docs/diagrams/../secret.svg"):
            assert "<img" not in diagram_html(base,source,"invalid",href)
        dest=base/"dist"
        dest.mkdir()
        assert copy_diagrams(base,dest)==1
        assert (dest/"diagrams"/"gpu.svg").read_bytes()==svg.read_bytes()
        bad=folder/"invalid.svg"
        for fragment in ('<script>alert(1)</script>', '<foreignObject><p>HTML</p></foreignObject>',
                         '<image href="https://example.com/x.png"/>', '<rect onclick="alert(1)"/>',
                         '<rect fill="url(https://example.com/x)"/>', '<use href="data:image/svg+xml,x"/>',
                         '<style>@import "https://example.com/x";</style>', '<?xml-stylesheet href="outside.css"?>'):
            bad.write_text('<svg xmlns="http://www.w3.org/2000/svg">'+fragment+'</svg>',encoding="utf-8")
            try:
                validate_svg(bad)
                raise AssertionError(f"Unsafe SVG accepted: {fragment}")
            except ValueError:
                pass
        bad.write_text('<!DOCTYPE svg [<!ENTITY x SYSTEM "file:///etc/passwd">]><svg xmlns="http://www.w3.org/2000/svg">&x;</svg>',encoding="utf-8")
        try:
            validate_svg(bad)
            raise AssertionError("Unsafe DTD accepted")
        except ValueError:
            pass
    print("Static site build, content and secure SVG tests PASS")
