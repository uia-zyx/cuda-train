"""Check repository-local Markdown links, staged lesson count, and example presence."""
from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
for p in root.rglob("*.md"):
    if "build" in p.parts:continue
    for target in re.findall(r"\]\(([^ )]+)\)",p.read_text()):
        if target.startswith(("https://","http://","#","mailto:")):continue
        path=(p.parent/target.split("#")[0]).resolve()
        if not path.exists():raise SystemExit(f"Broken link: {p.relative_to(root)} -> {target}")
lessons=sorted((root/"lessons").glob("*.md"))
assert [p.name[:2] for p in lessons]==[f"{i:02}" for i in range(15)],"lesson sequence"
assert len(list((root/"examples/cuda").glob("*.cu")))==15,"CUDA lab count"
assert len(list((root/"examples/cpp").glob("*.cpp")))==3,"CPU lab count"
print(f"Course structure PASS: {len(lessons)} lessons, 15 CUDA, 3 C++")
