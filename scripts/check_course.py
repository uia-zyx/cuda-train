"""Check repository-local Markdown links, staged lesson count, and example presence."""
from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
for p in root.rglob("*.md"):
    if any(name in p.parts for name in ("build", "node_modules", "dist")):continue
    # Code examples may contain C++/Triton expressions like kernel[grid](...).
    # Fenced and inline literals are not Markdown navigation links.
    content=re.sub(r"(?ms)^\s*```[^\n]*\n.*?^\s*```\s*$","",p.read_text())
    content=re.sub(r"`[^`\n]*`","",content)
    for target in re.findall(r"\]\(([^ )]+)\)",content):
        if target.startswith(("https://","http://","#","mailto:")):continue
        path=(p.parent/target.split("#")[0]).resolve()
        if not path.exists():raise SystemExit(f"Broken link: {p.relative_to(root)} -> {target}")
lessons=sorted(p for p in (root/"lessons").iterdir() if p.is_dir() and p.name[:2].isdigit())
assert [p.name[:2] for p in lessons]==[f"{i:02}" for i in range(1,16)],"lesson sequence"
for lesson in lessons:
    for name in ("README.md","START_HERE.md","PRACTICE.md","Makefile"):
        assert (lesson/name).is_file(), (lesson,name)
    assert any(p.suffix in (".cpp",".cu",".py") for p in lesson.iterdir()), lesson
assert len(list((root/"lessons").glob("*/[0-9][0-9]_*.cu")))==16,"CUDA lab count"
assert len(list((root/"lessons").glob("*/[0-9][0-9]_*.cpp")))==4,"CPU lab count"
print(f"Course structure PASS: {len(lessons)} lessons, 16 CUDA, 4 C++")
