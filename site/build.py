#!/usr/bin/env python3
"""Build a self-contained, no-network-required static course website."""
from __future__ import annotations
import argparse
import html
import json
import re
import shutil
from pathlib import Path
from urllib.parse import quote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = (
    ("README.md", "theory", "Теория"),
    ("DEEP_DIVE.md", "deep", "Углубление и математика"),
    ("PRACTICE.md", "practice", "Практика"),
    ("QUESTIONS.md", "questions", "Самопроверка"),
    ("ANSWERS.md", "answers", "Разбор ответов"),
)
DOCS = {
    "PLAN.md": "План обучения",
    "ROADMAP.md": "Полная дорожная карта (52 недели)",
    "EXAMPLES.md": "Все примеры",
    "INTERVIEW.md": "Собеседование",
    "SOURCES.md": "Источники",
    "projects/README.md": "Итоговые проекты",
    "projects/BENCHMARK.md": "Шаблон измерений",
    "README.md": "О курсе",
}
CODE_SUFFIXES = {".cpp", ".hpp", ".h", ".cu", ".cuh", ".py", ".sh", ".json", ".txt"}
GITHUB = "https://github.com/uia-zyx/cuda-train/blob/main/"
SECTIONS_BY_FILE = {name: key for name, key, _ in SECTIONS}
E = lambda s: html.escape(str(s), quote=True)

def url_for(root: Path, source: Path, value: str) -> str:
    """Rewrite repository-relative links to learning views; block unsafe schemes."""
    u = urlsplit(value)
    if u.scheme in ("https", "http"):
        return value
    if u.scheme or u.netloc:
        return "#"
    if not u.path:
        return "#" + quote(u.fragment) if u.fragment else "#home"
    dest = (source.parent / str(u.path)).resolve()
    try:
        rel = dest.relative_to(root).as_posix()
    except ValueError:
        return "#"
    if rel in DOCS:
        return "#doc/" + quote(rel)
    parts = rel.split("/")
    if len(parts) == 3 and parts[0] == "lessons":
        if parts[2] in SECTIONS_BY_FILE:
            return f"#lesson/{quote(parts[1])}/{SECTIONS_BY_FILE[parts[2]]}"
        if dest.suffix in CODE_SUFFIXES or dest.name == "Makefile":
            return f"#lesson/{quote(parts[1])}/code/{quote(parts[2])}"
    return GITHUB + quote(rel, safe="/")

def inline(text: str, root: Path, source: Path) -> str:
    """Subset of Markdown used in course, always escaping untrusted HTML."""
    pattern = re.compile(r"(`[^`\n]+`|\[[^\]\n]+\]\([^)\n]+\)|\*\*[^*\n]+\*\*|__[^_\n]+__|\*[^*\n]+\*)")
    result = []
    pos = 0
    for m in pattern.finditer(text):
        result.append(E(text[pos:m.start()]))
        item = m.group()
        if item.startswith("`"):
            result.append("<code>" + E(item[1:-1]) + "</code>")
        elif item.startswith("["):
            mm = re.match(r"\[([^]]+)\]\((.+)\)$", item)
            assert mm
            label, link = mm.groups()
            href = url_for(root, source, link)
            attr = ' rel="noopener noreferrer" target="_blank"' if href.startswith(("http://", "https://")) else ""
            result.append(f'<a href="{E(href)}"{attr}>{E(label)}</a>')
        elif item.startswith(("**", "__")):
            result.append("<strong>" + E(item[2:-2]) + "</strong>")
        else:
            result.append("<em>" + E(item[1:-1]) + "</em>")
        pos = m.end()
    result.append(E(text[pos:]))
    return "".join(result)

def cells(line: str) -> list[str]:
    return [s.strip().replace("\\|", "|") for s in re.split(r"(?<!\\)\|", line.strip().strip("|"))]

def md_html(text: str, root: Path, source: Path) -> str:
    lines = text.splitlines()
    out, paragraph = [], []
    list_type = None
    ids: dict[str, int] = {}
    def inl(s): return inline(s, root, source)
    def flush():
        nonlocal list_type
        if paragraph:
            out.append("<p>" + inl(" ".join(paragraph)) + "</p>")
            paragraph.clear()
        if list_type:
            out.append("</" + list_type + ">")
            list_type = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if re.match(r"^\s*```", line):
            flush()
            lang = re.sub(r"[^a-zA-Z0-9_+#-]", "", line.strip()[3:]) or "text"
            code = []
            i += 1
            while i < len(lines) and not re.match(r"^\s*```", lines[i]):
                code.append(lines[i])
                i += 1
            out.append(f'<div class="code-block"><div class="code-label">{E(lang)}</div><pre><code>{E(chr(10).join(code))}</code></pre></div>')
        elif line.strip().startswith("$$") or line.strip() == "\\[":
            flush()
            clean = line.strip()
            math_lines = [clean[2:]] if clean.startswith("$$") else []
            if clean.startswith("$$") and clean.endswith("$$") and len(clean) > 4:
                math_lines = [clean[2:-2]]
            else:
                i += 1
                while i < len(lines):
                    if lines[i].strip() in {"$$", "\\]"}:
                        break
                    math_lines.append(lines[i])
                    i += 1
            out.append('<div class="formula" aria-label="Формула"><code>' + E("\n".join(math_lines)) + '</code></div>')
        elif not line.strip():
            flush()
        elif re.fullmatch(r"\s*([-*_])(?:\s*\1){2,}\s*", line):
            flush(); out.append("<hr>")
        elif (m := re.match(r"^(#{1,6})\s+(.+)$", line)):
            flush()
            level = min(len(m[1]) + 1, 6)
            heading = m[2].strip().rstrip("#").strip()
            slug = re.sub(r"[^\w-]+", "-", heading.lower()).strip("-") or "section"
            n = ids.get(slug, 0)
            ids[slug] = n+1
            out.append(f'<h{level} id="{E(slug + (f"-{n}" if n else ""))}">{inl(heading)}</h{level}>')
        elif "|" in line and i+1 < len(lines) and re.match(r"^\s*\|?\s*:?-{3,}", lines[i+1]) and "|" in lines[i+1]:
            flush()
            headers = cells(line)
            out.append('<div class="table-wrap" tabindex="0" role="region" aria-label="Таблица"><table><thead><tr>' + "".join("<th scope=\"col\">" + inl(c) + "</th>" for c in headers) + "</tr></thead><tbody>")
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                row = cells(lines[i])
                out.append("<tr>" + "".join("<td>" + inl(c) + "</td>" for c in row) + "</tr>")
                i += 1
            out.append("</tbody></table></div>")
            i -= 1
        elif (lm := re.match(r"^\s*(?:([-+*])|(\d+)\.)\s+(.+)$", line)):
            wanted = "ol" if lm[2] else "ul"
            if paragraph or list_type != wanted:
                flush(); list_type = wanted
                out.append(f"<{wanted}>")
            item = lm[3]
            checked = re.match(r"^\[([ xX])\]\s*(.*)$", item)
            if checked:
                state = " checked" if checked[1].lower() == "x" else ""
                out.append(f'<li class="checklist"><input type="checkbox" disabled{state} aria-label="Контрольный пункт"> {inl(checked[2])}</li>')
            else:
                out.append("<li>" + inl(item) + "</li>")
        elif line.startswith(">"):
            flush(); out.append("<blockquote>" + inl(line[1:].strip()) + "</blockquote>")
        else:
            if list_type:
                flush()
            paragraph.append(line.strip())
        i += 1
    flush()
    return "".join(out)

def title_of(text: str, fallback: str) -> str:
    match = re.search(r"^#\s+(.+)$", text, re.M)
    return match[1].strip() if match else fallback

def read_quiz(path: Path) -> list[dict]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: quiz must be a list")
    result = []
    for i, q in enumerate(raw):
        if not isinstance(q, dict) or not isinstance(q.get("question"), str):
            raise ValueError(f"{path}:{i + 1}: invalid question")
        opts = q.get("options")
        idx = q.get("correct")
        if not isinstance(opts, list) or len(opts) < 2 or not all(isinstance(s, str) for s in opts) or type(idx) != int or not 0 <= idx < len(opts) or not isinstance(q.get("explanation"), str):
            raise ValueError(f"{path}:{i + 1}: invalid options/correct/explanation")
        result.append({k: q[k] for k in ("question", "options", "correct", "explanation")} | {"level": str(q.get("level", "База"))})
    return result

def lesson_data(root: Path, path: Path) -> dict:
    readme = (path / "README.md").read_text(encoding="utf-8")
    title = re.sub(r"^Урок\s+\d+\s*[·:–—-]?\s*", "", title_of(readme, path.name), flags=re.I)
    sections = []
    for name, key, label in SECTIONS:
        p = path / name
        if p.is_file():
            txt = p.read_text(encoding="utf-8")
            sections.append({"key": key, "title": label, "html": md_html(txt, root, p), "text": txt})
    # Include any extra Markdown enrichments in the lesson.
    known = {name for name, _, _ in SECTIONS}
    for p in sorted(path.glob("*.md")):
        if p.name not in known:
            txt = p.read_text(encoding="utf-8")
            sections.append({"key": p.stem.lower(), "title": title_of(txt,p.stem), "html": md_html(txt, root, p), "text": txt})
    code = []
    for p in sorted(path.iterdir()):
        if p.is_file() and p.name != "quiz.json" and (p.suffix in CODE_SUFFIXES or p.name == "Makefile"):
            code.append({"name": p.name, "text": p.read_text(encoding="utf-8"), "source": GITHUB + quote(p.relative_to(root).as_posix(), safe="/")})
    return {"id": path.name, "number": int(path.name.split("-")[0]), "title": title, "sections": sections, "code": code, "quiz": read_quiz(path / "quiz.json")}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "dist")
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    if not (root / "lessons").is_dir():
        parser.error(f"Missing course directory: {root / 'lessons'}")
    lessons = [lesson_data(root, p) for p in sorted((root / "lessons").iterdir()) if p.is_dir() and re.fullmatch(r"\d+-[a-z0-9-]+", p.name)]
    if not lessons:
        parser.error("No lessons found")
    docs = []
    for name, label in DOCS.items():
        p = root / name
        if p.is_file():
            txt = p.read_text(encoding="utf-8")
            docs.append({"id": name, "title": label, "html": md_html(txt, root, p), "text": txt})
    out.mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "style.css", "app.js", "icon.svg"):
        shutil.copy2(Path(__file__).parent / name, out / name)
    data = {"lessons": lessons, "docs": docs}
    # External JavaScript data, not interpolated into an HTML script tag.
    (out / "data.js").write_text("window.COURSE=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Built {len(lessons)} lessons · {sum(len(l['sections']) for l in lessons)} sections · {sum(len(l['code']) for l in lessons)} code files · {sum(len(l['quiz']) for l in lessons)} quiz questions → {out}")
if __name__ == "__main__":
    main()
