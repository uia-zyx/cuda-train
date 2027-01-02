#!/usr/bin/env python3
"""Build a self-contained, no-network-required static course website."""
from __future__ import annotations
import argparse
import hashlib
import html
from html.parser import HTMLParser
import json
import os
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = (
    ("START_HERE.md", "start", "Введение простым языком"),
    ("README.md", "theory", "Теория"),
    ("DEEP_DIVE.md", "deep", "Углубление и математика"),
    ("TERMS.md", "terms", "Термины"),
    ("VISUAL.md", "visual", "Наглядно"),
    ("CODE_GUIDE.md", "code-guide", "Разбор кода"),
    ("PRACTICE.md", "practice", "Практика"),
    ("QUESTIONS.md", "questions", "Самопроверка"),
    ("ANSWERS.md", "answers", "Разбор ответов"),
)
DOCS = {
    "PLAN.md": "План обучения",
    "ROADMAP.md": "Полная дорожная карта (52 недели)",
    "CS_FOUNDATIONS.md": "Основы информатики",
    "MATH_FROM_ZERO.md": "Математика с нуля",
    "MATH_DEPTH.md": "Углублённая математика",
    "FOUNDATIONAL_BRIDGES.md": "Подготовительные уроки: память, синхронизация, индексы",
    "CPP_DEPTH.md": "Практический низкоуровневый C++",
    "HARDWARE_DEPTH.md": "Продвинутое программирование GPU",
    "CPP_SYNTAX.md": "Синтаксис C++ и CUDA",
    "GLOSSARY.md": "Словарь терминов",
    "TINY_TRANSFORMER_DEPTH.md": "Создаём свою маленькую LLM",
    "FINETUNING_ALIGNMENT_DEPTH.md": "Дообучение и выравнивание LLM",
    "PERFORMANCE_INTERVIEW_LABS.md": "Инженерный практикум и собеседования",
    "RESEARCH.md": "Исследования и реальные проекты",
    "JOB_TRACK.md": "Профессия CUDA-инженера",
    "LLM_ARCHITECTURES.md": "Продвинутые архитектуры LLM",
    "INFERENCE_FRONTIER.md": "Передовые технологии инференса",
    "CUDA_13_5.md": "CUDA 13.5 — новый GPU-трек",
    "DATA_TOKENIZATION.md": "Подготовка данных и токенизация",
    "PYTHON_TORCH_DEPTH.md": "Python, NumPy и PyTorch: память и отладка",
    "VISION_NETWORKS_DEPTH.md": "Нейросети: изображения, диффузия и графы",
    "MULTIMODAL_DEPTH.md": "Мультимодальные модели и практический инференс",
    "GPU_KERNELS_DEPTH.md": "Практикум GPU-ядер: точность и производительность",
    "DISTRIBUTED_TRAINING_DEPTH.md": "Распределённое обучение и память",
    "CLUSTER_SERVING_DEPTH.md": "Развёртывание LLM в GPU-кластере",
    "EVALUATION_PRODUCTION.md": "Оценка и эксплуатация LLM",
    "ENGINE_PROFILING.md": "Инженерия реального inference-движка",
    "NEURAL_NETWORKS_FROM_ZERO.md": "Создание нейросетей с нуля (20 глав)",
    "MODELS_FROM_SCRATCH.md": "Практикум создания моделей (Jupyter и Colab)",
    "LLM_ENGINEERING.md": "Инженерия языковых моделей (LLM)",
    "QUANTIZATION.md": "Квантование и форматы",
    "TRAINING.md": "Обучение и оптимизаторы",
    "GPU_TUNING.md": "Практический тюнинг и шардинг GPU",
    "HARDWARE_LABS.md": "Практические лабораторные по GPU и кластерам",
    "METRICS.md": "Справочник метрик",
    "docker/README.md": "Docker и воспроизводимый запуск",
    "EXAMPLES.md": "Все примеры",
    "INTERVIEW.md": "Собеседование",
    "VIDEO_LESSONS.md": "Видеоуроки на русском",
    "SOURCES.md": "Источники",
    "projects/README.md": "Итоговые проекты",
    "projects/BENCHMARK.md": "Шаблон измерений",
    "README.md": "О курсе",
}
CODE_SUFFIXES = {".c", ".cc", ".cxx", ".cpp", ".hpp", ".h", ".cu", ".cuh", ".py", ".sh", ".bash", ".json", ".txt", ".mk", ".yaml", ".yml"}
ORIGINAL_REPOSITORY = "uia-zyx/cuda-train"
REPOSITORY = os.environ.get("GITHUB_REPOSITORY", ORIGINAL_REPOSITORY)
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+", REPOSITORY):
    raise ValueError("Invalid GITHUB_REPOSITORY")
GITHUB = f"https://github.com/{REPOSITORY}/blob/main/"

def self_link(value: str) -> str:
    """Retarget only this course's own GitHub/Colab URLs after a repo rename."""
    for prefix in ("https://github.com/", "https://colab.research.google.com/github/"):
        old = prefix + ORIGINAL_REPOSITORY
        if value == old or value.startswith(old + "/"):
            return prefix + REPOSITORY + value[len(old):]
    old_owner, old_repo = ORIGINAL_REPOSITORY.split("/", 1)
    owner, repo = REPOSITORY.split("/", 1)
    old_pages = f"https://{old_owner}.github.io/{old_repo}"
    if value == old_pages or value.startswith(old_pages + "/"):
        return f"https://{owner}.github.io/{repo}" + value[len(old_pages):]
    return value
SECTIONS_BY_FILE = {name: key for name, key, _ in SECTIONS}
E = lambda s: html.escape(str(s), quote=True)

def url_for(root: Path, source: Path, value: str) -> str:
    """Rewrite repository-relative links to learning views; block unsafe schemes."""
    u = urlsplit(value)
    if u.scheme in ("https", "http"):
        return self_link(value)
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
        if dest.suffix == ".md" and dest.is_file():
            return f"#lesson/{quote(parts[1])}/{quote(dest.stem.lower())}"
        if dest.suffix in CODE_SUFFIXES or dest.name == "Makefile":
            return f"#lesson/{quote(parts[1])}/code/{quote(parts[2])}"
    return GITHUB + quote(rel, safe="/")

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
XML_NS = "http://www.w3.org/XML/1998/namespace"
SVG_TAGS = {
    "svg", "g", "defs", "title", "desc", "path", "rect", "circle", "ellipse", "line",
    "polyline", "polygon", "text", "tspan", "marker", "linearGradient", "radialGradient",
    "stop", "clipPath", "mask", "pattern", "use", "symbol",
}
SVG_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\.svg$")
LOCAL_REF = re.compile(r"#[A-Za-z_][A-Za-z0-9_.:-]*$")
URL_REF = re.compile(r"url\(\s*['\"]?(#[A-Za-z_][A-Za-z0-9_.:-]*)['\"]?\s*\)", re.I)

def validate_svg(path: Path) -> None:
    """Accept only self-contained static vector diagrams. No HTML, CSS or remote refs."""
    raw = path.read_bytes()
    if len(raw) > 512_000 or re.search(rb"<!\s*(?:DOCTYPE|ENTITY)|<\?xml-stylesheet", raw, re.I):
        raise ValueError(f"{path}: SVG too large or contains prohibited XML declarations")
    try:
        tree = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError(f"{path}: malformed SVG: {exc}") from exc
    if tree.tag != f"{{{SVG_NS}}}svg":
        raise ValueError(f"{path}: expected an SVG root with SVG namespace")
    for elem in tree.iter():
        if not isinstance(elem.tag, str) or not elem.tag.startswith(f"{{{SVG_NS}}}") or elem.tag.rsplit("}",1)[-1] not in SVG_TAGS:
            raise ValueError(f"{path}: prohibited SVG element {elem.tag}")
        for key, value in elem.attrib.items():
            local = key.rsplit("}",1)[-1].lower()
            namespace = key[1:].split("}",1)[0] if key.startswith("{") else ""
            if namespace and namespace not in (XLINK_NS, XML_NS):
                raise ValueError(f"{path}: invalid SVG attribute namespace")
            if local.startswith("on") or local in ("base", "src", "srcset"):
                raise ValueError(f"{path}: prohibited SVG attribute {key}")
            if local == "href":
                if not LOCAL_REF.fullmatch(value):
                    raise ValueError(f"{path}: external SVG href forbidden")
            elif re.search(r"javascript\s*:|data\s*:|https?\s*:|@import|expression\s*\(|\\", value, re.I):
                raise ValueError(f"{path}: prohibited SVG resource")
            elif "url(" in re.sub(r"\s+", "", value.lower()):
                stripped = URL_REF.sub("", value)
                if re.search(r"url\s*\(", stripped, re.I):
                    raise ValueError(f"{path}: SVG URL must reference a local id")
    # Image is served as a separate document, never inserted into DOM.
    # ElementTree does not preserve processing instructions; disallow all except XML header.
    cleaned = re.sub(rb"^\s*<\?xml\s+[^?]*\?>", b"", raw, count=1, flags=re.I)
    if b"<?" in cleaned:
        raise ValueError(f"{path}: prohibited processing instruction")

def diagram_path(root: Path, source: Path, value: str) -> Path | None:
    try:
        u = urlsplit(value)
        if u.scheme or u.netloc or u.query or u.fragment:
            return None
        folder = (root / "docs" / "diagrams").resolve()
        expected = root / "docs" / "diagrams"
        if folder != expected or not folder.is_dir():
            return None
        p = (source.parent / u.path).resolve()
        if p.parent != folder or not SVG_NAME.fullmatch(p.name) or not p.is_file():
            return None
        if (source.parent / u.path).is_symlink():
            return None
        return p
    except (ValueError, OSError):
        return None

def svg_has_colour(path: Path) -> bool:
    """Detect authored chromatic paint, not filename or a synthetic colour filter.

    Course diagrams use self-contained presentation attributes. Recognise hex
    RGB/RGBA, rgb() and the common named colour paints. Neutral greys, no-paint,
    local marker references and a transparent fill do not enable a toggle.
    Called only after validate_svg; never inject parsed SVG into page markup.
    """
    paints = {"fill", "stroke", "stop-color", "flood-color", "lighting-color", "color"}
    named = {"red", "blue", "green", "yellow", "orange", "purple", "violet", "indigo",
             "teal", "navy", "olive", "maroon", "aqua", "cyan", "magenta", "fuchsia",
             "lime", "pink", "brown", "gold", "coral", "tomato", "rebeccapurple"}
    for elem in ET.parse(path).getroot().iter():
        for key, raw in elem.attrib.items():
            if key.rsplit("}", 1)[-1].lower() not in paints:
                continue
            value = raw.strip().lower()
            if value in named:
                return True
            match = re.fullmatch(r"#([0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})", value)
            if match:
                digits = match.group(1)
                n = 1 if len(digits) in (3, 4) else 2
                rgba = [int(digits[i:i+n], 16) for i in range(0, len(digits), n)]
                if len(rgba) == 4 and rgba[3] == 0:
                    continue
                if len(set(rgba[:3])) > 1:
                    return True
            match = re.fullmatch(r"rgba?\(\s*(\d+(?:\.\d+)?%?)\s*[, ]\s*(\d+(?:\.\d+)?%?)\s*[, ]\s*(\d+(?:\.\d+)?%?)(?:\s*[,/]\s*(\d+(?:\.\d+)?%?))?\s*\)", value)
            if match:
                rgb = [float(x[:-1]) * 2.55 if x.endswith("%") else float(x) for x in match.groups()[:3]]
                alpha = match.group(4)
                if alpha is not None and float(alpha.rstrip("%")) == 0:
                    continue
                if max(rgb) - min(rgb) > 0.001:
                    return True
    return False


def diagram_html(root: Path, source: Path, alt: str, link: str) -> str:
    p = diagram_path(root, source, link)
    if p is None:
        return '<span class="diagram-unavailable">Диаграмма недоступна: ' + E(alt) + '</span>'
    validate_svg(p)
    href = "./diagrams/" + quote(p.name)
    colour = "yes" if svg_has_colour(p) else "no"
    visual = ' data-visual="slide-rule"' if p.name == "math-slide-rule.svg" else ""
    return (f'<span class="diagram" data-diagram-colour="{colour}"{visual}><a href="{E(href)}" target="_blank" rel="noopener noreferrer" '
            f'aria-label="{E(alt)} — открыть изображение полностью"><img src="{E(href)}" '
            f'alt="{E(alt)}" loading="lazy" decoding="async"></a>'
            f'<span class="diagram-caption">{E(alt)} · нажмите для увеличения ↗</span></span>')

def copy_diagrams(root: Path, out: Path) -> int:
    folder = root / "docs" / "diagrams"
    if not folder.exists():
        return 0
    if folder.resolve() != folder:
        raise ValueError("docs/diagrams must be a real repository directory")
    dest = out / "diagrams"
    dest.mkdir(exist_ok=True)
    count = 0
    for p in sorted(folder.glob("*.svg")):
        if p.is_symlink() or not SVG_NAME.fullmatch(p.name):
            raise ValueError(f"{p}: unsafe diagram filename or symlink")
        validate_svg(p)
        shutil.copy2(p, dest / p.name)
        count += 1
    return count

def inline(text: str, root: Path, source: Path) -> str:
    """Subset of Markdown used in course, always escaping untrusted HTML."""
    pattern = re.compile(r"(!?\[[^\]\n]+\]\([^)\n]+\)|`[^`\n]+`|\*\*[^*\n]+\*\*|__[^_\n]+__|\*[^*\n]+\*)")
    result = []
    pos = 0
    for m in pattern.finditer(text):
        result.append(E(text[pos:m.start()]))
        item = m.group()
        if item.startswith("`"):
            result.append("<code>" + E(item[1:-1]) + "</code>")
        elif item.startswith("!["):
            mm = re.match(r"!\[([^]]+)\]\((.+)\)$", item)
            assert mm
            result.append(diagram_html(root, source, *mm.groups()))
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
    used_ids: set[str] = set()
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
            out.append(f'<div class="code-block" data-lang="{E(lang)}"><div class="code-label">{E(lang)}</div><pre><code>{E(chr(10).join(code))}</code></pre></div>')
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
            chosen = slug + (f"-{n}" if n else "")
            while chosen in used_ids:
                n += 1
                chosen = slug + f"-{n}"
            ids[slug] = n+1
            used_ids.add(chosen)
            out.append(f'<h{level} id="{E(chosen)}">{inl(heading)}</h{level}>')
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

def build_glossary(root: Path) -> list[dict]:
    """Use only the curated definitions in the repository; no generated guesses."""
    path = root / "GLOSSARY.md"
    if not path.is_file():
        return []
    entries, seen = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        parts = [x.strip() for x in line.strip("|").split("|")]
        if len(parts) != 4 or parts[0].lower() in {"термин", "english"} or set(parts[0]) <= {"-", ":"}:
            continue
        term, pronunciation, meaning, example = parts
        key = term.casefold()
        if not term or not meaning or key in seen:
            continue
        seen.add(key)
        entries.append({"term": term, "pronunciation": pronunciation, "meaning": meaning, "example": example})
    return entries

def glossary_matchers(entries: list[dict]) -> list[tuple[int, re.Pattern]]:
    # Match exact terms and explicitly slash-separated aliases. Do not match
    # substring "int" inside "print" or invent synonyms; prefer the longest
    # overlapping phrase (e.g. "CUDA Graph" rather than bare CUDA).
    result = []
    for i, entry in enumerate(entries):
        aliases = [entry["term"]]
        if " / " in entry["term"]:
            aliases.extend(entry["term"].split(" / "))
        for alias in aliases:
            alias = alias.strip()
            if len(alias) < 2:
                continue
            value = re.escape(alias).replace(r"\ ", r"\s+")
            plural = r"(?:s|es)?" if alias.isalpha() and alias.isascii() and len(alias) > 3 and not alias.isupper() and not alias.lower().endswith("s") else ""
            result.append((i, re.compile(r"(?<![\w])"+value+plural+r"(?![\w])", re.I)))
    return result

def lesson_glossary(text: str, matchers: list[tuple[int, re.Pattern]]) -> list[int]:
    hits = []
    for i, pattern in matchers:
        match = pattern.search(text)
        if match:
            hits.append((match.start(), -(match.end()-match.start()), i))
    hits.sort()
    result = []
    matched_spans = []
    for pos, neg_len, i in hits:
        end = pos - neg_len
        if any(pos < stop and end > start for start, stop in matched_spans):
            continue
        if i not in result:
            result.append(i)
            matched_spans.append((pos, end))
    return result[:18]

def heading_index(rendered: str) -> list[dict]:
    """Collect actual generated IDs, not inferred slugs from raw Markdown."""
    class Reader(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.rows = []
            self.current = None
        def handle_starttag(self, tag, attrs):
            if tag in {"h2","h3","h4","h5","h6"} and dict(attrs).get("id"):
                self.current={"level":int(tag[1]),"id":dict(attrs)["id"],"title":""}
        def handle_data(self,data):
            if self.current is not None:self.current["title"]+=data
        def handle_endtag(self,tag):
            if self.current is not None and tag==f"h{self.current['level']}":
                self.current["title"]=self.current["title"].strip()
                if self.current["title"]:self.rows.append(self.current)
                self.current=None
    reader=Reader()
    reader.feed(rendered)
    return reader.rows


def build_curriculum(root: Path, glossary: list[dict] | None = None) -> list[dict]:
    """Curated independent phone lessons; stable IDs preserve learning progress."""
    manifest = root / "site" / "curriculum.json"
    if not manifest.is_file():
        return []
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    matchers = glossary_matchers(glossary if glossary is not None else build_glossary(root))
    seen_ids, seen_sections = set(), set()
    modules = {}
    finished_modules = set()
    previous_module = None
    content = {}
    output = []
    for number, item in enumerate(raw, 1):
        for key in ("id", "module", "moduleTitle", "title", "source", "heading", "check", "answer"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"Invalid curriculum lesson {number}: missing {key}")
        if not re.fullmatch(r"[a-z0-9-]+", item["id"]) or item["id"] in seen_ids:
            raise ValueError(f"Duplicate or invalid lesson id: {item['id']}")
        seen_ids.add(item["id"])
        module = item["module"]
        if module != previous_module:
            if module in finished_modules:
                raise ValueError("Curriculum modules must be contiguous")
            if previous_module is not None:
                finished_modules.add(previous_module)
            previous_module = module
        if module in modules and modules[module] != item["moduleTitle"]:
            raise ValueError("Module title mismatch")
        modules[module] = item["moduleTitle"]
        source = (root / item["source"]).resolve()
        if not source.is_relative_to(root.resolve()) or source.suffix != ".md" or not source.is_file():
            raise ValueError("Invalid curriculum source")
        section_key = (str(source), item["heading"])
        if section_key in seen_sections:
            raise ValueError(f"Duplicate curriculum source section: {section_key}")
        seen_sections.add(section_key)
        if source not in content:
            parts = re.split(r"(?m)^## ([^\n]+)\n", source.read_text(encoding="utf-8"))
            content[source] = dict(zip(parts[1::2], parts[2::2]))
        body = content[source].get(item["heading"])
        if body is None or len(body.split()) < 45:
            raise ValueError(f"Absent or excessively short lesson: {item['title']}")
        # Link to the long-form reference; code links inside the source body
        # are resolved by the existing safe, repository-relative Markdown renderer.
        reference = f"\n\n[Полный материал и соседние примеры]({source.name})\n"
        rendered=md_html(body + reference,root,source)
        output.append({
            "id": item["id"], "module": module, "moduleTitle": item["moduleTitle"],
            "title": item["title"], "number": number, "html": rendered,
            "headings": heading_index(rendered),
            "text": body, "check": item["check"], "answer": item["answer"],
            "source": item["source"],
            "terms": lesson_glossary(item["title"]+"\n"+body, matchers),
        })
    return output

def add_learning_context(root: Path, curriculum: list[dict], glossary: list[dict]) -> tuple[int,int]:
    """Curated motivation, history and computational tradeoffs, never invented filler.
    Validate IDs and every field so an author can extend the ordered audit safely.
    """
    path=root / "site" / "learning_context.json"
    if not path.is_file():
        return 0,0
    data=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data,dict) or set(data)!={"lessons","terms"}:
        raise ValueError("Invalid learning context manifest")
    keys={"problem","history","example","application","optimization","limit"}
    for kind,items,id_field,required in (("lessons",curriculum,"id",keys|{"before"}),("terms",glossary,"term",keys)):
        context=data[kind]
        if not isinstance(context,dict):
            raise ValueError(f"Invalid learning context group: {kind}")
        lookup={item[id_field]:item for item in items}
        for ident,record in context.items():
            if ident not in lookup or not isinstance(record,dict) or set(record)!=required:
                raise ValueError(f"Unknown or incomplete learning context: {kind}/{ident}")
            if any(not isinstance(value,str) or not value.strip() or len(value)>1200 for value in record.values()):
                raise ValueError(f"Invalid learning context text: {kind}/{ident}")
            lookup[ident]["context"]=record
    return len(data["lessons"]),len(data["terms"])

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
            if name == "NEURAL_NETWORKS_FROM_ZERO.md":
                parts = re.split(r"(?m)^(## \d+\. [^\n]+)\n", txt)
                if len(parts) != 41:
                    raise ValueError("Neural networks curriculum needs 20 ordered chapters")
                docs.append({"id": name, "title": label, "html": md_html(parts[0], root, p), "text": parts[0]})
                for idx in range(1, len(parts), 2):
                    number = (idx + 1) // 2
                    title = parts[idx][3:]
                    body = parts[idx+1]
                    docs.append({"id": f"{name}/chapter/{number:02}", "title": title, "html": md_html(body, root, p), "text": body, "chapter": number, "track": name})
            else:
                docs.append({"id": name, "title": label, "html": md_html(txt, root, p), "text": txt})
    out.mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "style.css", "app.js", "editor.js", "playground.js", "terms.js", "visuals.js", "icon.svg"):
        shutil.copy2(Path(__file__).parent / name, out / name)
    diagram_count = copy_diagrams(root, out)
    glossary = build_glossary(root)
    curriculum = build_curriculum(root, glossary)
    covered, terms_covered = add_learning_context(root, curriculum, glossary)
    data = {"lessons": lessons, "docs": docs, "curriculum": curriculum, "glossary": glossary,
            "contextCoverage":{"lessons":covered,"totalLessons":len(curriculum),"terms":terms_covered,"totalTerms":len(glossary)}}
    # External JavaScript data, not interpolated into an HTML script tag.
    (out / "data.js").write_text("window.COURSE=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    # Pages and embedded previews may cache files by URL. Give each static
    # dependency its exact content revision; new HTML never loads old data.js.
    index = (Path(__file__).parent / "index.html").read_text(encoding="utf-8").replace("https://github.com/" + ORIGINAL_REPOSITORY, "https://github.com/" + REPOSITORY)
    for name in ("data.js", "editor.js", "playground.js", "terms.js", "app.js", "style.css", "visuals.js", "icon.svg"):
        stamp = hashlib.sha256((out / name).read_bytes()).hexdigest()[:16]
        old = f'"./{name}"'
        if old not in index:
            raise ValueError(f"Static dependency not found: {name}")
        index = index.replace(old, f'"./{name}?v={stamp}"')
    (out / "index.html").write_text(index, encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Motivation and optimization context: {covered}/{len(curriculum)} lessons, {terms_covered}/{len(glossary)} terms (curated, no synthetic placeholders)")
    print(f"Built {len(data['curriculum'])} independent lessons · {len(lessons)} reference modules · {sum(len(l['sections']) for l in lessons)} sections · {sum(len(l['code']) for l in lessons)} code files · {sum(len(l['quiz']) for l in lessons)} quiz questions · {diagram_count} diagrams → {out}")
if __name__ == "__main__":
    main()
