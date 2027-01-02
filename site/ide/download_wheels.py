"""Mirror introductory scientific Python wheels with lockfile SHA-256 verification.
No code or files submitted by learners are uploaded; this runs at deployment.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, os, shutil, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parent
TARGET = ROOT.parent / 'dist' / 'ide' / 'vendor' / 'python'
CACHE = ROOT / '.wheel-cache'
LOCK = json.loads((TARGET / 'pyodide-lock.json').read_text())
PACKAGES = LOCK['packages']
selected = set()
def add(name):
    if name in selected:
        return
    selected.add(name)
    for dep in PACKAGES[name]['depends']:
        add(dep)
for name in ('numpy', 'matplotlib', 'scipy', 'sympy', 'pandas', 'pytest'):
    add(name)
CACHE.mkdir(exist_ok=True)
def valid(p, expected):
    if not p.is_file():
        return False
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() == expected
def fetch(name):
    rec = PACKAGES[name]
    filename = rec['file_name']; expected = rec['sha256']
    if Path(filename).name != filename or not filename.endswith(('.whl','.zip')):
        raise ValueError(f'Unexpected filename {filename}')
    if len(expected)!=64:
        raise ValueError('Missing package SHA')
    cached = CACHE / filename
    if not valid(cached, expected):
        temp = cached.with_suffix(cached.suffix+'.part')
        try:
            subprocess.run(['curl','--fail','--silent','--show-error','--location','--retry','2','--max-time','180','-o',str(temp),f'https://cdn.jsdelivr.net/pyodide/v{LOCK["info"]["version"]}/full/{filename}'],check=True)
            if not valid(temp, expected):
                raise RuntimeError(f'SHA-256 mismatch: {filename}')
            temp.replace(cached)
        finally:
            temp.unlink(missing_ok=True)
    shutil.copyfile(cached,TARGET/filename)
    print(f'{name}: verified {(TARGET/filename).stat().st_size} bytes',flush=True)
with ThreadPoolExecutor(max_workers=5) as pool:
    list(pool.map(fetch, sorted(selected)))
