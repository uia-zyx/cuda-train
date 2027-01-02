// Build only the optional playground. The course itself remains usable without it.
import {build} from 'esbuild';
import {mkdir,copyFile,readdir,readFile,writeFile} from 'node:fs/promises';
import {resolve,dirname,join} from 'node:path';
import {fileURLToPath} from 'node:url';
const root=dirname(fileURLToPath(import.meta.url));
const out=resolve(process.argv[2]||join(root,'../dist/ide'));
const modules=join(root,'node_modules');
await mkdir(out,{recursive:true});
await build({entryPoints:[join(root,'editor.mjs'),join(root,'cpp-worker.mjs')],outdir:out,bundle:true,format:'esm',target:'es2022',minify:true,external:['./vendor/cpp/index.js'],legalComments:'eof'});
async function copyFiles(pkg,sub,files){
  const dest=join(out,'vendor',sub);await mkdir(dest,{recursive:true});
  for(const name of files)await copyFile(join(modules,pkg,name),join(dest,name.split('/').pop()));
}
await copyFiles('browsercc','cpp',['dist/index.js','dist/clang.js','dist/clang.wasm','dist/lld.js','dist/lld.wasm','dist/sysroot.tar','LICENSE']);
await copyFiles('pyodide','python',['pyodide.js','pyodide.asm.js','pyodide.asm.wasm','python_stdlib.zip','pyodide-lock.json']);
await copyFile(join(root,'python-worker.js'),join(out,'python-worker.js'));
// Include licenses from installed dependencies, as well as curated upstream notices.
const noticeDir=join(out,'licenses');await mkdir(noticeDir,{recursive:true});
for(const pkg of ['codemirror','@codemirror/lang-python','@codemirror/lang-cpp','@codemirror/autocomplete','@codemirror/view','@codemirror/state','@codemirror/language','@codemirror/theme-one-dark','@bjorn3/browser_wasi_shim','@lezer/common','@lezer/cpp','@lezer/python','@lezer/lr','@lezer/highlight','@marijn/find-cluster-break','@codemirror/commands','@codemirror/search','@codemirror/lint','style-mod','w3c-keyname','crelt']){
  const path=join(modules,pkg);for(const file of await readdir(path).catch(()=>[]))if(/^license|^copying|^notice/i.test(file))await copyFile(join(path,file),join(noticeDir,pkg.replace(/[\/@]/g,'_')+'-'+file));
}
await copyFile(join(root,'THIRD_PARTY.md'),join(noticeDir,'THIRD_PARTY.md'));
for(const file of await readdir(join(root,'licenses')).catch(()=>[]))await copyFile(join(root,'licenses',file),join(noticeDir,file));
console.log('Playground built: optional editor, local Python and Clang/WASI workers.');
