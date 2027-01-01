const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const path = require('node:path');
const ctx = {window: {}};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(__dirname, 'editor.js'), 'utf8'), ctx);
const editor = ctx.window.CudaEditor;
assert.equal(editor.languageFor('gpu-deploy.yaml'), 'yaml');
assert.equal(editor.languageFor('gpu-deploy.yml'), 'yaml');
assert.equal(editor.languageFor('yaml'), 'yaml');

const yaml = [
  'apiVersion: apps/v1',
  'kind: Deployment',
  '# example',
  'resources:',
  '  limits:',
  '    nvidia.com/gpu: 1',
  '  enabled: true',
  '  image: example.com/a#b',
  '  note: "literal # text"',
  '',
].join('\n');
const tokens = editor.lex(yaml, 'yaml');
assert.equal(tokens.map(x => x.text).join(''), yaml);
for (const key of ['apiVersion', 'kind', 'resources', 'limits', 'nvidia.com/gpu', 'enabled']) {
  assert(tokens.some(x => x.text === key && x.kind === 'property'), key);
}
assert(tokens.some(x => x.text === '# example' && x.kind === 'comment'));
assert(tokens.some(x => x.text === 'true' && x.kind === 'keyword'));
assert(!tokens.some(x => x.text === '#b' && x.kind === 'comment'));
assert(tokens.some(x => x.text === '"literal # text"' && x.kind === 'string'));

for (const [file, sample] of [
  ['test.cu', 'int n=3;\n__global__ void k() {}\n'],
  ['test.py', 'print("Привет") # comment\n'],
  ['test.json', '{"a": 1, "b": true}\n'],
  ['test.sh', 'echo "$HOME"\n'],
]) {
  const language = editor.languageFor(file);
  assert.equal(editor.lex(sample, language).map(x => x.text).join(''), sample);
}
console.log('YAML syntax and exact source text checks passed');
