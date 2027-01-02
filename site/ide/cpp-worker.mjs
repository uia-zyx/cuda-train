import {WASI, File, OpenFile, ConsoleStdout, PreopenDirectory} from '@bjorn3/browser_wasi_shim';
const emit=(type,value)=>postMessage({type,value});
let written=0;
function textOutput(s){s=String(s);if(written>=100000)return;const part=s.slice(0,100000-written);written+=part.length;emit('output',part);if(written>=100000)emit('output','\n[Вывод ограничен 100 000 символами]\n');}
self.onmessage=async({data})=>{
  if(data?.type!=='run')return;
  try{
    emit('phase','Загрузка Clang и стандартной библиотеки C++… первый запуск ≈ 90 МБ');
    const {compile}=await import('./vendor/cpp/index.js');
    emit('phase','Компиляция и компоновка C++20 → WebAssembly…');
    const {module,compileOutput}=await compile({source:data.code,fileName:'main.cpp',flags:['-std=c++20','-O0','-fno-exceptions','-Wall','-Wextra']});
    if(compileOutput)textOutput(compileOutput+'\n');
    if(!module){emit('done',{ok:false,message:'Компиляция не удалась. Проверьте сообщения Clang выше.'});return;}
    emit('phase','Выполнение WebAssembly (CPU)…');
    const dec=new TextDecoder();const stream=new ConsoleStdout(bytes=>textOutput(dec.decode(bytes,{stream:true})));
    const wasi=new WASI(['main'],[],[new OpenFile(new File(new TextEncoder().encode(data.stdin||''),{readonly:true})),stream,stream,new PreopenDirectory('.',new Map())]);
    const instance=await WebAssembly.instantiate(module,{wasi_snapshot_preview1:wasi.wasiImport});
    const result=wasi.start(instance);textOutput(dec.decode());
    emit('done',{ok:result===0,message:'Код завершения: '+result+(result===0?' (успешно)':'')});
  }catch(e){emit('done',{ok:false,message:String(e?.message||e)});}
};
