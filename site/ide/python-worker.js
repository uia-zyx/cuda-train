/* Classic Web Worker: real CPython compiled to WebAssembly, not JS emulation. */
const emit=(type,value)=>postMessage({type,value});
let written=0,py;
function textOutput(s){s=String(s);if(written>=100000)return;const part=s.slice(0,100000-written);written+=part.length;emit('output',part);if(written>=100000)emit('output','\n[Вывод ограничен 100 000 символами]\n');}
self.onmessage=async({data})=>{
  if(data?.type!=='run')return;
  try{
    emit('phase','Загрузка Python…');
    importScripts('./vendor/python/pyodide.js');
    py=await loadPyodide({indexURL:new URL('./vendor/python/',self.location.href).href,stdout:s=>textOutput(s+'\n'),stderr:s=>textOutput(s+'\n'),jsglobals:{}});
    const input=String(data.stdin||'').replace(/\r\n/g,'\n').split('\n');if(input.at(-1)==='')input.pop();
    py.setStdin({stdin:()=>input.length?input.shift():undefined});
    // Python recognizes imports and downloads only missing compatible packages (e.g. NumPy).
    emit('phase','Проверка импортов и загрузка библиотек…');
    await py.loadPackagesFromImports(data.code,{messageCallback:s=>emit('phase',s),errorCallback:s=>textOutput(s+'\n')});
    const globals=py.toPy({__name__:'__main__'});
    try{
      // Matplotlib figures are rendered via a non-GUI Agg backend and returned as PNG.
      if(/\bmatplotlib\b/.test(data.code))await py.runPythonAsync('import matplotlib\nmatplotlib.use("Agg")');
      emit('phase','Выполнение Python…');
      const val=await py.runPythonAsync(data.code,{globals});
      if(val!==undefined&&val!==null){textOutput(String(val)+'\n');val?.destroy?.();}
      if(/\bmatplotlib\b/.test(data.code)){
        const images=await py.runPythonAsync('import matplotlib.pyplot as plt\nimport io, base64\n_figs=[]\nfor _n in plt.get_fignums()[:4]:\n    _b=io.BytesIO()\n    plt.figure(_n).savefig(_b, format="png", dpi=100)\n    if _b.tell() <= 4000000: _figs.append(base64.b64encode(_b.getvalue()).decode("ascii"))\n_figs');
        for(const img of images.toJs())emit('image',img);images.destroy();
      }
      emit('done',{ok:true,message:'Python завершён успешно.'});
    }finally{globals.destroy();}
  }catch(e){textOutput(String(e?.message||e));emit('done',{ok:false,message:'Ошибка Python. Проверьте вывод выше.'});}
};
