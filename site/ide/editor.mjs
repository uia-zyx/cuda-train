import {basicSetup,EditorView} from 'codemirror';
import {EditorState,Compartment} from '@codemirror/state';
import {keymap} from '@codemirror/view';
import {python} from '@codemirror/lang-python';
import {cpp} from '@codemirror/lang-cpp';
import {autocompletion,completeFromList,startCompletion} from '@codemirror/autocomplete';
import {oneDark} from '@codemirror/theme-one-dark';
const words=s=>s.split(/\s+/).filter(Boolean).map(label=>({label,type:'keyword'}));
const cppWords=words('alignas auto bool break case char class const constexpr continue double else enum explicit extern false float for if inline int long namespace new nullptr private protected public return short signed sizeof static struct switch template true typedef typename unsigned using virtual void while std string vector array cout cin cerr endl size_t uint32_t int64_t printf scanf malloc free std::cout std::cin std::endl std::vector std::string std::array std::sort std::min std::max std::accumulate std::chrono std::move std::unique_ptr std::make_unique std::sqrt std::exp std::log2 std::isfinite #include');
const cudaWords=words('__global__ __device__ __host__ __shared__ __constant__ __managed__ threadIdx blockIdx blockDim gridDim warpSize __syncthreads __syncwarp __shfl_sync __shfl_down_sync atomicAdd cudaMalloc cudaFree cudaMemcpy cudaMemcpyAsync cudaMemcpyHostToDevice cudaMemcpyDeviceToHost cudaDeviceSynchronize cudaGetLastError cudaGetErrorString cudaStreamCreate cudaEventRecord cudaError_t cudaSuccess dim3');
const pythonWords=words('math.isclose math.sqrt math.log2 math.log math.ceil math.floor math.exp math.pi math.sin math.cos math.isfinite np.array np.arange np.zeros np.ones np.dot np.matmul np.sum np.mean np.std np.exp np.log np.reshape np.float32 plt.plot plt.scatter plt.xlabel plt.ylabel plt.show plt.savefig torch.tensor torch.nn torch.optim');
function custom(lang){return context=>{
  const word=context.matchBefore(/(?:[\w]+(?:(?:::|\.)[\w]*)*|#[\w]*)/);if(!word||(!context.explicit&&word.from===word.to))return null;
  const text=context.state.doc.toString();const options=lang==='python'?pythonWords:[...cppWords,...(lang==='cuda'?cudaWords:[])];
  const local=[...new Set(text.match(/[A-Za-z_][A-Za-z_0-9]{2,}/g)||[])].slice(0,400).map(label=>({label,type:'variable'}));
  return {from:word.from,options:[...new Map([...options,...local].map(x=>[x.label,x])).values()],validFor:/^[\w:#.]*$/};
}}
const theme=new Compartment();
const base=EditorView.theme({'&':{fontSize:'14px',minWidth:'0'},'.cm-scroller':{overflow:'auto',fontFamily:'ui-monospace,SFMono-Regular,Consolas,monospace',maxHeight:'48vh'},'.cm-content':{minHeight:'160px',padding:'8px 0'},'.cm-tooltip-autocomplete':{maxWidth:'min(85vw, 420px)'},'.cm-tooltip-autocomplete > ul':{maxHeight:'35vh'},'.cm-gutters':{minWidth:'32px'}});
export function createEditor(parent,source,lang,onChange,onRun){
  const language=lang==='python'?python():cpp();
  const extra=language.language.data.of({autocomplete:custom(lang)});
  const state=EditorState.create({doc:source,extensions:[basicSetup,language,extra,base,theme.of(document.documentElement.dataset.theme==='dark'?oneDark:[]),autocompletion({activateOnTyping:true,maxRenderedOptions:12}),EditorView.updateListener.of(u=>{if(u.docChanged)onChange?.(u.state.doc.toString())}),keymap.of([{key:'Mod-Enter',run:()=>{onRun?.();return true;}},{key:'Ctrl-Space',run:startCompletion}]),EditorView.contentAttributes.of({'aria-label':'Редактируемый исходный код','spellcheck':'false','autocorrect':'off','autocapitalize':'off'})]});
  const view=new EditorView({state,parent});
  return {getValue:()=>view.state.doc.toString(),setValue:value=>view.dispatch({changes:{from:0,to:view.state.doc.length,insert:value}}),focus:()=>view.focus(),complete:()=>{view.focus();startCompletion(view)},destroy:()=>view.destroy()};
}
