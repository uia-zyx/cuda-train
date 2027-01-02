/* Dependency-free, read-only editor for repository source files. */
(() => {
  "use strict";
  const set = s => new Set(s.split(/\s+/).filter(Boolean));
  const CPP_KEYWORDS = set("alignas alignof asm auto break case catch class concept const consteval constexpr constinit const_cast continue co_await co_return co_yield decltype default delete do dynamic_cast else enum explicit export extern false for friend goto if inline mutable namespace new noexcept nullptr operator private protected public register reinterpret_cast requires return sizeof static static_assert static_cast struct switch template this thread_local throw true try typedef typeid typename union using virtual volatile while");
  const CPP_TYPES = set("bool char char8_t char16_t char32_t double float int long short signed unsigned void wchar_t size_t int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t dim3 half __half __half2 cudaStream_t cudaEvent_t cudaError_t cudaGraph_t cudaGraphExec_t cudaDeviceProp");
  const CUDA_WORDS = set("__global__ __device__ __host__ __shared__ __constant__ __managed__ __restrict__ __forceinline__ __noinline__ __launch_bounds__ threadIdx blockIdx blockDim gridDim warpSize __syncthreads __syncwarp __shfl_sync __shfl_down_sync atomicAdd atomicMax atomicMin atomicCAS");
  const PY_KEYWORDS = set("False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case");
  const PY_BUILTIN = set("abs all any bool bytes callable chr dict enumerate filter float format frozenset getattr hasattr hex input int isinstance len list map max min next object open ord print range repr reversed round set sorted str sum super tuple type zip Exception ValueError RuntimeError AssertionError");
  const SH_KEYWORDS = set("if then else elif fi for in do done while until case esac function select return break continue export source shift local readonly set unset sudo cd echo printf python python3 nvcc gcc g++ make cmake git docker");
  const esc = s => String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  function languageFor(raw) {
    const s = String(raw||"").toLowerCase().trim().split(/\s+/)[0];
    if (/^(cuda|cu|cuh)$/.test(s)||/\.(cu|cuh)$/.test(s)) return "cuda";
    if (/^(c\+\+|cpp|cxx|cc|c|h|hpp)$/.test(s)||/\.(cpp|cxx|cc|c|h|hpp)$/.test(s)) return "cpp";
    if (/^(py|python|python3)$/.test(s)||/\.py$/.test(s)) return "python";
    if (/^(bash|sh|shell|zsh|console|terminal)$/.test(s)||/\.(sh|bash)$/.test(s)) return "bash";
    if (s==="makefile"||s==="make"||/\.mk$/.test(s)) return "makefile";
    if (s==="json"||/\.json$/.test(s)) return "json";
    if (/^(yaml|yml)$/.test(s)||/\.ya?ml$/.test(s)) return "yaml";
    return "text";
  }
  const labels = {cpp:"C++",cuda:"CUDA/C++",python:"Python",bash:"Bash",makefile:"Makefile",json:"JSON",yaml:"YAML",text:"Текст"};
  function lex(source, lang) {
    const out=[];
    const emit=(kind,a,b)=>{if(b>a)out.push({kind,text:source.slice(a,b),start:a})};
    let i=0;
    const cfamily=lang==="cpp"||lang==="cuda", py=lang==="python", shell=lang==="bash"||lang==="makefile", yaml=lang==="yaml";
    const word=/[A-Za-z_][A-Za-z0-9_]*/y;
    const number=/(?:0[xX][\da-fA-F]+|0[bB][01]+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:[uUlLfF]+)?/y;
    const whitespace=/[^\S\n]+/y;
    function consumeQuoted(start, q, triple=false) {
      let j=start+q.length;
      while(j<source.length){
        if(source[j]==="\\"){j=Math.min(source.length,j+2);continue}
        if(source.startsWith(q,j))return j+q.length;
        if(!triple&&!shell&&source[j]==="\n")return j;
        j++;
      }
      return j;
    }
    function beforeOnLine(pos) { const a=source.lastIndexOf("\n",pos-1)+1; return /^\s*$/.test(source.slice(a,pos)); }
    if(lang==="text")return source.length?[{kind:"plain",text:source,start:0}]:[];
    while(i<source.length){
      const ch=source[i],next=source[i+1];
      if(cfamily&&ch==="/"&&next==="/"){const e=source.indexOf("\n",i+2);const end=e<0?source.length:e;emit("comment",i,end);i=end;continue}
      if(cfamily&&ch==="/"&&next==="*"){const e=source.indexOf("*/",i+2);const end=e<0?source.length:e+2;emit("comment",i,end);i=end;continue}
      if(ch==="#"&&(py||shell||cfamily&&beforeOnLine(i)||yaml&&(i===0||/\s/.test(source[i-1])))){
        const e=source.indexOf("\n",i+1),end=e<0?source.length:e;
        emit(cfamily?"meta":"comment",i,end);i=end;continue;
      }
      if(cfamily&&source.startsWith('R"',i)){
        const m=/^R"([^\s()\\]{0,16})\(/.exec(source.slice(i,i+20));
        if(m){const tail=")"+m[1]+'"',end0=source.indexOf(tail,i+m[0].length),end=end0<0?source.length:end0+tail.length;emit("string",i,end);i=end;continue}
      }
      if(py){
        const m=/^(?:[rRbBuUfF]{1,2})?(?:"""|'''|"|')/.exec(source.slice(i,i+5));
        if(m&&((ch==='"'||ch==="'")||!/[A-Za-z0-9_]/.test(source[i-1]||""))){
          const q=m[0].endsWith('"""')?'"""':m[0].endsWith("'''")?"'''":m[0].slice(-1),offset=i+m[0].length-q.length;
          const end=consumeQuoted(offset,q,q.length===3);
          emit("string",i,end);i=end;continue;
        }
      }
      if(ch==='"'||ch==="'"||shell&&ch==="`"){
        const end=consumeQuoted(i,ch);
        const kind=(lang==="json"||yaml)&&/^[^\S\n]*:/.test(source.slice(end,end+64))?"property":"string";
        emit(kind,i,end);i=end;continue;
      }
      if(shell&&ch==="$"){
        const m=/^\$(?:\([^\n)]*\)|\{[^\n}]*\}|[A-Za-z_][A-Za-z0-9_]*|[?@<*#0-9$])/.exec(source.slice(i));
        if(m){emit("builtin",i,i+m[0].length);i+=m[0].length;continue}
      }
      // Lightweight YAML highlighting, not a YAML parser. Map keys include resource names
      // such as nvidia.com/gpu; scalar values and all whitespace remain byte-for-byte intact.
      if(yaml){
        const m=/^[A-Za-z_][A-Za-z0-9_./-]*(?=[ \t]*:(?:[ \t]|\n|$))/.exec(source.slice(i));
        if(m){emit("property",i,i+m[0].length);i+=m[0].length;continue}
      }
      number.lastIndex=i;
      const n=number.exec(source);
      if(n&&(!/[A-Za-z0-9_]/.test(source[i-1]||""))){emit("number",i,number.lastIndex);i=number.lastIndex;continue}
      word.lastIndex=i; const id=word.exec(source);
      if(id){
        const w=id[0];let kind="plain";
        if(cfamily){
          if(CUDA_WORDS.has(w))kind="builtin";
          else if(CPP_TYPES.has(w))kind="type";
          else if(CPP_KEYWORDS.has(w))kind="keyword";
          else if(/^cuda[A-Z]/.test(w)||/^cublas[A-Z]/.test(w))kind="builtin";
          else if(/^\s*\(/.test(source.slice(word.lastIndex,word.lastIndex+40)))kind="function";
        }else if(py){
          if(PY_KEYWORDS.has(w))kind="keyword";
          else if(PY_BUILTIN.has(w))kind="builtin";
          else if(/^\s*\(/.test(source.slice(word.lastIndex,word.lastIndex+40)))kind="function";
        }else if(shell){
          if(SH_KEYWORDS.has(w))kind="keyword";
          else if(lang==="makefile"&&/^\s*[:=]/.test(source.slice(word.lastIndex,word.lastIndex+32)))kind="property";
        }else if((lang==="json"||yaml)&&/^(true|false|null)$/i.test(w))kind="keyword";
        emit(kind,i,word.lastIndex);i=word.lastIndex;continue;
      }
      whitespace.lastIndex=i;const sp=whitespace.exec(source);
      if(sp){emit("plain",i,whitespace.lastIndex);i=whitespace.lastIndex;continue}
      emit(/[+\-*\/%=<>!&|^~?:.,;()\[\]{}]/.test(ch)?"operator":"plain",i,i+1);i++;
    }
    return out;
  }
  function lineTokens(source,tokens) {
    const lines=[[]];let line=0;
    for(const t of tokens){
      const parts=t.text.split("\n");let at=t.start;
      parts.forEach((text,j)=>{
        if(j){line++;lines.push([])}
        if(text)lines[line].push({kind:t.kind,text,start:at});
        at+=text.length+1;
      });
    }
    return lines;
  }
  const lower = s => String(s).toLowerCase();
  function findMatches(source, query) {
    const needle=lower(query),hay=lower(source),matches=[];
    if(!needle||needle.includes("\n"))return matches;
    let pos=0;
    while(matches.length<2000&&(pos=hay.indexOf(needle,pos))>=0){
      matches.push({start:pos,end:pos+needle.length});pos+=Math.max(1,needle.length);
    }
    return matches;
  }
  let counter=0;
  function paintToken(t,matches,current) {
    let html="",pos=0;
    // Search range is projected into the token, even when a match spans several tokens.
    for(let i=0;i<matches.length;i++){
      const m=matches[i];
      if(m.end<=t.start)continue;
      if(m.start>=t.start+t.text.length)break;
      const a=Math.max(0,m.start-t.start),b=Math.min(t.text.length,m.end-t.start);
      html+=esc(t.text.slice(pos,a))+'<mark class="code-hit'+(i===current?' active-hit':'')+'" data-hit="'+i+'">'+esc(t.text.slice(a,b))+'</mark>';
      pos=b;
    }
    html+=esc(t.text.slice(pos));
    return t.kind==="plain"?html:'<span class="tok-'+t.kind+'">'+html+'</span>';
  }
  function enhance(container, globalQuery, copy) {
    container.querySelectorAll(".code-block").forEach(block=>{
      if(block.classList.contains("code-editor"))return;
      const pre=block.querySelector("pre"), code=pre?.querySelector("code"), label=block.querySelector(".code-label");
      if(!code||!label)return;
      const raw=code.textContent, name=label.textContent.trim(), lang=languageFor(block.dataset.lang||name);
      const lines=lineTokens(raw,lex(raw,lang));
      // Empty text and trailing newline remain exact when copying.
      block.classList.add("code-editor");
      block.dataset.language=lang;
      pre.tabIndex=0;
      pre.setAttribute("role","region");
      pre.setAttribute("aria-label","Исходный код · "+labels[lang]+", "+lines.length+" строк; можно прокручивать");
      const id="editor-find-"+(++counter);
      label.innerHTML='<span class="editor-info"><i aria-hidden="true"></i><strong>'+esc(name==="text"?"Пример":name||labels[lang])+'</strong><span class="editor-meta">'+esc(labels[lang])+' · '+lines.length+' стр.</span></span><span class="editor-actions"><button type="button" class="editor-find-toggle" aria-expanded="false" aria-controls="'+id+'" title="Найти в исходном коде">⌕ <span>Найти</span></button><button type="button" class="editor-wrap-toggle" aria-pressed="false" title="Перенос длинных строк">↵ <span>Перенос</span></button><button type="button" class="editor-copy" aria-label="Копировать исходный код без номеров строк">⧉ <span>Копировать</span></button></span>';
      window.CudaPlayground?.attach(block,raw,lang,label);
      const find=document.createElement("div");find.id=id;find.className="editor-findbar";find.hidden=true;
      find.innerHTML='<label class="sr-only" for="'+id+'-input">Поиск в коде</label><input id="'+id+'-input" type="search" placeholder="Найти в коде…" autocomplete="off"><span class="editor-match-status" role="status" aria-live="polite"></span><button type="button" class="editor-find-prev" aria-label="Предыдущий результат" title="Предыдущий результат">↑</button><button type="button" class="editor-find-next" aria-label="Следующий результат" title="Следующий результат">↓</button>';
      label.after(find);
      const query=find.querySelector("input"), status=find.querySelector(".editor-match-status"), toggle=label.querySelector(".editor-find-toggle"), prev=find.querySelector(".editor-find-prev"), next=find.querySelector(".editor-find-next");
      let hits=[],current=0;
      function draw(scroll=false){
        code.innerHTML=lines.map((ts,i)=>'<span class="code-line" data-ln="'+(i+1)+'"><span class="line-no" data-ln="'+(i+1)+'" aria-hidden="true"></span><span class="code-cell">'+ts.map(t=>paintToken(t,hits,current)).join("")+'</span></span>').join("\n");
        window.CudaTerms?.decorateCode(code);
        status.textContent=query.value?(hits.length?(current+1)+" / "+hits.length:"0 совпадений"):"Введите текст";
        prev.disabled=next.disabled=!hits.length;
        pre.style.setProperty("--gutter",Math.max(3,String(lines.length).length+2)+"ch");
        if(scroll&&hits.length){
          const hit=code.querySelector(".active-hit");
          if(hit){
            const r=hit.getBoundingClientRect(),p=pre.getBoundingClientRect();
            const top=pre.scrollTop+r.top-p.top-Math.max(16,pre.clientHeight/3);
            const left=pre.scrollLeft+r.left-p.left-Math.min(100,pre.clientWidth/3);
            pre.scrollTo({top:Math.max(0,top),left:Math.max(0,left),behavior:"instant"});
          }
        }
      }
      function findText(scroll){hits=findMatches(raw,query.value);current=0;draw(scroll)}
      toggle.addEventListener("click",()=>{
        const open=find.hidden;find.hidden=!open;toggle.setAttribute("aria-expanded",String(open));if(open)query.focus();
      });
      const wrap=label.querySelector(".editor-wrap-toggle");
      wrap.addEventListener("click",()=>{const on=block.classList.toggle("editor-wrap");wrap.setAttribute("aria-pressed",String(on));if(on)pre.scrollLeft=0;});
      label.querySelector(".editor-copy").addEventListener("click",()=>copy(raw));
      query.addEventListener("input",()=>findText(true));
      function step(inc){if(hits.length){current=(current+inc+hits.length)%hits.length;draw(true)}}
      prev.addEventListener("click",()=>step(-1));next.addEventListener("click",()=>step(1));
      query.addEventListener("keydown",e=>{if(e.key==="Enter"){e.preventDefault();step(e.shiftKey?-1:1)}else if(e.key==="Escape"){find.hidden=true;toggle.setAttribute("aria-expanded","false");toggle.focus()}});
      const global=String(globalQuery||"").trim();
      const seed=[global,...global.split(/\s+/)].find(x=>x&&lower(raw).includes(lower(x)));
      if(seed){query.value=seed;find.hidden=false;toggle.setAttribute("aria-expanded","true");findText(false)}else draw();
    });
  }
  function highlightText(container,query) {
    const terms=String(query||"").trim().split(/\s+/).filter(t=>t.length>=2).sort((a,b)=>b.length-a.length);
    if(!terms.length)return;
    const regex=new RegExp(terms.map(t=>t.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")).join("|"),"giu");
    const walker=document.createTreeWalker(container,NodeFilter.SHOW_TEXT,{
      acceptNode(node){
        const parent=node.parentElement;
        if(!parent||parent.closest(".code-block,script,style,mark,button,input,select,textarea"))return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      }
    });
    let node;const nodes=[];while((node=walker.nextNode()))nodes.push(node);
    for(const text of nodes){
      const raw=text.nodeValue; regex.lastIndex=0;const matches=[...raw.matchAll(regex)];if(!matches.length)continue;
      const frag=document.createDocumentFragment();let start=0;
      for(const m of matches){frag.appendChild(document.createTextNode(raw.slice(start,m.index)));const mark=document.createElement("mark");mark.className="search-hit";mark.textContent=m[0];frag.appendChild(mark);start=m.index+m[0].length;}
      frag.appendChild(document.createTextNode(raw.slice(start)));text.replaceWith(frag);
    }
  }
  window.CudaEditor=Object.freeze({enhance,highlightText,languageFor,lex,findMatches});
})();
