/* Accessible inline terminology. Pure text; no source-code rewrites or network. */
(() => {
  "use strict";
  const terms = [];
  const aliases = new Map();
  const keyOf = s => String(s).trim().replace(/\s+/gu," ").toLocaleLowerCase("ru");
  const shortTechnical = new Set(["DP","TP","PP","EP","KV","SM","L1","L2","FP","IO","UI","AI","ML","VR"]);
  const mathShort = new Set(["ln","lg","exp","log","sqrt","isclose","log2","log10","math.log","math.log2","math.log10","math.exp","math.sqrt","math.isclose"]);
  const ambiguous = new Set(["c","n","o","x","y","a","b","i","j","k","t","p","s","r","in","on","or","if","as","to","is","at","by","up","do","id","of"]);
  const escapeRegex = s => s.replace(/[.*+?^${}()|[\]\\]/g,"\\$&").replace(/\s+/gu,"\\s+");
  function addAlias(raw,id,priority=0) {
    const label=String(raw).trim();
    const key=keyOf(label);
    if(!key||ambiguous.has(key)||label.length<2)return;
    const strict = label.length<=3 && /^[A-Z0-9]+$/.test(label);
    if(label.length===2&&!shortTechnical.has(label)&&!mathShort.has(key))return;
    if(label.length<=3&&!strict&&!/[\p{Script=Cyrillic}]/u.test(label)&&!["SoA","AoS"].includes(label)&&!mathShort.has(key))return;
    if(!aliases.has(key)||aliases.get(key).priority<priority)
      aliases.set(key,{id,label,strict,priority});
  }
  function addEntry(w,priority=2) {
    if(!w||typeof w.term!=="string"||!w.term.trim()||typeof w.meaning!=="string"||!w.meaning.trim())return;
    const id=terms.length;
    terms.push({term:w.term,pronunciation:String(w.pronunciation||""),meaning:w.meaning,example:String(w.example||""),context:w.context&&typeof w.context==="object"?w.context:null});
    addAlias(w.term,id,priority);
    for(const part of w.term.split(" / "))if(part!==w.term)addAlias(part,id,priority-1);
    // Only straightforward English plurals from curated single-word terms.
    for(const part of w.term.split(" / "))if(/^[A-Za-z]{4,}$/.test(part)&&!/[Ss]$/.test(part)&&part!==part.toUpperCase()){
      addAlias(part+"s",id,priority-2);
      if(/(?:ch|sh|x|z)$/i.test(part))addAlias(part+"es",id,priority-2);
    }
  }
  (window.COURSE?.glossary||[]).forEach(w=>addEntry(w));
  // These exact teaching expressions are deliberately distinct rather than a
  // generic Big-O fallback. Repository definitions take precedence.
  const essential=[
    {term:"O(1)",meaning:"Постоянная сложность: число основных операций не растёт с увеличением размера входа N.",example:"Обращение a[7] к элементу массива. Это оценка роста, а не обещание одной наносекунды.",forms:["O(1)","O (1)"]},
    {term:"O(log N)",meaning:"Логарифмическая сложность: за один шаг уменьшаем оставшуюся область, например вдвое.",example:"Двоичный поиск: 8 элементов — до нескольких сравнений (примерно log₂8=3), 1024 — примерно 10. Множители и границы зависят от реализации.",forms:["O(log N)","O(log n)","O(logN)","O(log n)","O(log₂ N)","O(log2 N)","O(log_2 N)"]},
    {term:"O(N)",meaning:"Линейная сложность: при увеличении входа вдвое объём основных операций растёт примерно вдвое.",example:"Проверить каждый из N элементов массива.",forms:["O(N)","O(n)"]},
    {term:"O(N log N)",meaning:"Сложность порядка N × log N: обрабатываем N элементов на каждом из логарифмического числа уровней.",example:"Типичный merge sort (сортировка слиянием).",forms:["O(N log N)","O(n log n)","O(N*log N)","O(n*log n)"]},
    {term:"O(N²)",meaning:"Квадратичная сложность: при увеличении входа вдвое объём работы растёт примерно в четыре раза.",example:"Перебор всех N×N пар элементов.",forms:["O(N²)","O(n²)","O(N^2)","O(n^2)"]},
    {term:"SoA",pronunciation:"эс-оу-эй",meaning:"Structure of Arrays — структура массивов: отдельный массив для каждого свойства объектов.",example:"x=[x1,x2], y=[y1,y2]. Соседние x лежат рядом; это удобно для совместных загрузок GPU.",forms:["SoA","Structure of Arrays"]},
    {term:"AoS",pronunciation:"эй-оу-эс",meaning:"Array of Structures — массив структур: все свойства одного объекта хранятся вместе.",example:"points=[{x:x1,y:y1},{x:x2,y:y2}]. Доступ к одному целому объекту удобен; чтение всех x имеет шаг.",forms:["AoS","Array of Structures"]},
    {term:"wall-clock",pronunciation:"уол-клок",meaning:"Реально прошедшее время от начала до конца задания для наблюдателя; включает ожидание и синхронизацию, если они находятся между отметками.",example:"12 мс вычисления и 8 мс ожидания без перекрытия дают 20 мс wall-clock, а не 12.",forms:["wall-clock","wall clock","wall-clock time"]},
    {term:"Cache / кэш / кеш",meaning:"Быстрое промежуточное хранилище недавно или часто используемых данных; повторное чтение может избежать более дорогой операции.",example:"Кеш-попадание возвращает сохранённые данные; промах может потребовать чтения RAM/VRAM или вычисления. Кеш важен не только для скорости, но и для актуальности.",forms:["cache","caches","кэш","кеш","кэша","кеша","кэше","кеше","кэшем","кешем","кэши","кеши"]},
    {term:"(flags & 4) != 0",meaning:"Проверка установленного бита №2 (нумерация с нуля). 4 = 0100₂, оператор & выполняет побитовое И. Сравнение != 0 проверяет, осталась ли хотя бы эта единица.",example:"flags=5 (0101₂): 0101 & 0100 = 0100, true. flags=2 (0010₂): 0010 & 0100 = 0000, false. Это не логическое &&.",forms:["(flags & 4) != 0","(flags&4)!=0","flags & 4","flags&4"]},
    {term:"Reduction tree / дерево редукции",meaning:"Схема объединения частичных результатов по парам, шаг за шагом сокращающая число элементов.",example:"[1,2,3,4] → [3,7] → [10]. Для 8 элементов 3 уровня, но всего 7 сложений.",forms:["reduction tree","дерево редукции"]},
  ];
  for(const item of essential){
    const same=aliases.get(keyOf(item.term))||item.forms.map(f=>aliases.get(keyOf(f))).find(Boolean);
    let id=same?.id;
    if(id===undefined){
      id=terms.length;
      terms.push({term:item.term,pronunciation:item.pronunciation||"",meaning:item.meaning,example:item.example});
    }
    for(const alias of item.forms)addAlias(alias,id,0);
  }
  // Alternate spellings for unambiguous English terms in the repo.
  for(const [alias,base] of [["lanes","Lane"],["warps","Warp"],["threads","Thread"],["кэш-линия","Cache line"],["кеш-линия","Cache line"]]){
    const target=aliases.get(keyOf(base));if(target)addAlias(alias,target.id,0);
  }
  if(!aliases.size)return;
  const matcher=new RegExp("(?<![\\p{L}\\p{N}_])(?:"+Array.from(aliases.values()).sort((a,b)=>b.label.length-a.label.length).map(x=>escapeRegex(x.label)).join("|")+")(?![\\p{L}\\p{N}_])","giu");
  function matches(text){
    const out=[];
    matcher.lastIndex=0;
    for(const m of text.matchAll(matcher)){
      const a=aliases.get(keyOf(m[0]));
      if(!a||(a.strict&&m[0]!==a.label))continue;
      out.push({id:a.id,start:m.index,end:m.index+m[0].length,label:m[0]});
    }
    return out;
  }
  function exact(text){
    const source=String(text),raw=source.trim(),a=aliases.get(keyOf(raw));
    const start=source.indexOf(raw);
    return a&&(!a.strict||raw===a.label)?{id:a.id,start,end:start+raw.length,label:raw}:null;
  }
  function uniqueIds(text){
    return [...new Set(matches(text).map(m=>m.id))];
  }
  const panel=document.createElement("section");
  panel.className="term-popover";
  panel.id="term-popover";
  panel.hidden=true;
  panel.setAttribute("role","dialog");
  panel.setAttribute("aria-modal","false");
  panel.setAttribute("aria-labelledby","term-popover-title");
  const head=document.createElement("header");
  const heading=document.createElement("h2");heading.id="term-popover-title";
  const dismiss=document.createElement("button");dismiss.type="button";dismiss.className="term-close";dismiss.textContent="×";dismiss.setAttribute("aria-label","Закрыть объяснение");
  head.append(heading,dismiss);
  const body=document.createElement("div");body.className="term-popover-body";
  panel.append(head,body);document.body.appendChild(panel);
  let trigger=null;
  function close(restore=true){
    if(panel.hidden)return;
    panel.hidden=true;
    const previous=trigger;trigger=null;
    previous?.setAttribute("aria-expanded","false");
    if(restore&&previous?.isConnected)previous.focus({preventScroll:true});
  }
  function position(){
    if(!trigger?.isConnected){close(false);return}
    if(matchMedia("(max-width:780px)").matches){panel.style.left="";panel.style.top="";return}
    const anchor=trigger.getBoundingClientRect();
    const gap=9,margin=10,header=document.querySelector(".topbar")?.getBoundingClientRect().bottom||0;
    const measured=panel.getBoundingClientRect();
    const left=Math.max(margin,Math.min(anchor.left,innerWidth-measured.width-margin));
    const below=anchor.bottom+gap,above=anchor.top-measured.height-gap;
    const top=below+measured.height<innerHeight-margin?below:above>header+margin?above:Math.max(header+margin,innerHeight-measured.height-margin);
    panel.style.left=left+"px";panel.style.top=top+"px";
  }
  function create(tag,className,text){
    const n=document.createElement(tag);if(className)n.className=className;
    if(text!==undefined)n.textContent=text;return n;
  }
  function definition(id,includeTitle=true){
    const item=terms[id];if(!item)return document.createDocumentFragment();
    const section=create("div","term-definition");
    if(includeTitle)section.append(create("h3","",item.term));
    if(item.pronunciation)section.append(create("p","term-reading","Как прочитать: "+item.pronunciation));
    if(item.context?.problem)section.append(create("p","term-context-problem","Зачем нужно: "+item.context.problem));
    section.append(create("p","term-meaning",item.meaning));
    if(item.example)section.append(create("p","term-example","Пример: "+item.example));
    if(item.context){
      const details=create("div","term-context-more");
      for(const [label,key] of [["История и задача","history"],["Простой пример","example"],["Применение","application"],["Вычисления и оптимизация","optimization"],["Ограничение","limit"]]){
        if(!item.context[key])continue;
        const line=create("p","term-context-line");line.append(create("strong","",label+": "),document.createTextNode(item.context[key]));details.append(line);
      }
      section.append(details);
    }
    return section;
  }
  function open(button,ids,title=null){
    if(trigger===button&&!panel.hidden){close();return}
    close(false);
    trigger=button;button.setAttribute("aria-expanded","true");
    heading.textContent=title||(terms[ids[0]]?.term||"Термины");
    body.replaceChildren(...ids.map(id=>definition(id,!!title)));
    if(ids.some(id=>/^(ln|lg|exp|isclose|sqrt|log₂|Вещественные|Иррациональное|Предел)\b/i.test(terms[id]?.term)||/^(Вещественные|Иррациональное|Предел)/.test(terms[id]?.term))){const math=create("a","term-full","Полное объяснение в математике ↗");math.href="#study/math-2c98c9cc5215";body.append(math);}
    if(ids.some(id=>/^(Quantization|Scale|Zero point|Exponent|Mantissa|Bias|Nibble|INT4|INT8|FP4|NVFP4|MXFP4|E2M1)\b/i.test(terms[id]?.term))){const quant=create("a","term-full","Полное объяснение квантования ↗");quant.href="#doc/QUANTIZATION.md";body.append(quant);}
    if(window.COURSE?.docs?.some(d=>d.id==="GLOSSARY.md")){
      const link=create("a","term-full","Полный словарь ↗");link.href="#doc/GLOSSARY.md";body.append(link);
    }
    panel.hidden=false;body.scrollTop=0;position();dismiss.focus({preventScroll:true});
  }
  dismiss.addEventListener("click",()=>close());
  document.addEventListener("keydown",event=>{
    if(event.key==="Escape"&&!panel.hidden){event.preventDefault();event.stopPropagation();close()}
  },true);
  document.addEventListener("pointerdown",event=>{
    if(!panel.hidden&&!panel.contains(event.target)&&!trigger?.contains(event.target))close(false);
  },true);
  window.addEventListener("resize",()=>{if(!panel.hidden)position()});
  window.addEventListener("scroll",()=>{if(!panel.hidden&&!matchMedia("(max-width:780px)").matches)position()},{passive:true});
  function control(label,ids,className,title){
    const button=create("button",className,label);button.type="button";
    button.setAttribute("aria-expanded","false");button.setAttribute("aria-haspopup","dialog");button.setAttribute("aria-controls","term-popover");
    button.setAttribute("aria-label",title||"Объяснить: "+label);
    button.addEventListener("click",event=>{event.stopPropagation();open(button,ids,title)});
    return button;
  }
  const forbidden="a,button,input,textarea,select,script,style,pre,.code-block,.diagram,.micro-terms,.term-hint,.term-popover,summary,mark";
  function visibleNode(node,root){
    const p=node.parentElement;
    if(!p||p.closest(forbidden)||!root.contains(p))return false;
    const details=p.closest("details:not([open])");
    return !details||!root.contains(details);
  }
  function textNodes(root){
    const walker=document.createTreeWalker(root,NodeFilter.SHOW_TEXT,{
      acceptNode(node){return visibleNode(node,root)&&node.nodeValue.trim()?NodeFilter.FILTER_ACCEPT:NodeFilter.FILTER_REJECT}
    });
    let n;const all=[];while((n=walker.nextNode()))all.push(n);return all;
  }
  function annotation(root,{hint=true}={}){
    if(root.dataset.termsEnhanced)return;
    root.dataset.termsEnhanced="1";
    const seen=new Set(),ids=new Set(),perBlock=new Map();
    const blocks=[...root.querySelectorAll("h1,h2,h3,h4,h5,h6")];
    let nextSection=0;
    const nodes=textNodes(root);
    for(const node of nodes){
      const p=node.parentElement;
      // New headings define reading blocks; a term appears at most once per
      // block, with no crowded run of dotted words in one sentence.
      while(nextSection<blocks.length){
        const h=blocks[nextSection];
        if(!h.contains(p)&&!(h.compareDocumentPosition(p)&Node.DOCUMENT_POSITION_FOLLOWING))break;
        nextSection++;seen.clear();
      }
      const block=p.closest("p,li,td,th,h1,h2,h3,h4,h5,h6,blockquote,.quiz-feedback,.flash-answer,.micro-check-text")||root;
      const inlineCode=p.closest("code");
      // Inline code is annotated ONLY when the entire rendered snippet is
      // an exact curated expression, never arbitrary sub-token replacement.
      const all=inlineCode ? (inlineCode.textContent===node.nodeValue? [exact(node.nodeValue)].filter(Boolean):[]) : matches(node.nodeValue);
      all.forEach(m=>ids.add(m.id));
      let count=perBlock.get(block)||0;
      const selected=[];
      for(const m of all){
        if(seen.has(m.id)||count>=2)continue;
        seen.add(m.id);selected.push(m);count++;
      }
      perBlock.set(block,count);
      if(!selected.length)continue;
      const fragment=document.createDocumentFragment();
      let offset=0;
      for(const m of selected){
        fragment.append(document.createTextNode(node.nodeValue.slice(offset,m.start)));
        fragment.append(control(m.label,[m.id],"term-inline"));
        offset=m.end;
      }
      fragment.append(document.createTextNode(node.nodeValue.slice(offset)));
      node.replaceWith(fragment);
    }
    // A compact text-only fallback lists all terms identified in prose, not
    // just the first two annotations per paragraph.
    if(hint&&ids.size){
      const banner=create("div","term-hint");
      banner.append(create("span","","Подчёркнутые понятия можно нажимать."));
      banner.append(control("Термины ("+ids.size+")",[...ids],"term-list-button","Термины раздела"));
      root.prepend(banner);
    }
    // Closed answers are not scanned in the initial contextual list, to avoid
    // revealing answer-specific concepts before the learner opens the answer.
    root.querySelectorAll("details").forEach(d=>d.addEventListener("toggle",()=>{
      if(d.open)annotation(d,{hint:false});
    }));
  }
  function decorateCode(code){
    // Only whole highlighted identifier tokens, preserving original text byte for byte.
    code.querySelectorAll(".tok-function,.tok-builtin,.tok-keyword,.tok-type").forEach(span=>{
      if(span.dataset.termToken)return;
      const token=span.textContent, match=exact(token);
      if(!match||!mathShort.has(keyOf(token)))return;
      span.dataset.termToken="1";span.classList.add("term-code-inline");span.tabIndex=0;span.setAttribute("role","button");span.setAttribute("aria-label","Объяснить: "+token);span.setAttribute("aria-haspopup","dialog");span.setAttribute("aria-expanded","false");
      span.addEventListener("click",event=>{event.stopPropagation();open(span,[match.id]);});span.addEventListener("keydown",event=>{if(event.key==="Enter"||event.key===" "){event.preventDefault();open(span,[match.id]);}});
    });
  }
  function enhanceCode(root){
    root.querySelectorAll(".code-block").forEach(block=>{
      if(block.dataset.termsCode)return;
      block.dataset.termsCode="1";
      const code=block.querySelector("pre code"), label=block.querySelector(".editor-actions")||block.querySelector(".code-label");
      if(!code||!label)return;
      decorateCode(code);
      const ids=uniqueIds(code.textContent);
      if(!ids.length)return;
      label.append(control("Термины",ids,"term-code-button","Термины исходника"));
    });
  }
  function enhance(root,{skipGlossary=false}={}){
    if(!trigger?.isConnected)close(false);
    if(skipGlossary)return;
    const blocks=[...(root.matches?.(".markdown,.micro-check,.quiz-box,.flash-box")?[root]:[]),...root.querySelectorAll(".markdown,.micro-check,.quiz-box,.flash-box")];
    for(const block of blocks)annotation(block);
    enhanceCode(root);
  }
  window.CudaTerms=Object.freeze({enhance,close,matches,exact,decorateCode});
})();
