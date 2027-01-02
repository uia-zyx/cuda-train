(() => {
  "use strict";
  const course = window.COURSE;
  if (!course?.lessons?.length) {
    document.getElementById("content").textContent = "Не удалось загрузить курс. Откройте исходные материалы на GitHub.";
    return;
  }
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const norm = s => String(s).toLocaleLowerCase("ru").replace(/ё/g,"е");
  const lessonHref = (id, tab = "", file = "") => "#lesson/" + encodeURIComponent(id) + "/" + encodeURIComponent(tab || entryKey(byId[id])) + (file ? "/" + encodeURIComponent(file) : "");
  const docHref = id => "#doc/" + id.split("/").map(encodeURIComponent).join("/");
  const num = n => String(n).padStart(2, "0");
  const studyHref = id => "#study/" + encodeURIComponent(id);
  const KEY = "cuda-train:v1";
  function load() {
    try {
      const o = JSON.parse(localStorage.getItem(KEY) || "{}");
      return {done: o.done && typeof o.done === "object" ? o.done : {}, scores: o.scores && typeof o.scores === "object" ? o.scores : {}, known: o.known && typeof o.known === "object" ? o.known : {}, theme: ["light","dark"].includes(o.theme) ? o.theme : null, last: typeof o.last === "string" ? o.last : "", studyDone: o.studyDone && typeof o.studyDone==="object" && !Array.isArray(o.studyDone)?o.studyDone:{}, studyLast: typeof o.studyLast==="string"?o.studyLast:"", positions: o.positions && typeof o.positions === "object" && !Array.isArray(o.positions) ? o.positions : {}};
    } catch { return {done:{},scores:{},known:{},theme:null,last:"",positions:{},studyDone:{},studyLast:""}; }
  }
  const state = load();
  const persist = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch {} };
  const phases = [["01–03 · Фундамент",1,3],["04–08 · GPU-архитектура",4,8],["09–11 · Математика и машинное обучение",9,11],["12–15 · Инженерная практика",12,15]];
  const lessons = course.lessons;
  const byId = Object.fromEntries(lessons.map(l => [l.id,l]));
  const docs = Object.fromEntries(course.docs.map(d => [d.id,d]));
  const curriculum = Array.isArray(course.curriculum) ? course.curriculum.filter(item=>item&&typeof item.id==="string") : [];
  const studyById = Object.fromEntries(curriculum.map(item=>[item.id,item]));
  const studyIndices = Object.fromEntries(curriculum.map((item,i)=>[item.id,i]));
  const modules = [];
  const moduleById = new Map();
  for(const item of curriculum){
    const id=String(item.module??"");
    if(!moduleById.has(id)){const m={id,title:item.moduleTitle||"Учебный модуль",lessons:[]};moduleById.set(id,m);modules.push(m)}
    moduleById.get(id).lessons.push(item);
  }
  const studyDone = item => !!state.studyDone[item.id];
  const studyCount = () => curriculum.filter(studyDone).length;
  const studyResume = () => studyById[state.studyLast]&&!studyDone(studyById[state.studyLast])?studyById[state.studyLast]:curriculum.find(item=>!studyDone(item))||curriculum[0];
  const studyNumber = item => studyIndices[item.id]+1;
  const openModules = new Set();
  const openSidebarModules = new Set();
  let sidebarLesson="", sidebarRouteLesson="";
  const sidebarOpenGroups=new Set();
  function studyHeadings(item){
    if(Array.isArray(item.headings))return item.headings;
    // Compatible with data.js published before the index was introduced;
    // parse only the requested lesson, never all HTML on the initial render.
    const temp=document.createElement("template");temp.innerHTML=item.html||"";
    return [...temp.content.querySelectorAll("h2[id],h3[id],h4[id],h5[id],h6[id]")].map(h=>({id:h.id,title:h.textContent,level:Number(h.tagName.slice(1))}));
  }
  const studySectionHref=(id,section)=>studyHref(id)+"?section="+encodeURIComponent(section);
  function sectionGroups(item){
    const groups=[],stack=[];
    for(const h of studyHeadings(item)){
      while(stack.length&&h.level<=stack.at(-1).level)stack.pop();
      if(!stack.length){const group={heading:h,children:[]};groups.push(group);stack.push({heading:h,level:h.level,group});continue}
      const parent=stack.at(-1),group=parent.group;
      // Preserve a maximum of four visible levels (module, lesson, group,
      // child). Deeper headings keep their parent names in the final row.
      const prefix=stack.slice(1).map(x=>x.heading.title);
      group.children.push({...h,title:prefix.length?prefix.join(" › ")+" › "+h.title:h.title});
      stack.push({heading:h,level:h.level,group});
    }
    return groups;
  }
  function sectionLink(item,h){
    const current=route().item?.id===item.id&&routeSection()===h.id;
    return '<a class="sidebar-sub-link'+(current?' active':'')+'" href="'+esc(studySectionHref(item.id,h.id))+'"'+(current?' aria-current="location"':'')+'>'+esc(h.title)+'</a>';
  }
  function branchHtml(item){
    const active=route().item?.id===item.id?routeSection():"";
    return '<ol class="sidebar-subgroup-list">'+sectionGroups(item).map((g,i)=>{
      const groupKey=item.id+"-"+i,open=sidebarOpenGroups.has(groupKey)||g.children.some(h=>h.id===active);
      if(!g.children.length)return '<li>'+sectionLink(item,g.heading)+'</li>';
      return '<li><div class="sidebar-sub-row">'+sectionLink(item,g.heading)+'<button type="button" class="sidebar-group-toggle" data-key="'+esc(groupKey)+'" aria-controls="side-child-'+esc(groupKey)+'" aria-expanded="'+open+'" aria-label="Подглавы: '+esc(g.heading.title)+'">'+(open?'−':'+')+'</button></div><ol class="sidebar-subchildren" id="side-child-'+esc(groupKey)+'"'+(open?'':' hidden')+'>'+g.children.map(h=>'<li>'+sectionLink(item,h)+'</li>').join("")+'</ol></li>';
    }).join("")+'</ol>';
  }
  function renderSidebarBranch(item){
    const branch=$("side-branch-"+item.id),button=$("side-toggle-"+item.id);
    if(!branch||!button)return;
    const show=sidebarLesson===item.id;
    branch.hidden=!show;branch.innerHTML=show?branchHtml(item):"";
    button.setAttribute("aria-expanded",String(show));button.textContent=show?'−':'+';
    branch.querySelectorAll(".sidebar-group-toggle").forEach(toggle=>toggle.onclick=()=>{
      const open=toggle.getAttribute("aria-expanded")!=="true",child=$(toggle.getAttribute("aria-controls"));
      toggle.setAttribute("aria-expanded",String(open));toggle.textContent=open?'−':'+';
      child.hidden=!open;if(open)sidebarOpenGroups.add(toggle.dataset.key);else sidebarOpenGroups.delete(toggle.dataset.key);
    });
  }
  function syncSidebarLocation(){
    const active=route().item;
    if(!active)return;
    const selected=routeSection();
    const group=$("side-branch-"+active.id);
    if(!group||group.hidden)return;
    for(const link of group.querySelectorAll(".sidebar-sub-link")){
      const current=link.getAttribute("href")===studySectionHref(active.id,selected);
      link.classList.toggle("active",current);
      if(current){
        link.setAttribute("aria-current","location");
        const list=link.closest(".sidebar-subchildren");
        if(list&&list.hidden){
          list.hidden=false;
          const toggle=list.previousElementSibling?.querySelector("button");
          if(toggle){toggle.setAttribute("aria-expanded","true");toggle.textContent='−';sidebarOpenGroups.add(toggle.dataset.key)}
        }
      }else link.removeAttribute("aria-current");
    }
  }
  // One stable study route. Existing URLs continue to address their original section.
  const SPEC = [
    ["start","Теория простым языком","Начните с объяснения без специальной подготовки."],
    ["theory","Основная теория","Изучите принципы и ключевые понятия урока."],
    ["deep","Математика и углубление","Разберите формулы и пройдите вычисления вручную."],
    ["terms","Термины","Уточните смысл и произношение незнакомых слов."],
    ["visual","Наглядная схема","Свяжите теорию с изображением."],
    ["code-guide","Разбор кода","Поймите функции, переменные и синтаксис до запуска."],
    ["code","Исходники","Откройте, прочитайте и при необходимости скопируйте код."],
    ["practice","Практика","Выполните задания и проверьте результаты."],
    ["questions","Самопроверка","Ответьте самостоятельно, не подглядывая."],
    ["quiz","Интерактивный тест","Проверьте себя и прочитайте пояснения."],
    ["answers","Разбор ответов","Сверьте решения и подведите итог."],
  ];
  function stagePlan(lesson) {
    const sections=lesson?.sections||[], byKey=new Map(sections.map(s=>[s.key,s]));
    const out=SPEC.filter(([key])=>byKey.has(key)||key==="code"||key==="quiz").map(([key,title,tip])=>({key,title,tip}));
    const known=new Set(SPEC.map(s=>s[0]));
    const extra=sections.filter(s=>!known.has(s.key)).map(s=>({key:s.key,title:s.title,tip:"Дополнительный материал урока."}));
    // Automatically discovered chapters keep their order and are read before code/practice.
    const extraAt=out.findIndex(s=>s.key==="code-guide"||s.key==="code");
    if(extra.length)out.splice(extraAt<0?out.length:extraAt,0,...extra);
    return out;
  }
  const entryKey=lesson=>stagePlan(lesson)[0]?.key||"theory";
  function savedPosition(lesson){
    const saved=state.positions[lesson.id];
    if(!saved||!stagePlan(lesson).some(s=>s.key===saved.section))return null;
    const file=saved.section==="code"&&typeof saved.file==="string"&&lesson.code.some(c=>c.name===saved.file)?saved.file:"";
    return {section:saved.section,file};
  }
  const allQuestions = lessons.flatMap(l => l.quiz.map((q,i) => ({...q,lesson:l,id:l.id+":"+i})));
  const hasDone = l => !!state.done[l.id];
  const countDone = () => lessons.filter(hasDone).length;
  const totalExamples = lessons.reduce((n,l) => n + l.code.filter(c => c.name !== "Makefile").length, 0);
  const totalQuestions = allQuestions.length;
  const theme = state.theme || (matchMedia("(prefers-color-scheme: light)").matches ? "light":"dark");
  const routeBase = () => location.hash.split("?section=")[0] || "#home";
  const routeSection = () => {
    try{return decodeURIComponent(location.hash.split("?section=")[1]||"")}catch{return ""}
  };
  let renderedBase="";
  const route = () => {
    try {
      const parts = routeBase().slice(1).split("/").map(decodeURIComponent);
      if (parts[0] === "study" && studyById[parts[1]]) return {page:"study",item:studyById[parts[1]]};
      if (parts[0] === "reference") return {page:"reference"};
      if (parts[0] === "lesson" && byId[parts[1]]) return {page:"lesson",lesson:byId[parts[1]],section:parts[2]||entryKey(byId[parts[1]]),file:parts[3]||""};
      if (parts[0] === "doc" && docs[parts.slice(1).join("/")]) return {page:"doc",doc:docs[parts.slice(1).join("/")]};
      if (parts[0] === "review") return {page:"review"};
    } catch {}
    return {page:"home"};
  };
  function setTheme(t) {
    const light = t === "light";
    document.documentElement.dataset.theme = t;
    $("theme").setAttribute("aria-label",light?"Включить тёмную тему":"Включить светлую тему");
    $("theme").innerHTML=light?'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M20 15.6A8.5 8.5 0 0 1 8.4 4 8.5 8.5 0 1 0 20 15.6z"/></svg>':'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="4.3"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3m-17-7 2 2m10 10 2 2m0-14-2 2M7 17l-2 2"/></svg>';
    document.querySelector('meta[name="theme-color"]').content=light?"#ffffff":"#111111";
  }
  setTheme(theme);
  $("theme").addEventListener("click",()=>{state.theme=document.documentElement.dataset.theme==="dark"?"light":"dark";setTheme(state.theme);persist()});
  let menuOpen=false;
  function setMenu(v) {
    menuOpen=v;
    $("sidebar").classList.toggle("open",v);
    $("overlay").hidden=!v;
    $("menu-btn").setAttribute("aria-expanded",String(v));
    $("menu-btn").setAttribute("aria-label",v?"Закрыть оглавление":"Открыть оглавление");
  }
  $("menu-btn").addEventListener("click",()=>setMenu(!menuOpen));
  $("overlay").addEventListener("click",()=>{setMenu(false);$("menu-btn").focus()});
  document.addEventListener("keydown",e=>{if(e.key==="Escape"&&menuOpen){setMenu(false);$("menu-btn").focus()}});
  matchMedia("(min-width:781px)").addEventListener("change",e=>{if(e.matches)setMenu(false)});
  let toastTimer;
  function toast(message){$("toast").textContent=message;$("toast").hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$("toast").hidden=true,2200)}
  function sidebar() {
    const r=route();
    if(curriculum.length){
      const active=r.item||studyResume();
      if(active){
        openSidebarModules.add(String(active.module??""));
        if(r.item&&sidebarRouteLesson!==active.id){sidebarRouteLesson=active.id;sidebarLesson=active.id;sidebarOpenGroups.clear()}else if(!r.item){sidebarRouteLesson=""}
      }
      $("lesson-nav").innerHTML='<div class="nav-label">Короткие уроки</div>'+modules.map((m,i)=>{
        const done=m.lessons.filter(studyDone).length;
        return '<details class="micro-nav-group" data-module="'+esc(m.id)+'"'+(openSidebarModules.has(m.id)?' open':'')+'><summary><span>'+num(i+1)+' · '+esc(m.title)+'</span><small>'+done+'/'+m.lessons.length+'</small></summary>'+m.lessons.map(item=>{
          const hasHeadings=Array.isArray(item.headings)?item.headings.length>0:item.id===r.item?.id&&studyHeadings(item).length>0;
          return '<div class="sidebar-lesson-node"><div class="sidebar-lesson-row"><a class="nav-lesson'+(r.item?.id===item.id?' active':'')+'" href="'+studyHref(item.id)+'"'+(r.item?.id===item.id?' aria-current="page"':'')+'><span class="nav-index">'+num(studyNumber(item))+'</span><span>'+esc(item.title)+'</span><span class="nav-done" aria-label="'+(studyDone(item)?"Пройдено":"")+'">'+(studyDone(item)?"✓":"")+'</span></a>'+(hasHeadings?'<button type="button" class="sidebar-lesson-toggle" id="side-toggle-'+esc(item.id)+'" data-lesson="'+esc(item.id)+'" aria-controls="side-branch-'+esc(item.id)+'" aria-expanded="false" aria-label="Подразделы урока: '+esc(item.title)+'">+</button>':'')+'</div>'+(hasHeadings?'<div class="sidebar-lesson-branch" id="side-branch-'+esc(item.id)+'" hidden></div>':'')+'</div>';
        }).join("")+'</details>';
      }).join("")+'<a class="resource-link'+(r.page==="reference"||r.page==="lesson"?' active':'')+'" href="#reference">Справочник: полные главы <span>↗</span></a>';
      $("lesson-nav").querySelectorAll(".sidebar-lesson-toggle").forEach(toggle=>toggle.onclick=()=>{
        const id=toggle.dataset.lesson,old=sidebarLesson;
        sidebarLesson=old===id?"":id;sidebarOpenGroups.clear();
        if(old&&studyById[old])renderSidebarBranch(studyById[old]);
        if(sidebarLesson)renderSidebarBranch(studyById[sidebarLesson]);
        syncSidebarLocation();
      });
      if(sidebarLesson&&studyById[sidebarLesson])renderSidebarBranch(studyById[sidebarLesson]);
      syncSidebarLocation();
      $("lesson-nav").querySelectorAll(".micro-nav-group").forEach(d=>d.addEventListener("toggle",()=>d.open?openSidebarModules.add(d.dataset.module):openSidebarModules.delete(d.dataset.module)));
    }else $("lesson-nav").innerHTML = phases.map(([label,a,b])=>{
      const list=lessons.filter(l=>a<=l.number&&l.number<=b);
      if(!list.length)return "";
      return '<div class="nav-label">'+esc(label)+'</div>'+list.map(l=>'<a class="nav-lesson'+(r.lesson?.id===l.id?' active':'')+'" href="'+lessonHref(l.id)+'"'+(r.lesson?.id===l.id?' aria-current="page"':'')+'><span class="nav-index">'+num(l.number)+'</span><span>'+esc(l.title)+'</span><span class="nav-done" aria-label="'+(hasDone(l)?"Пройдено":"")+'">'+(hasDone(l)?"✓":"")+'</span></a>').join("");
    }).join("");
    $("doc-nav").innerHTML=course.docs.filter(d=>d.id!=="README.md"&&!d.track).map(d=>'<a class="resource-link'+(r.doc?.id===d.id?' active':'')+'" href="'+docHref(d.id)+'">'+esc(d.title)+' <span>↗</span></a>').join("");
    const total=curriculum.length||lessons.length,n=curriculum.length?studyCount():countDone();
    $("progress-count").textContent=n+" / "+total;
    $("progress-total").max=total;
    $("progress-total").value=n;
    $("progress-note").textContent=n===total?"Все уроки отмечены":n?Math.floor(n/total*100)+"% курса пройдено":"Отметьте пройденные уроки";
    document.querySelectorAll(".top-links a").forEach(a=>a.classList.toggle("active",a.getAttribute("href")===("#"+(r.page==="doc"?"doc/"+r.doc.id:r.page==="review"?"review":"home"))));
  }
  // Full-text search indexes the actual lesson text, code files, and question data.
  let searchable;
  const getSearchable=()=>searchable??=curriculum.flatMap(item=>(item.headings||[]).map(h=>({title:h.title,meta:"Подглава · "+item.title,text:h.title,href:studySectionHref(item.id,h.id)}))).concat(curriculum.map(item=>({title:item.title,meta:"Урок "+num(studyNumber(item))+" · "+item.moduleTitle,text:[item.text,item.check,item.answer].join(" "),href:studyHref(item.id)}))).concat(lessons.flatMap(l=>[
    ...l.sections.map(s=>({title:l.title,meta:s.title,text:s.text,href:lessonHref(l.id,s.key)})),
    ...l.code.map(c=>({title:l.title,meta:c.name,text:c.text,href:lessonHref(l.id,"code",c.name)})),
    ...l.quiz.map(q=>({title:l.title,meta:"Тест",text:q.question+" "+q.options.join(" ")+" "+q.explanation,href:lessonHref(l.id,"quiz")}))
  ])).concat(course.docs.map(d=>({title:d.title,meta:"Материалы",text:d.text,href:docHref(d.id)})));
  // Build normalization off the critical initial render, respecting the
  // browser's idle budget. Synchronous search still covers every item in
  // the original order when the reader types before warmup completes.
  let warmCursor=0;
  function warmSearch(){
    const run=deadline=>{
      const list=getSearchable();
      let count=0;
      while(warmCursor<list.length&&count<96&&(count===0||deadline.timeRemaining()>2)){
        const v=list[warmCursor++];v.hay??=norm(v.title+" "+v.meta+" "+v.text);count++;
      }
      if(warmCursor<list.length)warmSearch();
    };
    if(typeof requestIdleCallback==="function")requestIdleCallback(run,{timeout:500});
    else setTimeout(()=>{const end=performance.now()+5;run({timeRemaining:()=>Math.max(0,end-performance.now())});},16);
  }
  $("search").addEventListener("input",()=>{
    const query=norm($("search").value.trim());
    const container=$("search-results");
    if(!query){container.hidden=true;return}
    const terms=query.split(/\s+/).filter(Boolean);
    const matches=[];
    for(const v of getSearchable()){
      v.hay??=norm(v.title+" "+v.meta+" "+v.text);
      if(terms.every(t=>v.hay.includes(t))){matches.push(v);if(matches.length===14)break;}
    }
    container.hidden=false;
    container.innerHTML=matches.length?'<p>Найдено в материалах</p>'+matches.map(v=>'<a href="'+esc(v.href)+'">'+esc(v.title)+'<small>'+esc(v.meta)+'</small></a>').join(""):'<p>Ничего не найдено. Попробуйте другое слово.</p>';
  });
  $("search-results").addEventListener("click",e=>{
    const a=e.target.closest("a");
    if(a&&a.getAttribute("href")===location.hash){
      e.preventDefault();render(true);
    }
  });
  function card(l) {
    const metadata=[stagePlan(l).length+" этапов",l.code.filter(c=>c.name!=="Makefile").length+" примеров"];
    if(l.quiz.length)metadata.push(l.quiz.length+" вопросов");
    return '<a class="lesson-card" href="'+lessonHref(l.id)+'"><span class="num">'+num(l.number)+'</span><span><strong>'+esc(l.title)+'</strong><small>'+metadata.join(" · ")+'</small></span><span class="arrow" aria-label="'+(hasDone(l)?"Пройдено":"Открыть урок")+'">'+(hasDone(l)?"✓":"→")+'</span></a>';
  }
  function reference() {
    const next=byId[state.last]&&!hasDone(byId[state.last])?byId[state.last]:lessons.find(l=>!hasDone(l))||lessons[0];
    const saved=countDone()===lessons.length?null:savedPosition(next);
    const action=countDone()===lessons.length?"Повторить курс":saved||countDone()?"Продолжить обучение":"Начать обучение";
    const resumeHref=lessonHref(next.id,saved?.section,saved?.file);
    const resumeStage=saved?stagePlan(next).find(s=>s.key===saved.section):null;
    const resumeHint=resumeStage?'<p class="resume-hint">Урок '+num(next.number)+' · '+esc(resumeStage.title)+'</p>':"";
    const links=(ids)=>ids.filter(id=>docs[id]).map(id=>'<a class="button reference-shortcut" href="'+docHref(id)+'">'+esc(docs[id].title)+' ↗</a>').join("");
    const extraLinks=links(["CS_FOUNDATIONS.md","MATH_FROM_ZERO.md","CPP_SYNTAX.md","GLOSSARY.md","RESEARCH.md","JOB_TRACK.md","VIDEO_LESSONS.md"]);
    const llmLinks=links(["NEURAL_NETWORKS_FROM_ZERO.md","LLM_ENGINEERING.md","QUANTIZATION.md","TRAINING.md","METRICS.md","GPU_TUNING.md","HARDWARE_LABS.md","docker/README.md"]);
    return '<section class="hero"><div><div class="eyebrow">01—'+num(lessons.length)+' / практический курс</div><h1>Понимать. Создавать. <span>Оптимизировать.</span></h1><p>От информатики и математики до своих нейросетей, обучения, CPU и GPU, оптимизации и распределённых вычислений. Последовательно читайте, практикуйтесь и проверяйте себя.</p><div class="hero-actions"><a class="button primary" href="'+resumeHref+'">'+action+' <span>→</span></a><a class="button quiet" href="#doc/PLAN.md">Дорожная карта</a></div>'+resumeHint+'</div><div class="hero-graphic" aria-hidden="true">'+Array(16).fill("<span></span>").join("")+'</div></section><div class="stats"><div class="stat"><strong>'+lessons.length+'</strong><span>пошаговых уроков</span></div><div class="stat"><strong>'+totalExamples+'</strong><span>исходников примеров</span></div><div class="stat"><strong>'+totalQuestions+'</strong><span>интерактивных вопросов</span></div></div><div class="section-title"><h2>Учебная программа</h2><span>'+countDone()+' / '+lessons.length+' готово</span></div>'+phases.map(([label,a,b])=>'<section class="phase"><h3>'+esc(label)+'</h3><div class="lesson-grid">'+lessons.filter(l=>a<=l.number&&l.number<=b).map(card).join("")+'</div></section>').join("")+'<div class="section-title" style="margin-top:32px"><h2>Закрепляйте знания</h2></div><div class="hero-actions"><a class="button" href="#review">Карточки повторения →</a><a class="button" href="#doc/INTERVIEW.md">Собеседование →</a><a class="button" href="#doc/projects/README.md">Проекты →</a></div><p class="hint">Теория, задания и примеры доступны на сайте. Для запуска GPU-лабораторных потребуется компьютер с CUDA.</p>'+(extraLinks?'<section class="study-track"><div class="eyebrow">ФУНДАМЕНТ И ПРОФЕССИЯ</div><h2>Информатика, термины и инженерная практика</h2><div class="section-actions">'+extraLinks+'</div></section>':'')+(llmLinks?'<section class="study-track"><div class="eyebrow">ОТДЕЛЬНЫЙ МАРШРУТ</div><h2>Инженер языковых моделей (LLM)</h2><p class="hint">Архитектура, запуск, производительность, метрики и измерения.</p><div class="section-actions">'+llmLinks+'</div></section>':'');
  }
  function home(){
    if(!curriculum.length)return reference();
    const next=studyResume(),done=studyCount(),total=curriculum.length,finished=done===total;
    if(next)openModules.add(String(next.module??""));
    const action=finished?"Повторить курс":done||state.studyLast?"Продолжить обучение":"Начать обучение";
    const blocks=modules.map((m,i)=>{
      const completed=m.lessons.filter(studyDone).length;
      return '<details class="micro-module" data-module="'+esc(m.id)+'"'+(openModules.has(m.id)?' open':'')+'><summary><span class="micro-module-no">'+num(i+1)+'</span><span class="micro-module-title"><strong>'+esc(m.title)+'</strong><small>'+m.lessons.length+' уроков · '+completed+' пройдено</small></span><span class="micro-module-status" aria-hidden="true">'+(completed===m.lessons.length?"✓":"＋")+'</span></summary><div class="module-lessons">'+m.lessons.map(item=>'<a class="micro-card'+(next?.id===item.id?' is-current':'')+'" href="'+studyHref(item.id)+'"><span class="micro-card-num">'+num(studyNumber(item))+'</span><strong>'+esc(item.title)+'</strong><span class="micro-card-status" aria-label="'+(studyDone(item)?"Пройдено":"Открыть урок")+'">'+(studyDone(item)?"✓":"→")+'</span></a>').join("")+'</div></details>';
    }).join("");
    return '<section class="hero micro-hero"><div><div class="eyebrow">УЧЕБНЫЙ МАРШРУТ · '+total+' УРОКОВ</div><h1>Понимать. Создавать. <span>Оптимизировать.</span></h1><p>От простых чисел до собственных моделей, обучения, GPU-ядер и производительности. Один урок — одна тема. Изучайте в своём темпе.</p><div class="hero-actions"><a class="button primary" href="'+studyHref(next.id)+'">'+action+' <span>→</span></a><a class="button quiet" href="#reference">Справочник</a></div><p class="resume-hint">Урок '+num(studyNumber(next))+' · '+esc(next.title)+'</p></div><div class="hero-graphic" aria-hidden="true">'+Array(16).fill("<span></span>").join("")+'</div></section><div class="micro-stats"><div><strong>'+total+'</strong><span>Коротких уроков</span></div><div><strong>'+modules.length+'</strong><span>Тематических модулей</span></div><div><strong>'+done+' / '+total+'</strong><span>Пройдено</span></div></div><div class="section-title"><h2>Учебная программа</h2><span>'+Math.floor(done/total*100)+'%</span></div><progress class="micro-home-progress" value="'+done+'" max="'+total+'" aria-label="Прогресс курса"></progress><div class="module-list">'+blocks+'</div><section class="study-track"><h2>Дополнительная библиотека</h2><p class="hint">Полные главы, исходники, графики, лабораторные работы, тесты и подготовка к собеседованию.</p><div class="section-actions"><a class="button" href="#reference">Открыть справочник →</a><a class="button" href="#review">Карточки повторения →</a>'+(docs["VIDEO_LESSONS.md"]?'<a class="button" href="'+docHref("VIDEO_LESSONS.md")+'">Видеотека ↗</a>':'')+'</div></section>';
  }
  function microTerms(item){
    const words=(item.terms||[]).map(i=>(course.glossary||[])[i]).filter(Boolean);
    if(!words.length)return "";
    const rows=words.map(w=>'<div class="micro-term"><dt>'+esc(w.term)+(w.pronunciation?' <span class="term-pronunciation">· '+esc(w.pronunciation)+'</span>':"")+'</dt><dd>'+esc(w.meaning)+(w.example?'<small>Пример: '+esc(w.example)+'</small>':"")+'</dd></div>').join("");
    return '<details class="micro-terms"><summary><span>Термины прямо в уроке</span><small>'+words.length+'</small></summary><dl>'+rows+'</dl><div class="section-actions"><a class="button quiet" href="'+docHref("GLOSSARY.md")+'">Весь словарь ↗</a></div></details>';
  }
  function microContext(item){
    const c=item.context;
    if(!c)return "";
    const row=(label,value)=>'<div class="context-row"><dt>'+esc(label)+'</dt><dd>'+esc(value)+'</dd></div>';
    return '<aside class="micro-context" aria-labelledby="context-title"><div class="eyebrow">СНАЧАЛА СМЫСЛ</div><h2 id="context-title">Зачем это нужно?</h2><p class="context-before"><strong>Перед уроком:</strong> '+esc(c.before)+'</p><p class="context-problem">'+esc(c.problem)+'</p><dl>'+row("Откуда возникла идея",c.history)+row("Простой пример",c.example)+row("Где применяется",c.application)+row("Что оптимизирует в вычислениях",c.optimization)+row("Важное ограничение",c.limit)+'</dl></aside>';
  }
  function microStudy(item){
    state.studyLast=item.id;persist();
    const index=studyIndices[item.id],prev=curriculum[index-1],next=curriculum[index+1],done=studyDone(item);
    const total=curriculum.length, m=moduleById.get(String(item.module??"")), relative=m.lessons.indexOf(item)+1;
    const nav=(bottom=false)=>'<nav class="micro-study-nav" aria-label="'+(bottom?"Продолжение обучения":"Навигация по урокам")+'"><a class="button" href="'+(prev?studyHref(prev.id):"#home")+'">← '+(prev?"Предыдущий":"Программа")+'</a><a class="button'+(bottom?" primary":"")+'" href="'+(next?studyHref(next.id):"#home")+'"'+(bottom?' data-finish-study="'+esc(item.id)+'"':'')+'>'+(bottom?(next?"Завершить и далее":"Завершить курс"):(next?"Следующий":"Программа"))+' →</a></nav>';
    const source=typeof item.source==="string"&&item.source?'<p class="micro-source hint">Материал: '+esc(item.source)+'</p>':"";
    return '<nav class="breadcrumb" aria-label="Хлебные крошки"><a href="#home">Программа</a><span>›</span><span>'+esc(item.moduleTitle)+'</span></nav><section class="micro-heading"><div class="eyebrow">УРОК '+num(index+1)+' / '+total+'</div><h1>'+esc(item.title)+'</h1><div class="micro-position"><span>'+esc(item.moduleTitle)+'</span><span>'+relative+' / '+m.lessons.length+'</span></div><progress value="'+relative+'" max="'+m.lessons.length+'" aria-label="Положение в модуле"></progress>'+nav()+'</section>'+microContext(item)+(!window.CudaTerms?microTerms(item):'')+'<article class="markdown micro-article">'+(item.html||'<p>Материал пока отсутствует.</p>')+'</article>'+(item.check?'<section class="micro-check"><div class="eyebrow">САМОПРОВЕРКА</div><h2>Закрепите материал</h2><p class="micro-check-text">'+esc(item.check)+'</p>'+(item.answer?'<details class="micro-answer"><summary>Показать ответ</summary><p>'+esc(item.answer)+'</p></details>':'')+'</section>':'')+source+'<section class="stage-footer micro-footer"><h2>'+(done?"Урок пройден":"Готовы продолжить?")+'</h2><button class="complete-btn'+(done?" done":"")+'" id="micro-complete" aria-pressed="'+done+'">'+(done?"✓ Пройден":"□ Отметить пройденным")+'</button>'+nav(true)+'</section>';
  }
  const quizSessions=new Map();
  function navigationTargets(lesson,plan,index){
    const previous=plan[index-1],following=plan[index+1],i=lessons.indexOf(lesson),prevLesson=lessons[i-1],nextLesson=lessons[i+1];
    let back;
    if(previous)back={href:lessonHref(lesson.id,previous.key),title:previous.title,label:"Предыдущий этап"};
    else if(prevLesson){
      const last=stagePlan(prevLesson).at(-1);
      back={href:lessonHref(prevLesson.id,last.key),title:"Урок "+num(prevLesson.number),label:"Предыдущий урок"};
    }else back={href:"#home",title:"Учебная программа",label:"Назад"};
    const next=following?{href:lessonHref(lesson.id,following.key),title:following.title,label:"Следующий этап"}:
      nextLesson?{href:lessonHref(nextLesson.id),title:"Урок "+num(nextLesson.number)+" · "+nextLesson.title,label:"Завершить и далее",finish:true}:
        docs["GPU_TUNING.md"]?{href:docHref("GPU_TUNING.md"),title:docs["GPU_TUNING.md"].title,label:"Завершить урок и далее",finish:true}:
        docs["HARDWARE_LABS.md"]?{href:docHref("HARDWARE_LABS.md"),title:docs["HARDWARE_LABS.md"].title,label:"Завершить урок и далее",finish:true}:
        {href:"#review",title:"Карточки повторения",label:"Завершить курс",finish:true};
    return {back,next};
  }
  function stageButtons(lesson,targets,location){
    const {back,next}=targets;
    const button=(target,direction)=>{
      const isNext=direction==="next";
      const attr=target.finish?' data-finish-lesson="'+esc(lesson.id)+'"':"";
      return '<a class="stage-nav-button '+(isNext?'stage-next primary':'stage-prev')+'" href="'+esc(target.href)+'"'+attr+'><span class="stage-arrow" aria-hidden="true">'+(isNext?"→":"←")+'</span><span class="stage-nav-text"><small>'+esc(target.label)+'</small><strong>'+esc(target.title)+'</strong></span></a>';
    };
    return '<nav class="stage-buttons" aria-label="'+(location==="top"?"Переход между этапами":"Продолжение урока")+'">'+button(back,"prev")+button(next,"next")+'</nav>';
  }
  function stageOutline(lesson,plan,index){
    return '<details class="stage-outline"><summary><span>Все этапы урока <span class="stage-count">'+plan.length+'</span></span><span class="stage-expand" aria-hidden="true">⌄</span></summary><ol class="stage-list">'+plan.map((step,i)=>'<li><a class="stage-step'+(i===index?' active':'')+'" href="'+lessonHref(lesson.id,step.key)+'"'+(i===index?' aria-current="step"':'')+'><span class="step-number">'+num(i+1)+'</span><span>'+esc(step.title)+'</span>'+(i===index?'<span class="current-marker">Сейчас</span>':"")+'</a></li>').join("")+'</ol></details>';
  }
  function lesson(r) {
    const l=r.lesson, plan=stagePlan(l);
    const index=Math.max(0,plan.findIndex(s=>s.key===r.section));
    const step=plan[index],key=step.key;
    const file=key==="code"?(l.code.find(c=>c.name===r.file)||l.code[0]):null;
    state.last=l.id;
    state.positions[l.id]={section:key,file:file?.name||""};
    persist();
    const targets=navigationTargets(l,plan,index);
    const top='<nav class="breadcrumb" aria-label="Хлебные крошки"><a href="#home">Курс</a><span>›</span><span>Урок '+num(l.number)+'</span><span>›</span><span>'+esc(step.title)+'</span></nav><div class="lesson-top"><div><div class="eyebrow">МОДУЛЬ '+num(l.number)+' / '+num(lessons.length)+'</div><h1>'+esc(l.title)+'</h1></div><button id="complete" class="complete-btn'+(hasDone(l)?" done":"")+'" aria-pressed="'+hasDone(l)+'">'+(hasDone(l)?"✓ Пройден":"□ Отметить пройденным")+'</button></div><p class="lesson-meta">'+plan.length+' этапов · '+l.code.length+' файлов'+(state.scores[l.id]?.total?" · лучший тест: "+state.scores[l.id].correct+"/"+state.scores[l.id].total:"")+'</p><section class="stage-panel" aria-label="Текущий этап урока" data-stage="'+esc(key)+'" data-index="'+(index+1)+'" data-total="'+plan.length+'"><div class="stage-position"><span class="stage-position-label">Этап '+num(index+1)+' из '+num(plan.length)+'</span><span class="stage-position-secondary">Маршрут урока</span></div><progress class="stage-progress" value="'+(index+1)+'" max="'+plan.length+'" aria-label="Положение в маршруте урока"></progress><h2 class="stage-current-title">'+esc(step.title)+'</h2><p class="stage-tip">'+esc(step.tip)+'</p>'+stageButtons(l,targets,"top")+stageOutline(l,plan,index)+'</section>';
    let body="";
    if(key==="code"){
      body='<p class="hint">Исходники для изучения и локального запуска. CUDA-код не выполняется в браузере.</p><div class="file-list" aria-label="Файлы примеров">'+l.code.map(c=>'<a class="'+(c===file?"active":"")+'" href="'+lessonHref(l.id,"code",c.name)+'">'+esc(c.name)+'</a>').join("")+'</div>';
      if(l.sections.some(s=>s.key==="code-guide"))body='<aside class="code-guide-jump"><span><strong>Разбор кода</strong><small>Пошаговое объяснение переменных, функций и синтаксиса урока.</small></span><a class="button" href="'+lessonHref(l.id,"code-guide")+'">← Читать разбор</a></aside>'+body;
      body+=file?'<div class="code-block"><div class="code-label"><span>'+esc(file.name)+'</span></div><pre><code>'+esc(file.text)+'</code></pre></div><a class="button" href="'+esc(file.source)+'" target="_blank" rel="noopener noreferrer">Открыть на GitHub ↗</a>':'<div class="empty">В этом уроке нет отдельных исходников.</div>';
    }else if(key==="quiz"){
      body='<div id="quiz"></div>';
    }else{
      const s=l.sections.find(s=>s.key===key)||l.sections[0];
      body='<article class="markdown">'+(s?.html||'<p>Материал пока отсутствует.</p>')+'</article>';
    }
    if(docs["MATH_FROM_ZERO.md"]&&(key==="deep"||l.number===3&&(key==="start"||key==="theory"))){
      body='<aside class="stage-reference"><span><strong>Формулы пока непонятны?</strong><small>Справочник объясняет символы, степени, логарифмы и производные с самых основ. После чтения вернитесь к этому этапу.</small></span><a class="button" href="'+docHref("MATH_FROM_ZERO.md")+'">Математика с нуля ↗</a></aside>'+body;
    }
    if(docs["VIDEO_LESSONS.md"]&&(key==="start"||key==="theory")){
      body+='<aside class="stage-reference"><span><strong>Дополнительное объяснение на видео</strong><small>Подборка русскоязычных лекций для каждого урока. Просмотр не обязателен и не изменяет прогресс.</small></span><a class="button" href="'+docHref("VIDEO_LESSONS.md")+'">Видеотека ↗</a></aside>';
    }
    const finish=index===plan.length-1;
    return top+'<section class="stage-content" aria-label="'+esc(step.title)+'">'+body+'</section><section class="stage-footer" aria-label="Итог этапа"><div class="stage-footer-heading"><span class="eyebrow">'+(finish?"ПОСЛЕДНИЙ ЭТАП":"ГОТОВЫ ПРОДОЛЖИТЬ?")+'</span><h2>'+(finish?"Закрепите результат":"Продолжите в своём темпе")+'</h2><p class="hint">'+(finish?"Переход по кнопке завершения отметит урок как пройденный.":"Следующий этап продолжает этот урок. Можно вернуться назад в любое время.")+'</p></div>'+stageButtons(l,targets,"bottom")+'</section>';
  }
  function quiz(l) {
    const root=$("quiz");
    if(!root)return;
    const qs=l.quiz;
    if(!qs.length){root.innerHTML='<div class="empty"><h2>Вопросы ещё не добавлены</h2><p>Пока воспользуйтесь заданиями самопроверки в материалах урока.</p><a class="button" href="'+lessonHref(l.id,"practice")+'">Практика →</a></div>';return}
    let s=quizSessions.get(l.id);
    if(!s){s={idx:0,answers:[]};quizSessions.set(l.id,s)}
    const i=s.idx, score=s.answers.reduce((n,a,j)=>n+(a===qs[j].correct),0);
    if(i>=qs.length){
      const old=state.scores[l.id];
      if(!old||old.total!==qs.length||score>old.correct){state.scores[l.id]={correct:score,total:qs.length};persist()}
      root.innerHTML='<section class="quiz-box quiz-end"><div class="eyebrow">Тест завершён</div><strong class="score">'+score+'/'+qs.length+'</strong><p>'+Math.round(score/qs.length*100)+'% верных ответов. Разберите вопросы ниже.</p>'+qs.map((q,j)=>'<details><summary>'+(s.answers[j]===q.correct?"✓":"○")+' '+esc(q.question)+'</summary><p>Ваш ответ: '+esc(q.options[s.answers[j]])+'</p><p><strong>Верный ответ:</strong> '+esc(q.options[q.correct])+'</p><p>'+esc(q.explanation)+'</p></details>').join("")+'<div class="section-actions"><button class="primary" id="quiz-restart">Пройти заново</button><a class="button" href="#review">Повторить карточки</a></div></section>';
      window.CudaTerms?.enhance(root);
      $("quiz-restart").onclick=()=>{quizSessions.set(l.id,{idx:0,answers:[]});quiz(l);root.querySelector("h2,button")?.focus()};
      return;
    }
    const q=qs[i], answered=i<s.answers.length, picked=s.answers[i];
    root.innerHTML='<section class="quiz-box"><div class="quiz-status"><span>Вопрос '+(i+1)+' из '+qs.length+'</span><strong>'+score+' верно</strong></div><progress value="'+i+'" max="'+qs.length+'" aria-label="Прогресс теста"></progress><span class="level">'+esc(q.level)+'</span><h2 tabindex="-1" id="quiz-question">'+esc(q.question)+'</h2><div class="quiz-options" aria-label="Варианты ответа">'+q.options.map((o,j)=>'<button data-answer="'+j+'" class="quiz-option'+(answered&&j===q.correct?' correct':answered&&j===picked?' wrong':'')+'"'+(answered?' disabled':'')+'><span class="option-letter">'+String.fromCharCode(65+j)+'</span>'+'<span class="option-text">'+esc(o)+'</span>'+(answered&&j===q.correct?'<span class="answer-state">✓ '+(picked===j?'Ваш верный ответ':'Верный ответ')+'</span>':answered&&j===picked?'<span class="answer-state">× Ваш ответ</span>':'')+'</button>').join("")+'</div>'+(answered?'<div class="quiz-feedback'+(picked!==q.correct?' bad':'')+'" role="status"><strong>'+(picked===q.correct?"Верно!":"Разберём ошибку")+'</strong>'+esc(q.explanation)+'</div><button id="quiz-next" class="primary">'+(i+1===qs.length?"Посмотреть результат":"Следующий вопрос →")+'</button>':'<p class="hint">Выберите один вариант. После ответа появится объяснение.</p>')+'</section>';
    window.CudaTerms?.enhance(root);
    root.querySelectorAll("[data-answer]").forEach(b=>b.onclick=()=>{if(s.answers.length!==i)return;s.answers.push(Number(b.dataset.answer));quiz(l);$("quiz-next")?.focus()});
    $("quiz-next")?.addEventListener("click",()=>{s.idx++;quiz(l);($("quiz-question")||$("quiz-restart"))?.focus()});
  }
  let flashIndex=0, flashShown=false, flashLesson="all", onlyUnknown=false;
  function review() {
    if(!allQuestions.length)return '<div class="eyebrow">Повторение</div><h1>Карточки</h1><div class="empty">Вопросы для карточек появятся вместе с тестами уроков.</div><a href="#home" class="button">К урокам</a>';
    return '<div class="eyebrow">АКТИВНОЕ ПОВТОРЕНИЕ</div><h1>Карточки повторения</h1><p class="hint">Сначала попробуйте ответить сами. Откройте правильный ответ и отметьте, что запомнили.</p><label for="flash-lesson">Выберите урок</label><select class="flash-select" id="flash-lesson"><option value="all">Все уроки</option>'+lessons.filter(l=>l.quiz.length).map(l=>'<option value="'+esc(l.id)+'"'+(flashLesson===l.id?" selected":"")+'>'+num(l.number)+' · '+esc(l.title)+'</option>').join("")+'</select><label class="hint"><input type="checkbox" id="flash-unknown"'+(onlyUnknown?" checked":"")+'> Только невыученные</label><div id="flash-card" style="margin-top:13px"></div>';
  }
  function flash() {
    const container=$("flash-card"); if(!container)return;
    const eligible=allQuestions.filter(q=>flashLesson==="all"||q.lesson.id===flashLesson);
    const pool=eligible.filter(q=>!onlyUnknown||!state.known[q.id]);
    if(!pool.length){container.innerHTML='<div class="empty">Все карточки в этой подборке отмечены как выученные.</div>';return}
    flashIndex=(flashIndex+pool.length)%pool.length;
    const q=pool[flashIndex], known=eligible.filter(x=>state.known[x.id]).length;
    container.innerHTML='<section class="flash-box"><div class="quiz-status"><span>'+(flashIndex+1)+' / '+pool.length+'</span><strong>Выучено '+known+' / '+eligible.length+'</strong></div><progress value="'+known+'" max="'+eligible.length+'" aria-label="Выученные карточки"></progress><div class="eyebrow" style="margin-top:18px">'+num(q.lesson.number)+' / '+esc(q.lesson.title)+'</div><h2>'+esc(q.question)+'</h2>'+(flashShown?'<div class="flash-answer"><strong>'+esc(q.options[q.correct])+'</strong><p>'+esc(q.explanation)+'</p></div>':'<button id="flash-reveal" class="primary">Показать ответ</button>')+'<div class="section-actions" style="margin-top:20px"><button id="flash-prev">← Назад</button><button id="flash-next">Дальше →</button>'+(flashShown?'<button id="flash-know" class="'+(state.known[q.id]?"":"primary")+'">'+(state.known[q.id]?"Снять отметку":"✓ Запомнил")+'</button>':'')+'</div><a class="hint" href="'+lessonHref(q.lesson.id,"theory")+'">Повторить теорию урока ↗</a></section>';
    window.CudaTerms?.enhance(container);
    $("flash-reveal")?.addEventListener("click",()=>{flashShown=true;flash();$("flash-know")?.focus()});
    $("flash-prev").onclick=()=>{flashIndex--;flashShown=false;flash();$("flash-prev")?.focus()};
    $("flash-next").onclick=()=>{flashIndex++;flashShown=false;flash();$("flash-next")?.focus()};
    $("flash-know")?.addEventListener("click",()=>{state.known[q.id]=!state.known[q.id];persist();flash();($("flash-know")||$("flash-next"))?.focus()});
  }
  async function copy(text) {
    try{if(navigator.clipboard&&window.isSecureContext){await navigator.clipboard.writeText(text);toast("Код скопирован");return}}catch{}
    const area=document.createElement("textarea");area.value=text;area.style.position="fixed";area.style.opacity="0";document.body.appendChild(area);area.select();
    try{if(document.execCommand("copy"))toast("Код скопирован");else toast("Выделите и скопируйте код вручную")}catch{toast("Выделите и скопируйте код вручную")}finally{area.remove()}
  }
  function addCopy() {
    const content=$("content"),query=$("search").value;
    if(window.CudaEditor){
      window.CudaEditor.enhance(content,query,copy);
      window.CudaEditor.highlightText(content,query);
      return;
    }
    content.querySelectorAll(".code-block").forEach(block=>{
      const label=block.querySelector(".code-label");
      if(!label||label.querySelector("button"))return;
      const button=document.createElement("button");button.type="button";button.textContent="Копировать";button.setAttribute("aria-label","Копировать исходный код");
      button.onclick=()=>copy(block.querySelector("code").textContent);label.appendChild(button);
    });
  }
  function enhanceDiagrams(content) {
    content.querySelectorAll(".diagram").forEach(diagram=>{
      const caption=diagram.querySelector(".diagram-caption");
      const image=diagram.querySelector("img");
      if(!caption||!image||caption.querySelector("button"))return;
      const title=document.createElement("span");
      title.className="diagram-caption-text";
      title.textContent=image.alt+" · нажмите для оригинала ↗";
      caption.replaceChildren(title);
      // A deliberately monochrome source has no different colour image. Do
      // not present an action that can only change its button's text.
      if(diagram.dataset.diagramColour!=="yes")return;
      const button=document.createElement("button");
      button.type="button";button.className="diagram-colour-toggle";
      const setMonochrome=mono=>{
        diagram.classList.toggle("diagram-monochrome",mono);
        button.setAttribute("aria-pressed",String(mono));
        button.textContent=mono?"Показать цвета":"Чёрно-белый режим";
        button.setAttribute("aria-label",mono?"Показать оригинальные цвета схемы":"Включить чёрно-белое изображение схемы");
      };
      setMonochrome(false);
      caption.appendChild(button);
      button.addEventListener("click",()=>setMonochrome(!diagram.classList.contains("diagram-monochrome")));
    });
  }
  function enhanceReading(content,r){
    // Native table remains native and keyboard scrollable. Column count only
    // controls sizing; no duplicated/hard-coded cell content.
    for(const wrap of content.querySelectorAll(".table-wrap")){
      const table=wrap.querySelector("table");
      const cols=table?.querySelector("thead tr")?.children.length||0;
      if(cols){
        wrap.style.setProperty("--table-columns",String(cols));
        if(cols>=3){
          const note=document.createElement("small");
          note.className="table-scroll-note";
          note.textContent="Таблица · листайте вправо ↔";
          wrap.before(note);
          wrap.setAttribute("aria-label","Таблица, прокрутка по горизонтали");
        }
      }
    }
    const article=content.querySelector("article.markdown");
    if(!article||r.doc?.id==="GLOSSARY.md"||r.section==="terms")return;
    const headings=[...article.querySelectorAll("h2[id],h3[id],h4[id],h5[id],h6[id]")];
    if(!headings.length||(headings.length===1&&headings[0].tagName==="H2"))return;
    const details=document.createElement("details");details.className="reading-tree";
    const summary=document.createElement("summary");
    const text=document.createElement("span");text.textContent="Внутри "+(r.page==="study"?"урока":"раздела");
    const count=document.createElement("small");count.textContent=String(headings.length);
    summary.append(text,count);
    const nav=document.createElement("nav");nav.setAttribute("aria-label","Вложенные подглавы");
    const list=document.createElement("ol");list.className="reading-tree-list";
    const stack=[];
    for(const h of headings){
      const level=Number(h.tagName.slice(1));
      while(stack.length&&level<=stack.at(-1).level)stack.pop();
      const parent=stack.at(-1);
      let destination=list;
      if(parent){
        if(!parent.children){parent.children=document.createElement("ol");parent.item.append(parent.children)}
        destination=parent.children;
      }
      const li=document.createElement("li"),a=document.createElement("a");
      a.href=routeBase()+"?section="+encodeURIComponent(h.id);
      // Source heading text is captured before inline buttons are added.
      a.textContent=h.textContent;
      li.append(a);destination.append(li);stack.push({level,item:li,children:null});
    }
    nav.append(list);details.append(summary,nav);
    if(routeSection())details.open=true;
    article.before(details);
  }
  function jumpToReadingSection(focus=true){
    const value=routeSection(),article=$("content").querySelector("article.markdown");
    if(!value||!article)return false;
    const heading=[...article.querySelectorAll("h2[id],h3[id],h4[id],h5[id],h6[id]")].find(h=>h.id===value);
    if(!heading)return false;
    $("content").querySelectorAll(".reading-tree a").forEach(a=>{
      if(a.getAttribute("href")===routeBase()+"?section="+encodeURIComponent(value))a.setAttribute("aria-current","location");
      else a.removeAttribute("aria-current");
    });
    heading.setAttribute("tabindex","-1");
    if(focus)heading.focus({preventScroll:true});
    heading.scrollIntoView({block:"start",behavior:"instant"});
    return true;
  }
  function render(focus=false) {
    window.CudaTerms?.close(false);
    const r=route(), content=$("content");
    if(r.page==="study"){
      content.innerHTML=microStudy(r.item);
      $("micro-complete").onclick=()=>{state.studyDone[r.item.id]=!studyDone(r.item);persist();sidebar();const button=$("micro-complete");button.setAttribute("aria-pressed",String(studyDone(r.item)));button.classList.toggle("done",studyDone(r.item));button.textContent=studyDone(r.item)?"✓ Пройден":"□ Отметить пройденным";toast(studyDone(r.item)?"Урок отмечен как пройденный":"Отметка снята")};
      document.title=r.item.title+" · Compute Atlas";
    }else if(r.page==="reference"){
      content.innerHTML='<div class="breadcrumb"><a href="#home">← К коротким урокам</a></div>'+reference();document.title="Справочник · Compute Atlas";
    }else if(r.page==="lesson"){content.innerHTML=lesson(r);const l=r.lesson;
      $("complete").onclick=()=>{state.done[l.id]=!state.done[l.id];persist();sidebar();const button=$("complete");button.classList.toggle("done",hasDone(l));button.setAttribute("aria-pressed",String(hasDone(l)));button.textContent=hasDone(l)?"✓ Пройден":"□ Отметить пройденным";toast(hasDone(l)?"Урок отмечен как пройденный":"Отметка снята")};
      if(r.section==="quiz")quiz(l);
      document.title=l.title+" · Compute Atlas";
    }else if(r.page==="doc"){
      const activeLesson=byId[state.last],saved=activeLesson?savedPosition(activeLesson):null;
      const glossaryStudy=r.doc.id==="GLOSSARY.md"?studyById[state.studyLast]:null;
      const back=glossaryStudy?'<a class="button" href="'+studyHref(glossaryStudy.id)+'">← Вернуться к текущему уроку</a>':activeLesson&&saved?'<a class="button" href="'+lessonHref(activeLesson.id,saved.section,saved.file)+'">← Вернуться к текущему этапу</a>':'<a class="button" href="#home">← К программе</a>';
      if(r.doc.id==="NEURAL_NETWORKS_FROM_ZERO.md"||r.doc.track==="NEURAL_NETWORKS_FROM_ZERO.md"){
        const track="NEURAL_NETWORKS_FROM_ZERO.md", chapters=course.docs.filter(d=>d.track===track), current=r.doc.chapter||0;
        const href=(n)=>docHref(n?chapters[n-1].id:track);
        const previous=current?'<a class="button" href="'+href(current-1)+'">← Назад</a>':'<a class="button" href="#home">← К программе</a>';
        const next=current<chapters.length?'<a class="button primary" href="'+href(current+1)+'">'+(current?"Следующая глава":"Начать с первой главы")+' →</a>':'<a class="button primary" href="'+docHref("TRAINING.md")+'">Обучение LLM →</a>';
        const navigation='<div class="section-actions">'+previous+next+'</div>';
        const toc='<details class="study-track"'+(current?"":" open")+'><summary>Оглавление · '+chapters.length+' глав</summary><ol>'+chapters.map(d=>'<li><a href="'+docHref(d.id)+'"'+(d.chapter===current?' aria-current="page"':'')+'>'+esc(d.title.replace(/^\d+\. /,""))+'</a></li>').join("")+'</ol></details>';
        content.innerHTML='<nav class="breadcrumb"><a href="#home">Курс</a><span>›</span><a href="'+href(0)+'">Нейросети с нуля</a></nav><div class="eyebrow">'+(current?'ГЛАВА '+current+' / '+chapters.length:'ПОШАГОВЫЙ МАРШРУТ')+'</div><h1>'+esc(r.doc.title)+'</h1>'+navigation+toc+'<article class="markdown">'+r.doc.html+'</article><section class="stage-footer">'+navigation+'</section>';
        document.title=r.doc.title+" · Compute Atlas";
      }else{
      const extra=r.doc.id==="GPU_TUNING.md"?'<div class="study-track"><h2>Заключительный практический раздел</h2><p class="hint">После завершения 15 уроков закрепите реальные настройки GPU и распределённые вычисления.</p><div class="section-actions"><a class="button" href="'+lessonHref(lessons.at(-1).id,stagePlan(lessons.at(-1)).at(-1).key)+'">← Последний урок</a>'+(docs["HARDWARE_LABS.md"]?'<a class="button primary" href="'+docHref("HARDWARE_LABS.md")+'">Практические лабораторные →</a>':'<a class="button primary" href="#review">К повторению →</a>')+'</div></div>':r.doc.id==="HARDWARE_LABS.md"?'<div class="study-track"><h2>Закрепите профессиональные навыки</h2><p class="hint">Практические задачи завершают основной учебный маршрут.</p><div class="section-actions"><a class="button" href="'+(docs["GPU_TUNING.md"]?docHref("GPU_TUNING.md"):lessonHref(lessons.at(-1).id,stagePlan(lessons.at(-1)).at(-1).key))+'">← Предыдущая глава</a><a class="button primary" href="#review">К повторению →</a></div></div>':(r.doc.id==="MATH_FROM_ZERO.md"||r.doc.id==="VIDEO_LESSONS.md"||r.doc.id==="GLOSSARY.md")?'<div class="study-track"><h2>Вернуться к учебному маршруту</h2>'+back+'</div>':"";
      content.innerHTML='<nav class="breadcrumb"><a href="#home">Курс</a><span>›</span><span>Материалы</span></nav><div class="eyebrow">СПРАВОЧНЫЕ МАТЕРИАЛЫ</div><h1>'+esc(r.doc.title)+'</h1>'+((r.doc.id==="MATH_FROM_ZERO.md"||r.doc.id==="VIDEO_LESSONS.md"||r.doc.id==="GLOSSARY.md")?'<div class="section-actions" style="margin-bottom:20px">'+back+'</div>':"")+'<article class="markdown">'+r.doc.html+'</article>'+extra;document.title=r.doc.title+" · Compute Atlas";
      }
    }else if(r.page==="review"){
      content.innerHTML=review();$("flash-lesson")?.addEventListener("change",e=>{flashLesson=e.target.value;flashIndex=0;flashShown=false;flash()});$("flash-unknown")?.addEventListener("change",e=>{onlyUnknown=e.target.checked;flashIndex=0;flashShown=false;flash()});flash();document.title="Карточки · Compute Atlas";
    }else{content.innerHTML=home();document.title="Compute Atlas · Атлас вычислений"}
    if(r.page==="home"&&window.CudaPlayground){const actions=content.querySelector(".hero-actions");if(actions){const b=document.createElement("button");b.type="button";b.className="pg-home";b.textContent="▶ Песочница кода";b.onclick=()=>window.CudaPlayground.standalone();actions.append(b)}}
    if(r.page==="home")content.querySelectorAll(".micro-module").forEach(d=>d.addEventListener("toggle",()=>d.open?openModules.add(d.dataset.module):openModules.delete(d.dataset.module)));
    sidebar();enhanceReading(content,r);addCopy();enhanceDiagrams(content);window.ComputeVisuals?.enhance(content);window.CudaTerms?.enhance(content,{skipGlossary:r.doc?.id==="GLOSSARY.md"||r.section==="terms"});setMenu(false);
    renderedBase=routeBase();
    if(!jumpToReadingSection(focus)&&focus){window.scrollTo({top:0,behavior:"instant"});content.focus({preventScroll:true})}
    if(r.lesson&&focus){const panel=content.querySelector(".stage-panel");if(panel)panel.setAttribute("data-focused","true")}
  }
  $("content").addEventListener("click",event=>{
    const toc=event.target.closest(".reading-tree a");
    if(toc&&toc.getAttribute("href")===location.hash){
      event.preventDefault();jumpToReadingSection(true);return;
    }
    const microFinish=event.target.closest("[data-finish-study]");
    if(microFinish&&studyById[microFinish.dataset.finishStudy]&&!event.ctrlKey&&!event.metaKey&&!event.shiftKey&&!event.altKey&&event.button===0){
      state.studyDone[microFinish.dataset.finishStudy]=true;persist();sidebar();return;
    }
    const finish=event.target.closest("[data-finish-lesson]");
    if(!finish||!byId[finish.dataset.finishLesson])return;
    if(event.ctrlKey||event.metaKey||event.shiftKey||event.altKey||event.button!==0)return;
    state.done[finish.dataset.finishLesson]=true;
    persist();
    sidebar();
  });
  window.addEventListener("hashchange",()=>{
    if(location.hash==="#content"){ $("content").focus();return }
    if(routeBase()===renderedBase&&routeSection()&&jumpToReadingSection(true)){window.CudaTerms?.close(false);syncSidebarLocation();return}
    if(routeBase()===renderedBase&&!routeSection()){
      window.CudaTerms?.close(false);
      $("content").querySelectorAll(".reading-tree a[aria-current]").forEach(a=>a.removeAttribute("aria-current"));syncSidebarLocation();
      window.scrollTo({top:0,behavior:"instant"});$("content").focus({preventScroll:true});return
    }
    render(true)
  });
  // Search results and sidebar links close the mobile drawer even if hash is unchanged.
  $("sidebar").addEventListener("click",e=>{
    const a=e.target.closest("a");if(!a)return;
    setMenu(false);
    if(a.classList.contains("sidebar-sub-link")&&a.getAttribute("href")===location.hash){
      e.preventDefault();jumpToReadingSection(true);syncSidebarLocation();
    }
  });
  document.querySelector(".skip").addEventListener("click",e=>{e.preventDefault();$("content").focus();$("content").scrollIntoView()});
  render();
  warmSearch();
})();
