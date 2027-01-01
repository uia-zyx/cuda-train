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
  const lessonHref = (id, tab = "theory", file = "") => "#lesson/" + encodeURIComponent(id) + "/" + encodeURIComponent(tab) + (file ? "/" + encodeURIComponent(file) : "");
  const docHref = id => "#doc/" + id.split("/").map(encodeURIComponent).join("/");
  const num = n => String(n).padStart(2, "0");
  const KEY = "cuda-train:v1";
  function load() {
    try {
      const o = JSON.parse(localStorage.getItem(KEY) || "{}");
      return {done: o.done && typeof o.done === "object" ? o.done : {}, scores: o.scores && typeof o.scores === "object" ? o.scores : {}, known: o.known && typeof o.known === "object" ? o.known : {}, theme: ["light","dark"].includes(o.theme) ? o.theme : null, last: typeof o.last === "string" ? o.last : ""};
    } catch { return {done:{},scores:{},known:{},theme:null,last:""}; }
  }
  const state = load();
  const persist = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch {} };
  const phases = [["01–03 · Фундамент",1,3],["04–08 · GPU-архитектура",4,8],["09–11 · Математика и машинное обучение",9,11],["12–15 · Инженерная практика",12,15]];
  const lessons = course.lessons;
  const byId = Object.fromEntries(lessons.map(l => [l.id,l]));
  const docs = Object.fromEntries(course.docs.map(d => [d.id,d]));
  const allQuestions = lessons.flatMap(l => l.quiz.map((q,i) => ({...q,lesson:l,id:l.id+":"+i})));
  const hasDone = l => !!state.done[l.id];
  const countDone = () => lessons.filter(hasDone).length;
  const totalExamples = lessons.reduce((n,l) => n + l.code.filter(c => c.name !== "Makefile").length, 0);
  const totalQuestions = allQuestions.length;
  const theme = state.theme || (matchMedia("(prefers-color-scheme: light)").matches ? "light":"dark");
  const route = () => {
    try {
      const parts = location.hash.slice(1).split("/").map(decodeURIComponent);
      if (parts[0] === "lesson" && byId[parts[1]]) return {page:"lesson",lesson:byId[parts[1]],section:parts[2]||"theory",file:parts[3]||""};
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
    $("lesson-nav").innerHTML = phases.map(([label,a,b])=>{
      const list=lessons.filter(l=>a<=l.number&&l.number<=b);
      if(!list.length)return "";
      return '<div class="nav-label">'+esc(label)+'</div>'+list.map(l=>'<a class="nav-lesson'+(r.lesson?.id===l.id?' active':'')+'" href="'+lessonHref(l.id)+'"'+(r.lesson?.id===l.id?' aria-current="page"':'')+'><span class="nav-index">'+num(l.number)+'</span><span>'+esc(l.title)+'</span><span class="nav-done" aria-label="'+(hasDone(l)?"Пройдено":"")+'">'+(hasDone(l)?"✓":"")+'</span></a>').join("");
    }).join("");
    $("doc-nav").innerHTML=course.docs.filter(d=>d.id!=="README.md").map(d=>'<a class="resource-link'+(r.doc?.id===d.id?' active':'')+'" href="'+docHref(d.id)+'">'+esc(d.title)+' <span>↗</span></a>').join("");
    const n=countDone();
    $("progress-count").textContent=n+" / "+lessons.length;
    $("progress-total").max=lessons.length;
    $("progress-total").value=n;
    $("progress-note").textContent=n===lessons.length?"Все уроки отмечены":n?Math.floor(n/lessons.length*100)+"% курса пройдено":"Отметьте пройденные уроки";
    document.querySelectorAll(".top-links a").forEach(a=>a.classList.toggle("active",a.getAttribute("href")===("#"+(r.page==="doc"?"doc/"+r.doc.id:r.page==="review"?"review":"home"))));
  }
  // Full-text search indexes the actual lesson text, code files, and question data.
  const searchable=lessons.flatMap(l=>[
    ...l.sections.map(s=>({title:l.title,meta:s.title,text:s.text,href:lessonHref(l.id,s.key)})),
    ...l.code.map(c=>({title:l.title,meta:c.name,text:c.text,href:lessonHref(l.id,"code",c.name)})),
    ...l.quiz.map(q=>({title:l.title,meta:"Тест",text:q.question+" "+q.options.join(" ")+" "+q.explanation,href:lessonHref(l.id,"quiz")}))
  ]).concat(course.docs.map(d=>({title:d.title,meta:"Материалы",text:d.text,href:docHref(d.id)}))).map(v=>({...v,hay:norm(v.title+" "+v.meta+" "+v.text)}));
  $("search").addEventListener("input",()=>{
    const query=norm($("search").value.trim());
    const container=$("search-results");
    if(!query){container.hidden=true;return}
    const terms=query.split(/\s+/).filter(Boolean);
    const matches=searchable.filter(v=>terms.every(t=>v.hay.includes(t))).slice(0,14);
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
    const metadata=[l.sections.length+" разделов",l.code.filter(c=>c.name!=="Makefile").length+" примеров"];
    if(l.quiz.length)metadata.push(l.quiz.length+" вопросов");
    return '<a class="lesson-card" href="'+lessonHref(l.id)+'"><span class="num">'+num(l.number)+'</span><span><strong>'+esc(l.title)+'</strong><small>'+metadata.join(" · ")+'</small></span><span class="arrow" aria-label="'+(hasDone(l)?"Пройдено":"Открыть урок")+'">'+(hasDone(l)?"✓":"→")+'</span></a>';
  }
  function home() {
    const next=byId[state.last]&&!hasDone(byId[state.last])?byId[state.last]:lessons.find(l=>!hasDone(l))||lessons[0];
    const action=countDone()?"Продолжить обучение":"Начать обучение";
    const links=(ids)=>ids.filter(id=>docs[id]).map(id=>'<a class="button reference-shortcut" href="'+docHref(id)+'">'+esc(docs[id].title)+' ↗</a>').join("");
    const extraLinks=links(["CS_FOUNDATIONS.md","CPP_SYNTAX.md","GLOSSARY.md","RESEARCH.md","JOB_TRACK.md"]);
    const llmLinks=links(["LLM_ENGINEERING.md","QUANTIZATION.md","TRAINING.md","METRICS.md","docker/README.md"]);
    return '<section class="hero"><div><div class="eyebrow">01—'+num(lessons.length)+' / практический курс</div><h1>Путь к <span>GPU-инженерии.</span></h1><p>От первых строк C++ до вычислений на видеокарте, математики, PyTorch, Triton и запуска языковых моделей. Последовательно читайте, практикуйтесь и проверяйте себя.</p><div class="hero-actions"><a class="button primary" href="'+lessonHref(next.id)+'">'+action+' <span>→</span></a><a class="button quiet" href="#doc/PLAN.md">Дорожная карта</a></div></div><div class="hero-graphic" aria-hidden="true">'+Array(16).fill("<span></span>").join("")+'</div></section><div class="stats"><div class="stat"><strong>'+lessons.length+'</strong><span>пошаговых уроков</span></div><div class="stat"><strong>'+totalExamples+'</strong><span>исходников примеров</span></div><div class="stat"><strong>'+totalQuestions+'</strong><span>интерактивных вопросов</span></div></div><div class="section-title"><h2>Учебная программа</h2><span>'+countDone()+' / '+lessons.length+' готово</span></div>'+phases.map(([label,a,b])=>'<section class="phase"><h3>'+esc(label)+'</h3><div class="lesson-grid">'+lessons.filter(l=>a<=l.number&&l.number<=b).map(card).join("")+'</div></section>').join("")+'<div class="section-title" style="margin-top:32px"><h2>Закрепляйте знания</h2></div><div class="hero-actions"><a class="button" href="#review">Карточки повторения →</a><a class="button" href="#doc/INTERVIEW.md">Собеседование →</a><a class="button" href="#doc/projects/README.md">Проекты →</a></div><p class="hint">Теория, задания и примеры доступны на сайте. Для запуска GPU-лабораторных потребуется компьютер с CUDA.</p>'+(extraLinks?'<section class="study-track"><div class="eyebrow">ФУНДАМЕНТ И ПРОФЕССИЯ</div><h2>Информатика, термины и инженерная практика</h2><div class="section-actions">'+extraLinks+'</div></section>':'')+(llmLinks?'<section class="study-track"><div class="eyebrow">ОТДЕЛЬНЫЙ МАРШРУТ</div><h2>Инженер языковых моделей (LLM)</h2><p class="hint">Архитектура, запуск, производительность, метрики и измерения.</p><div class="section-actions">'+llmLinks+'</div></section>':'');
  }
  const sectionName=(l, key)=>l.sections.find(s=>s.key===key)?.title||({code:"Код",quiz:"Тест"}[key])||"Теория";
  const quizSessions=new Map();
  function lesson(r) {
    const l=r.lesson, i=lessons.indexOf(l);
    state.last=l.id; persist();
    const available=l.sections.map(s=>({key:s.key,title:s.title})).concat([{key:"code",title:"Код"},{key:"quiz",title:"Тест"+(l.quiz.length?" · "+l.quiz.length:"")}]);
    const key=available.some(s=>s.key===r.section)?r.section:"theory";
    const top='<nav class="breadcrumb" aria-label="Хлебные крошки"><a href="#home">Курс</a><span>›</span><span>Урок '+num(l.number)+'</span></nav><div class="lesson-top"><div><div class="eyebrow">МОДУЛЬ '+num(l.number)+' / '+num(lessons.length)+'</div><h1>'+esc(l.title)+'</h1></div><button id="complete" class="complete-btn'+(hasDone(l)?" done":"")+'" aria-pressed="'+hasDone(l)+'">'+(hasDone(l)?"✓ Пройден":"□ Отметить пройденным")+'</button></div><p class="lesson-meta">'+l.sections.length+' разделов · '+l.code.length+' файлов'+(state.scores[l.id]?.total?" · лучший тест: "+state.scores[l.id].correct+"/"+state.scores[l.id].total:"")+'</p><nav class="tabs" aria-label="Материалы урока">'+available.map(s=>'<a class="tab'+(key===s.key?" active":"")+'" href="'+lessonHref(l.id,s.key)+'"'+(key===s.key?' aria-current="page"':'')+'>'+esc(s.title)+'</a>').join("")+'</nav>';
    let body="";
    if(key==="code"){
      const file=l.code.find(c=>c.name===r.file)||l.code[0];
      body='<p class="hint">Исходники для изучения и локального запуска. CUDA-код не выполняется в браузере.</p><div class="file-list" aria-label="Файлы примеров">'+l.code.map(c=>'<a class="'+(c===file?"active":"")+'" href="'+lessonHref(l.id,"code",c.name)+'">'+esc(c.name)+'</a>').join("")+'</div>';
      if(l.sections.some(s=>s.key==="code-guide"))body='<aside class="code-guide-jump"><span><strong>Разбор кода</strong><small>Пошаговое объяснение переменных, функций и синтаксиса урока.</small></span><a class="button primary" href="'+lessonHref(l.id,"code-guide")+'">Читать разбор →</a></aside>'+body;
      body+=file?'<div class="code-block"><div class="code-label"><span>'+esc(file.name)+'</span></div><pre><code>'+esc(file.text)+'</code></pre></div><a class="button" href="'+esc(file.source)+'" target="_blank" rel="noopener noreferrer">Открыть на GitHub ↗</a>':'<div class="empty">В этом уроке нет отдельных исходников.</div>';
    }else if(key==="quiz"){
      body='<div id="quiz"></div>';
    }else{
      const s=l.sections.find(s=>s.key===key)||l.sections[0];
      body='<article class="markdown">'+(s?.html||'<p>Материал пока отсутствует.</p>')+'</article>';
    }
    const prev=lessons[i-1],next=lessons[i+1];
    return top+body+'<nav class="lesson-footer" aria-label="Соседние уроки">'+(prev?'<a href="'+lessonHref(prev.id)+'">← '+num(prev.number)+' · '+esc(prev.title)+'</a>':'<a href="#home">← К программе</a>')+(next?'<a href="'+lessonHref(next.id)+'">'+num(next.number)+' · '+esc(next.title)+' →</a>':'<a href="#review">К повторению →</a>')+'</nav>';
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
      $("quiz-restart").onclick=()=>{quizSessions.set(l.id,{idx:0,answers:[]});quiz(l);root.querySelector("h2,button")?.focus()};
      return;
    }
    const q=qs[i], answered=i<s.answers.length, picked=s.answers[i];
    root.innerHTML='<section class="quiz-box"><div class="quiz-status"><span>Вопрос '+(i+1)+' из '+qs.length+'</span><strong>'+score+' верно</strong></div><progress value="'+i+'" max="'+qs.length+'" aria-label="Прогресс теста"></progress><span class="level">'+esc(q.level)+'</span><h2 tabindex="-1" id="quiz-question">'+esc(q.question)+'</h2><div class="quiz-options" aria-label="Варианты ответа">'+q.options.map((o,j)=>'<button data-answer="'+j+'" class="quiz-option'+(answered&&j===q.correct?' correct':answered&&j===picked?' wrong':'')+'"'+(answered?' disabled':'')+'><span class="option-letter">'+String.fromCharCode(65+j)+'</span>'+'<span class="option-text">'+esc(o)+'</span>'+(answered&&j===q.correct?'<span class="answer-state">✓ '+(picked===j?'Ваш верный ответ':'Верный ответ')+'</span>':answered&&j===picked?'<span class="answer-state">× Ваш ответ</span>':'')+'</button>').join("")+'</div>'+(answered?'<div class="quiz-feedback'+(picked!==q.correct?' bad':'')+'" role="status"><strong>'+(picked===q.correct?"Верно!":"Разберём ошибку")+'</strong>'+esc(q.explanation)+'</div><button id="quiz-next" class="primary">'+(i+1===qs.length?"Посмотреть результат":"Следующий вопрос →")+'</button>':'<p class="hint">Выберите один вариант. После ответа появится объяснение.</p>')+'</section>';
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
      const button=document.createElement("button");
      button.type="button";button.className="diagram-colour-toggle";button.textContent="Показать цвета";button.setAttribute("aria-pressed","false");
      button.setAttribute("aria-label","Показать оригинальные цвета схемы");
      caption.replaceChildren(title,button);
      button.addEventListener("click",()=>{
        const colour=diagram.classList.toggle("diagram-colour");
        button.setAttribute("aria-pressed",String(colour));
        button.textContent=colour?"Чёрно-белый режим":"Показать цвета";
        button.setAttribute("aria-label",colour?"Вернуть чёрно-белое изображение схемы":"Показать оригинальные цвета схемы");
      });
    });
  }
  function render(focus=false) {
    const r=route(), content=$("content");
    if(r.page==="lesson"){content.innerHTML=lesson(r);const l=r.lesson;
      $("complete").onclick=()=>{state.done[l.id]=!state.done[l.id];persist();sidebar();const button=$("complete");button.classList.toggle("done",hasDone(l));button.setAttribute("aria-pressed",String(hasDone(l)));button.textContent=hasDone(l)?"✓ Пройден":"□ Отметить пройденным";toast(hasDone(l)?"Урок отмечен как пройденный":"Отметка снята")};
      if(r.section==="quiz")quiz(l);
      document.title=l.title+" · CUDA Train";
    }else if(r.page==="doc"){
      content.innerHTML='<nav class="breadcrumb"><a href="#home">Курс</a><span>›</span><span>Материалы</span></nav><div class="eyebrow">СПРАВОЧНЫЕ МАТЕРИАЛЫ</div><h1>'+esc(r.doc.title)+'</h1><article class="markdown">'+r.doc.html+'</article>';document.title=r.doc.title+" · CUDA Train";
    }else if(r.page==="review"){
      content.innerHTML=review();$("flash-lesson")?.addEventListener("change",e=>{flashLesson=e.target.value;flashIndex=0;flashShown=false;flash()});$("flash-unknown")?.addEventListener("change",e=>{onlyUnknown=e.target.checked;flashIndex=0;flashShown=false;flash()});flash();document.title="Карточки · CUDA Train";
    }else{content.innerHTML=home();document.title="CUDA Train · практический курс"}
    sidebar();addCopy();enhanceDiagrams(content);setMenu(false);
    if(focus){window.scrollTo({top:0,behavior:"instant"});content.focus({preventScroll:true})}
    if(r.lesson){const active=content.querySelector(".tab.active");if(active){const bar=active.parentElement;bar.scrollLeft=Math.max(0,active.offsetLeft-bar.offsetLeft-30)}}
  }
  window.addEventListener("hashchange",()=>{if(location.hash==="#content"){ $("content").focus();return }render(true)});
  // Search results and sidebar links close the mobile drawer even if hash is unchanged.
  $("sidebar").addEventListener("click",e=>{if(e.target.closest("a"))setMenu(false)});
  document.querySelector(".skip").addEventListener("click",e=>{e.preventDefault();$("content").focus();$("content").scrollIntoView()});
  render();
})();
