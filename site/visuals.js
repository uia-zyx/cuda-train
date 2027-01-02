/* Compute Atlas: interactive, deterministic, offline educational diagrams. */
(function(root){
  "use strict";
  const x0=56, width=448;
  const scale=n=>x0+width*Math.log10(n);
  function ruler(a,b){
    if(!Number.isFinite(a)||!Number.isFinite(b)||a<1||a>9.9||b<1||b>9.9)throw new RangeError("Choose numbers from 1 to 9.9");
    const product=a*b, decade=product>=10?1:0, index=decade?10:1;
    const shift=width*(Math.log10(a)-decade);
    return {a,b,product,decade,index,shift,aligned:scale(index)+shift,read:scale(b)+shift,mantissa:product/10**decade};
  }
  const pretty=n=>String(Number(n.toFixed(5))).replace(".",",");
  function svg(r,read){
    const labels=[1,2,3,4,5,6,8,10];
    function ticks(shift,y){
      return Array.from({length:91},(_,i)=>1+i/10).map(n=>{
        const x=scale(n)+shift;
        if(x<x0-.001||x>x0+width+.001)return "";
        const major=labels.includes(n);
        return '<path d="M'+x.toFixed(2)+' '+y+'v'+(major?17:7)+'" stroke="currentColor" stroke-width="'+(major?1.7:.6)+'"/>'+
          (major?'<text x="'+x.toFixed(2)+'" y="'+(y+34)+'" text-anchor="middle" font-size="17">'+n+'</text>':"");
      }).join("");
    }
    const a=scale(r.a), mark=r.read;
    return '<svg viewBox="0 0 560 220" role="img" aria-label="Шкала C сдвинута относительно шкалы D; отмечены совмещение '+pretty(r.a)+' и '+(read?pretty(r.mantissa):'ожидаемая точка чтения')+'"><g fill="currentColor" font-family="system-ui,sans-serif">'+
      '<text x="12" y="46" font-size="17" font-weight="700">C</text><text x="12" y="133" font-size="17" font-weight="700">D</text>'+
      '<path d="M'+x0+' 45H'+(x0+width)+'" stroke="currentColor" stroke-width="2"/><path d="M'+x0+' 132H'+(x0+width)+'" stroke="currentColor" stroke-width="2"/>'+
      ticks(r.shift,45)+ticks(0,132)+
      '<path d="M'+a.toFixed(2)+' 22V61 M'+a.toFixed(2)+' 85V149" stroke="var(--visual-one)" stroke-width="2.6" stroke-dasharray="5 4"/><circle cx="'+a.toFixed(2)+'" cy="45" r="5" fill="var(--visual-one)"/><circle cx="'+a.toFixed(2)+'" cy="132" r="5" fill="var(--visual-one)"/>'+
      '<text x="14" y="193" font-size="16" fill="var(--visual-one)">1. Совместили C '+r.index+' и D '+pretty(r.a)+'</text>'+
      (read?'<path d="M'+mark.toFixed(2)+' 22V61 M'+mark.toFixed(2)+' 85V149" stroke="var(--visual-two)" stroke-width="2.6"/><circle cx="'+mark.toFixed(2)+'" cy="45" r="5" fill="var(--visual-two)"/><circle cx="'+mark.toFixed(2)+'" cy="132" r="5" fill="var(--visual-two)"/><text x="14" y="214" font-size="16" fill="var(--visual-two)">2. На C '+pretty(r.b)+' → на D '+pretty(r.mantissa)+'</text>':'')+
      '</g></svg>';
  }
  function mount(figure){
    if(figure.dataset.visualMounted)return;figure.dataset.visualMounted="yes";
    const panel=document.createElement("section");panel.className="visual-lab";panel.setAttribute("aria-label","Интерактивная логарифмическая линейка");
    panel.innerHTML='<h3>Попробуйте сдвинуть линейку</h3><p>Меняйте множители. Шкала C перемещается, D остаётся на месте.</p>'+
      '<div class="visual-inputs"><label>Первое число: <output data-a>2</output><input type="range" min="10" max="99" step="1" value="20" aria-label="Первое число"></label>'+
      '<label>Второе число: <output data-b>3</output><input type="range" min="10" max="99" step="1" value="30" aria-label="Второе число"></label></div>'+
      '<div class="visual-actions"><button type="button" data-step="1">1. Совместить шкалы</button><button type="button" data-step="2">2. Прочитать ответ</button><button type="button" data-reset>Сбросить 2×3</button><button type="button" data-mono aria-pressed="false">Ч/Б</button></div>'+
      '<div class="visual-ruler" data-ruler></div><p class="visual-result" data-result role="status" aria-live="polite"></p>';
    const [a,b]=panel.querySelectorAll("input");let step=2;
    const update=()=>{
      const r=ruler(Number(a.value)/10,Number(b.value)/10);
      panel.querySelector("[data-a]").value=pretty(r.a);panel.querySelector("[data-b]").value=pretty(r.b);
      a.setAttribute("aria-valuetext",pretty(r.a));b.setAttribute("aria-valuetext",pretty(r.b));
      panel.querySelector("[data-ruler]").innerHTML=svg(r,step===2);
      panel.querySelectorAll("[data-step]").forEach(button=>button.setAttribute("aria-pressed",String(Number(button.dataset.step)===step)));
      const overflow=r.decade?" Произведение больше или равно 10: используем правую отметку C=10, а показание D умножаем на 10.":"";
      panel.querySelector("[data-result]").textContent=step===1?
        "Совместили "+r.index+" на C с "+pretty(r.a)+" на D. Теперь найдите "+pretty(r.b)+" на C."+overflow:
        pretty(r.a)+" × "+pretty(r.b)+" = "+pretty(r.product)+". На шкале D читается "+pretty(r.mantissa)+"."+overflow;
    };
    [a,b].forEach(input=>input.addEventListener("input",update));
    panel.querySelectorAll("[data-step]").forEach(button=>button.addEventListener("click",()=>{step=Number(button.dataset.step);update()}));
    panel.querySelector("[data-reset]").addEventListener("click",()=>{a.value=20;b.value=30;step=2;update()});
    const mono=panel.querySelector("[data-mono]");mono.addEventListener("click",()=>{const on=panel.classList.toggle("visual-mono");mono.setAttribute("aria-pressed",String(on));mono.textContent=on?"Цвет":"Ч/Б"});
    figure.after(panel);update();
  }
  const api={ruler,scale,enhance:content=>content.querySelectorAll('[data-visual="slide-rule"]').forEach(mount)};
  if(typeof module!=="undefined"&&module.exports)module.exports=api;else root.ComputeVisuals=api;
})(typeof window==="undefined"?globalThis:window);
