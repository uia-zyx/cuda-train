// Optional real-browser test: python3 site/build.py; node site/test_diagram_browser.cjs
// Requires Playwright + pngjs and Chromium (CHROMIUM env can select executable).
const { chromium } = require('playwright');
const { PNG } = require('pngjs');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const root = path.resolve(process.env.COURSE_DIST || path.join(__dirname, 'dist'));
const data = JSON.parse(fs.readFileSync(path.join(root, 'data.js'), 'utf8').replace(/^window.COURSE=/, '').trim().replace(/;$/, ''));
const rounding = data.curriculum.find(x => x.html.includes('math-basic-rounding.svg'));
const monochrome = data.curriculum.find(x => x.html.includes('cpp-clarity-array.svg'));
assert(rounding && monochrome);
const url = pathToFileURL(path.join(root, 'index.html')).href;
function countPixels(buffer) {
  const png = PNG.sync.read(buffer);
  let chromatic = 0, blue = 0, orange = 0;
  for(let i=0;i<png.data.length;i+=4) {
    const [r,g,b,a] = png.data.subarray(i,i+4);
    if(a > 200 && Math.max(r,g,b)-Math.min(r,g,b)>15) chromatic++;
    if(a > 200 && b-r>55 && b-g>25) blue++;
    if(a > 200 && r-b>55 && r-g>25) orange++;
  }
  return {chromatic,blue,orange};
}
(async()=>{
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM || '/usr/bin/chromium', args:['--no-sandbox','--disable-gpu']});
  try {
    for (const [width,theme] of [[1440,'light'],[390,'dark'],[320,'light']]) {
      const page = await browser.newPage({viewport:{width,height:900},colorScheme:theme});
      const errors = [];page.on('pageerror', e => errors.push(String(e)));
      await page.goto(url+'#study/'+rounding.id);
      const diagram=page.locator('.diagram').filter({has:page.locator('img[src*="math-basic-rounding.svg"]')}).first();
      const img=diagram.locator('img'), button=diagram.locator('.diagram-colour-toggle');
      await button.waitFor();await img.scrollIntoViewIfNeeded();
      await img.evaluate(el=>el.decode());
      assert.equal(await page.locator('html').getAttribute('data-theme'),theme);
      assert.equal(await button.textContent(),'Чёрно-белый режим');
      const color=await img.screenshot();const c=countPixels(color);
      assert(c.blue>15&&c.orange>15,JSON.stringify(c));
      await button.click();
      assert.equal(await button.textContent(),'Показать цвета');
      assert.equal(await button.getAttribute('aria-pressed'),'true');
      assert.match(await img.evaluate(el=>getComputedStyle(el).filter),/grayscale\(1\)/);
      const mono=await img.screenshot();const m=countPixels(mono);
      assert(m.chromatic===0,JSON.stringify(m));
      assert(!color.equals(mono));
      await button.click();assert.equal(await button.getAttribute('aria-pressed'),'false');
      const restored=await img.screenshot();assert.equal(countPixels(restored).chromatic,c.chromatic);
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
      // Actual browser images can be retained as evidence outside the checkout.
      if(process.env.DIAGRAM_EVIDENCE) {
        fs.mkdirSync(process.env.DIAGRAM_EVIDENCE,{recursive:true});
        fs.writeFileSync(path.join(process.env.DIAGRAM_EVIDENCE,`rounding-${width}-${theme}-colour.png`),color);
        fs.writeFileSync(path.join(process.env.DIAGRAM_EVIDENCE,`rounding-${width}-${theme}-mono.png`),mono);
      }
      await page.goto(url+'#study/'+monochrome.id);
      const neutral=page.locator('.diagram').filter({has:page.locator('img[src*="cpp-clarity-array.svg"]')}).first();
      await neutral.locator('img').waitFor();
      assert.equal(await neutral.getAttribute('data-diagram-colour'),'no');
      assert.equal(await neutral.locator('.diagram-colour-toggle').count(),0);
      assert.equal(errors.length,0,errors.join('\n'));
      await page.close();console.log(`${width}px ${theme}: colour ${JSON.stringify(c)}, B/W ${JSON.stringify(m)}, restored, no fake toggle PASS`);
    }
  } finally { await browser.close(); }
})().catch(err=>{console.error(err);process.exit(1)});
