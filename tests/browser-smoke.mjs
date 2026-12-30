// Optional local smoke check with Playwright, against a running preview.
// Run with PLAYWRIGHT_MODULE pointing to the installed Playwright module if needed.
import assert from 'node:assert/strict';
import {writeFile} from 'node:fs/promises';
const {chromium}=await import(process.env.PLAYWRIGHT_MODULE||'playwright');
const origin=process.env.TINYAQUA_TEST_URL||'http://127.0.0.1:4179';
const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined,headless:true,args:['--no-sandbox','--disable-gpu','--disable-webgl','--disable-dev-shm-usage']});
const page=await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true});
const errors=[],external=[];
page.on('pageerror',err=>errors.push(err.message));
await page.route('**/*',route=>{
 const u=route.request().url();
 if(u.startsWith(origin+'/')||u.startsWith('data:')||u.startsWith('blob:'))return route.continue();
 external.push(u); return route.abort();
});
try{
 await page.goto(origin,{waitUntil:'networkidle',timeout:60000});
 const start=page.getByRole('button',{name:'TinyAqua Labor starten'});
 if(await start.isVisible())await start.click();
 await page.locator('canvas').first().waitFor({state:'visible',timeout:20000});
 await page.getByTitle('Einzelschritt (1/60s)').click();
 await page.getByTitle('Wasser gleichmäßig hinzufügen (+0,24 m)').click();
 await page.getByTitle('Experiment zurücksetzen').click();
 await page.getByTitle('Einzelschritt (1/60s)').click();
 const dlPromise=page.waitForEvent('download',{timeout:15000});
 await page.getByTitle('3D-Snapshot als PNG herunterladen').click();
 const dl=await dlPromise;
 assert.match(dl.suggestedFilename(),/\.png$/i);
 await dl.saveAs('docs/smoke-cpu-canvas.png');
 await page.getByRole('button',{name:'KI-Lab'}).click();
 const cloud=page.getByRole('button',{name:'Szenario anwenden'});
 assert.equal(await cloud.isDisabled(),true);
 assert.equal(await page.getByRole('button',{name:'3D-Luftbild-Terrain'}).isDisabled(),true);
 await page.getByRole('button',{name:'Labor',exact:true}).click();
 await page.screenshot({path:'docs/smoke-standalone.png'});
 await page.reload({waitUntil:'networkidle',timeout:60000});
 assert.equal(await page.getByRole('button',{name:'TinyAqua Labor starten'}).isVisible(),false,'local preferences persisted');
 assert.deepEqual(errors,[]);
 assert.deepEqual(external,[]);
 await writeFile('docs/browser-smoke-results.json',JSON.stringify({result:'PASS',browser:await browser.version(),graphics:'CPU 2D forced, no physical GPU validation',tested:['boot','canvas','single step','water add','reset','PNG download','cloud generation disabled','local preferences persisted','no unhandled page errors','no external requests in core smoke']},null,2)+'\n');
 console.log('Browser smoke PASS',await browser.version());
}finally{await browser.close();}
