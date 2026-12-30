import { registerHooks } from 'node:module';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
registerHooks({resolve(specifier,ctx,next){if(specifier.startsWith('.')&&ctx.parentURL){let u=new URL(specifier,ctx.parentURL);if(!existsSync(fileURLToPath(u))&&existsSync(fileURLToPath(new URL(u.href+'.ts'))))return next(u.href+'.ts',ctx);}return next(specifier,ctx);}});
const suites=[
 ['product','validationSuite','runScientificValidationSuite',[42]],
 ['R0.2b','hydroWitnessValidation','runHydroWitnessR02Suite',[]],
 ['R0.3','hydroWitnessValidation2d','runHydroWitnessR03Suite',[]],
 ['R0.4c','hydroWitnessValidationR04','runHydroWitnessR04Suite',[]],
 ['R0.5c','hydroWitnessValidationR05','runHydroWitnessR05Suite',[]],
];
let output={node:process.version,scope:'Original CPU validation suites; no GPU or physical experiments',suites:{}};
for(const [name,file,fn,args] of suites) {
 const t=performance.now();
 try {
  const mod=await import('../src/services/'+file+'.ts');
  const raw=await mod[fn](...args);
  const items=Array.isArray(raw)?raw:raw.checks;
  output.suites[name]={passed:items.filter(i=>i.passed).length,total:items.length,failures:items.filter(i=>!i.passed).map(i=>({id:i.id,title:i.title,measuredSummary:i.measuredSummary,referenceSummary:i.referenceSummary})),durationMs:performance.now()-t,raw};
 }catch(e){output.suites[name]={error:String(e),durationMs:performance.now()-t};}
 console.error(name,JSON.stringify(Object.fromEntries(Object.entries(output.suites[name]).filter(([k])=>k!=='raw'))));
}
console.log(JSON.stringify(output,(_,v)=>typeof v==='number'&&!Number.isFinite(v)?String(v):v,2));
const expected=JSON.parse((await import('node:fs/promises')).readFile ? await (await import('node:fs/promises')).readFile(new URL('./expected-baseline.json',import.meta.url),'utf8') : '{}');
let match=true;
for (const [key,base] of Object.entries(expected)){
  const current=output.suites[key];
  if(current.error || current.passed!==base.passed || current.total!==base.total || JSON.stringify(current.failures.map(f=>f.id).sort())!==JSON.stringify(base.failures.slice().sort())) { console.error('BASELINE MISMATCH:',key);match=false; }
}
if(!match) process.exitCode=1;
else console.error('Baseline reproduced; known failed science gates are NOT certified.');
