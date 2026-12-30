import { registerHooks } from 'node:module';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import assert from 'node:assert/strict';
registerHooks({resolve(specifier,ctx,next){if(specifier.startsWith('.')&&ctx.parentURL){let u=new URL(specifier,ctx.parentURL);if(!existsSync(fileURLToPath(u))&&existsSync(fileURLToPath(new URL(u.href+'.ts'))))return next(u.href+'.ts',ctx);}return next(specifier,ctx);}});
const {DEFAULT_PERSISTED_STATE:d,DEFAULT_GRAPHICS_SETTINGS:g,isValidPersistedState:v}=await import('../src/constants.ts');
assert.equal(v(structuredClone(d)),true);
for (const patch of [{gridSize:99999},{gridSize:63},{particleCount:10000000},{solverMode:'unknown'},{renderMode:'unknown'},{gravity:NaN},{waterDensity:Infinity},{seed:-123}]){
 const state={...structuredClone(d),config:{...d.config,...patch}};
 assert.equal(v(state),false,JSON.stringify(patch));
}
assert.equal(v({...structuredClone(d),graphics:{...g,renderScale:50000}}),false);
assert.equal(v({...structuredClone(d),customScenarios:[{config:{...d.config,particleCount:99999999}}]}),false);
console.log('11 persistence validation checks passed');
