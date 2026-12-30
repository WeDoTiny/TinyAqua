// Separate scientific release gate. Deliberately fails while the original failed checks remain.
import {spawnSync} from 'node:child_process';
const r=spawnSync(process.execPath,['--experimental-transform-types','tests/verify-core.mjs'],{encoding:'utf8',maxBuffer:10*1024*1024});
if(r.status!==0){console.error(r.stderr);process.exit(1);}
const results=JSON.parse(r.stdout);
let failures=0;
for(const [suite,value] of Object.entries(results.suites)){if(value.error){failures++;console.error(suite,value.error);}else{failures+=value.total-value.passed;console.error(suite,`${value.passed}/${value.total}`);}}
if(failures){console.error('Scientific release: NO-GO;',failures,'failed tests');process.exit(1);}
