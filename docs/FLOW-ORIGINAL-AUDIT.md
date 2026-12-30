# TinyAqua — Private release audit (preliminary)
Date: 2026-12-30. Scope: prior independent hosted preview and sampled source checks, current Flow R0.5c reported results.

## Open release gates
- Product reference validation: 14/15; the dam-break-front test remains failed. Do not claim exact water physics.
- Isolated HydroWitness R0.5c: reported 12/13, with six new adversarial subchecks passing. Old C5 gate remains failed; causal resolution reported separately. R0.4c has 6/10, not universal certification. Do not integrate the research candidate into production solely on these counts.
- Corrected earlier wave-speed issue confirmed in current original source: services/waterEngine.ts:2481 computes sqrt(g * max(0.001, avgDepth)). This is a mean-depth shallow-water estimate, not the dam-break front speed.
- CPU fallback previously ran. Actual WebGPU adapter/runtime and RTX 4080 4K frame time remain unverified; no simulated performance figures.
- A faithful private source archive is now available. No standalone manifest, lockfile, reproducible GUI build or complete dependency notice inventory exists in the export.

## Release gate
NO-GO pending a faithful private source export, independent build, tests including failed reference cases, real renderer validation, credential audit and licensing review.

## Independent follow-up
- Downloaded JSON: 1,363,419 bytes, SHA-256 91123d03ad9e2a70727a212164bbedd5c9b5bf7851e911d79af1c0f160831012 matches Flow. All 34 visible files or visible prefixes matched independently; 35th file metadata.json was not shown in code editor. Original archive includes full files beyond the visible 2,000-line cap. Flow original-state restoration verified by exact visible file list and App.tsx prefix fingerprint.
- Literal credential/token patterns: zero hits across all 35 files. Found an external script loader, not a credential. This is limited screening, not a comprehensive vulnerability assessment.
- Independently ran the original CPU reference suites; all five suite counts match Flow. See verify-core.mjs and core-test-results.json (including every measurement):
  - product: 14/15; failed cases: VAL-RITTER-DAM.
  - R0.2b: 15/15; failed cases: none.
  - R0.3: 14/14; failed cases: none.
  - R0.4c: 6/10; failed cases: R04-TRANSIENT-OBLIQUE, R04-AMBIGUOUS-UNBESTIMMT, R04A-BOUNDARY-LAYER-STUDY, R04B-COUNTEREXAMPLES.
  - R0.5c: 12/13; failed cases: R05-C5-MULTI-SWITCH-AND-REJECTED-ENERGY.
- Product Ritter result: 2.55 m/s against analytical 7.41 m/s; gate remains failed. R0.5c still fails the original C5 gate. R0.4c has four failed checks. These are not hidden by freezing or retuning thresholds.
- Science caution: compare equivalent wet-depth thresholds and initial/boundary conditions. Numerical references are not experimental data.
- Security/reproducibility: App.tsx:222–225 preloads AI resources automatically; services/localAiService.ts:168, 299–326 loads OpenCV JS from jsDelivr without an observed integrity attribute; :479–481 uses external MediaPipe WASM/model resources, including a mutable latest model URL. Pin verified artifacts and versions, make AI downloads intentional, preserve applicable notices and document network use before release.
- Actual CPU canvas screenshot included; WebGPU not verified.
