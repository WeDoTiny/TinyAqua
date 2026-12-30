# TinyAqua

**Standalone pre-release · HydroWitness R0.5c · scientific release status: NO-GO**

TinyAqua is an experimental browser-based water research laboratory. It preserves the original Flow project's simulation and numerical research kernels. It is not a calibrated hydraulic engineering tool, and it has not been validated against field measurements. The original source export is preserved separately; this candidate adds an independently implemented standalone browser platform.

## Install / run locally

Use Node.js 24 (verified: 24.24.0) and npm. No API credentials, backend service, or Google Flow account are required for the simulation laboratory.

```sh
npm ci --ignore-scripts
npm run dev
```

Open the localhost URL printed by Vite. Browser support: the original supports a CPU 2D fallback. The standalone GUI could not be exercised because the test browser executable was missing / private preview unreachable; no interaction or GPU verification is claimed. The build prepares OpenCV and MediaPipe runtime assets from the pinned npm packages; these are not predownloaded model weights.

Production-build check and local preview:

```sh
npm run typecheck
npm run build
npm run preview
```

Do not open dist/index.html via file://; serve the build with an HTTP server. The source archive deliberately excludes dependency directories, generated build outputs, vendor assets and pretrained weights. Internet access or a populated npm cache is needed for dependency installation; the core simulation does not require network requests after startup.

## Features and standalone capability matrix

| Function | Standalone status |
|---|---|
| Presets, SWE/SPH/PBF/FLIP/APIC/MPM, Gerstner baseline, telemetry | Retained, numerical core suites reproduced |
| HydroWitness isolated experiments | Retained, explicit failed gates remain |
| CPU 2D fallback | Retained original CPU path; standalone GUI interaction verification pending |
| WebGL2 / WebGPU / procedural PBR | Original experimental paths retained; physical GPU and 4K performance not independently verified |
| PNG and report exports | Browser-local download adapter; UI interaction verification pending |
| Preferences, uploaded raster images | Origin-scoped browser storage / IndexedDB; clear site data to delete |
| Camera capture, drag/drop, depth estimators, OpenCV, hand tracking | Local adapter; camera permission required. Optional ML model downloads occur only on deliberate user actions. Full device/AI validation pending |
| Flow-only text/image/PBR AI generation | Clearly disabled. No network substitute and no paid API integration |

## Reproduce the numerical results

```sh
npm test
npm run test:storage
npm run test:release
```

**Important:** npm test checks that the original expected baseline and exact failed-check identifiers remain reproducible. It does NOT certify all tests as passing. npm run test:release exits nonzero while any scientific gate is failed.

| Suite | Passing / total |
|---|---:|
| Product numerical suite | 14/15 |
| HydroWitness R0.2b | 15/15 |
| HydroWitness R0.3 | 14/14 |
| HydroWitness R0.4c | 6/10 |
| HydroWitness R0.5c | 12/13 |
| **Total** | **61/67** |

Independent original runs and ported kernel run matched counts and failed IDs; runtime values fluctuate by hardware. Detailed JSON results: `docs/core-test-results.json`. Product Ritter front remains 2.55 m/s against theoretical 7.41 m/s; reference/threshold/domain mismatch is discussed in `docs/PORTING.md`. These results are not measurements of physical water, nor proof of broad accuracy.

## Security / licensing

The lockfile is pinned and `docs/dependency-inventory.json` records package metadata. Audit outputs are recorded in `docs/npm-audit-*.json`. A package audit does not prove security. Selected raster images and preferences stay local to the browser. Third-party model downloads are intentional user actions only, and the known model identifiers/versions are pinned. Exact source rights and asset redistribution prerequisites remain to be cleared before public release; see SECURITY.md and THIRD_PARTY_NOTICES.md.

MIT is selected for first-party code (LICENSE); dependency and model terms remain distinct. The copyright-holder line must be confirmed by the owner before public release. No proprietary Flow SDK or model weights are distributed.

## Scientific status, screenshots, and limitations

See `docs/FLOW-ORIGINAL-AUDIT.md` and `docs/PORTING.md`. The Flow original CPU snapshot under `docs/flow-cpu-screenshots/` is labeled as historical. The standalone source passed build/typecheck/HTTP smoke, but browser interaction remains blocked; no GPU-rendering benchmark is implied. Real WebGPU/RTX 4080 performance, optional AI modules, camera hardware and broader independent physical validation remain open. No publication or deployment has been performed.
