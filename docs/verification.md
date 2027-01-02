# Verification — 2026-12-30
Environment: Linux, Node 24.24.0, npm 11.21.3.

- Exact lockfile, clean npm ci --ignore-scripts from locally populated npm cache: PASS.
- TypeScript strict typecheck: PASS. Original optional R0.4 report detail type corrected without runtime modification.
- Production Vite 8.4.6 build: PASS. Build emitted large-bundle warnings; not a measured browser performance result.
- Vite preview HTTP smoke: PASS. Root HTML, JS (2,348,298 bytes in tested revision), CSS (53,337 bytes) and OpenCV asset (10,872,779 bytes) served HTTP 200 on loopback.
- Browser smoke: BLOCKED (Chromium executable absent; independent cloud browser connection refused). No actual standalone GUI interaction or physical GPU is claimed.
- Node CPU suite regression baseline: PASS, exact 61/67 computed results; failed identifiers match two independently executed original-source runs.
- Scientific release gate: NO-GO, six failed tests. The release checker intentionally fails separately.
- npm audit --omit=dev and npm audit (all): executed, registry returned zero advisories at this check; not a security certification.
- Source credential-pattern scan: 38 files, zero literal signature matches, not a comprehensive vulnerability assessment.
- Third-party licensing: lock inventory 213 entries (including optional platform-specific); webgl-constants MIT verified locally; LGPL/MPL transitive metadata recorded; exact model licensing/asset provenance and owner rights still require review.
- Vite dev HTTP smoke: PASS (root HTML and transformed src/main.tsx served from loopback).
- Bounded persisted state checks: 11/11 pass, including hostile allocation parameters; only standalone persistence validator changed.

# Verification Update — 2026-12-31

- TypeScript strict typecheck (`npm run lint` / `tsc --noEmit`): PASS (0 errors).
- Production Vite 8.4.6 build (`npm run build`): PASS.
- Deterministic unit tests (`npx tsx --test src/services/*.test.ts` covering `localScenarioParser`, `crossSectionSampler`, `ritterLabHelper`): PASS (6/6).
- Bounded persisted state checks (`npm run test:storage`): PASS (11/11).
- Headless Chromium interactive verification (Playwright on SwiftShader software WebGL, desktop 1440×900 and mobile 390×844): PASS (0 console errors; verified 3D viewport rendering, live X/Z cross-section drawer, camera presets, cinema mode, interactive 1D Ritter comparator & HydroWitness suite runner, offline scenario parser + procedural 3D relief, local PBR photo buttons, and non-overlapping HUD layout). No hardware GPU/WebGPU benchmark is claimed.
- Scientific release gate (`npm run test:release`): unchanged **NO-GO** — numerical verification kernels (`validationSuite.ts`, `hydroWitness*.ts`) were not weakened or modified.

