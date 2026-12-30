# Third-party notices and licensing gate

The MIT LICENSE applies to first-party contributions only, subject to the owner confirming rights before publication. No Flow SDK implementation or proprietary Google code is bundled; the standalone adapter is independently implemented. Upstream dependency licenses remain their own. `docs/dependency-inventory.json` records the installed package-lock tree and reported license strings; it is not legal clearance or a bundled third-party license pack. The lock records license metadata; actual license files accompany npm distributions and must be checked separately. Before publishing built artifacts, retain any required copyright, license, NOTICE and attribution files (including transitive components) and check exact redistribution obligations.

Direct dependencies / upstream sources:
- React and React DOM: MIT — https://github.com/react/react
- three: MIT — https://github.com/mrdoob/three.js
- React Three Fiber and Drei: MIT — https://github.com/pmndrs/react-three-fiber and https://github.com/pmndrs/drei
- Lucide: ISC, MIT-derived Feather notices — https://github.com/lucide-icons/lucide/blob/main/LICENSE
- Transformers.js: Apache-2.0 — https://github.com/huggingface/transformers.js
- MediaPipe runtime: Apache-2.0 — https://github.com/google-ai-edge/mediapipe
- OpenCV.js wrapper: Apache-2.0 — https://github.com/TechStark/opencv-js; verify notices on actual OpenCV/WASM payload.
- Depth Anything v2 Small ONNX model: model card Apache-2.0 — https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d; exact weights are fetched on demand, not in this archive.
- MediaPipe hand_landmarker version 1 (float16 model asset): verify the asset-specific license and checksum before public release; runtime license alone is not model clearance. Not included here.

Build tooling licenses are inventoried separately in the lockfile. Original project provenance/third-party snippets and AI-generated contributions still require owner review; no blanket claim of exclusive copyright, final licensing clearance, or rights transfer.

Lockfile review findings: optional Sharp/libvips platform packages report LGPL-3.0-or-later (some combined with Apache-2.0/MIT); build-only Lightning CSS packages report MPL-2.0. These are not relicensed MIT. The separate GitHub source candidate includes no installed dependencies or compiled binaries; redistribution of a built artifact needs a package/file-specific license and notices review. The only UNKNOWN entry in the lock metadata, webgl-constants@1.1.1, has an installed MIT LICENSE (Copyright 2019 Tim van Scherpenzeel). This verification is recorded separately rather than silently changing the lock.
