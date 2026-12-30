import { mkdir, copyFile, cp } from 'node:fs/promises';
await mkdir('public/vendor',{recursive:true});
await copyFile('node_modules/@techstark/opencv-js/dist/opencv.js','public/vendor/opencv.js');
await cp('node_modules/@mediapipe/tasks-vision/wasm','public/vendor/mediapipe',{recursive:true});
