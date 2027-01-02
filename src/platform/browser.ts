/** Standalone browser integration, not the Google Flow SDK. No cloud API calls. */
export type StorageValue = unknown;
type MediaRef = { mediaId: string; mimeType: string; name: string };
type Media = MediaRef & { base64: string };
type DropOptions = { element: { current: HTMLElement | null }; id: string; filter: 'image'; onHoverChange: (hover: boolean) => void; onDrop: (media: MediaRef) => void; onError?: (message: string) => void };
type UploadInput = { base64: string; mimeType: string; name: string; isHidden?: boolean };
const STORAGE_PREFIX = 'wedotiny:tinyaqua:';
const DB = 'wedotiny-tinyaqua-media-v1';
const STORE = 'media';
const MAX_BYTES = 20 * 1024 * 1024;
const IMAGE_TYPES = new Set(['image/png','image/jpeg','image/webp','image/gif','image/avif']);
const rejectCloud = async (..._args: unknown[]): Promise<never> => {
  throw new Error('Nicht verfügbar in der eigenständigen Ausgabe: Google-Flow-KI-Dienst. Lokale Experimente bleiben verfügbar.');
};
function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve,reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: 'mediaId' });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
async function storeMedia(input: UploadInput): Promise<MediaRef> {
  if (!IMAGE_TYPES.has(input.mimeType) || input.base64.length > (MAX_BYTES * 4 / 3 + 4))
    throw new Error('Nur unterstützte Rasterbilder bis 20 MiB.');
  const db = await openDatabase();
  const result = { mediaId: crypto.randomUUID(), mimeType: input.mimeType, name: input.name.slice(0,200) };
  try { await new Promise<void>((resolve,reject) => {
    const tx = db.transaction(STORE,'readwrite');
    tx.objectStore(STORE).put({...result,base64:input.base64});
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error || new Error('Speichern abgebrochen.'));
  }); } finally { db.close(); }
  return result;
}
async function readMedia(mediaId: string): Promise<Media> {
  const db = await openDatabase();
  try { return await new Promise((resolve,reject) => {
    const req = db.transaction(STORE,'readonly').objectStore(STORE).get(mediaId);
    req.onsuccess = () => req.result ? resolve(req.result) : reject(new Error('Lokale Bilddatei nicht gefunden.'));
    req.onerror = () => reject(req.error);
  }); } finally { db.close(); }
}
async function importFile(file: File): Promise<MediaRef> {
  if (!IMAGE_TYPES.has(file.type) || file.size > MAX_BYTES) throw new Error('Nur PNG/JPEG/WebP/GIF/AVIF bis 20 MiB.');
  // Decode before storing, to reject invalid inputs.
  const bitmap = await createImageBitmap(file);
  const pixels=bitmap.width*bitmap.height;
  bitmap.close();
  if (pixels>40_000_000) throw new Error('Bildauflösung zu groß (maximal 40 MP).');
  const data = await new Promise<string>((resolve,reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(',')[1] || '');
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
  return storeMedia({base64:data,mimeType:file.type,name:file.name});
}
function selectMedia(): Promise<MediaRef|null> {
  return new Promise((resolve,reject) => {
    const input=document.createElement('input');
    input.type='file'; input.accept=Array.from(IMAGE_TYPES).join(',');
    input.style.display='none';
    document.body.append(input);
    let done=false;
    const finish=(file?:File)=>{if(done)return;done=true;input.remove();file?importFile(file).then(resolve,reject):resolve(null);};
    input.addEventListener('change',()=>finish(input.files?.[0]),{once:true});
    input.addEventListener('cancel',()=>finish(),{once:true});
    input.click();
  });
}
function registerDropTarget(options:DropOptions) {
  const el=options.element.current;
  if (!el) return () => {};
  const over=(e:DragEvent)=>{if(e.dataTransfer?.types.includes('Files')){e.preventDefault();options.onHoverChange(true);}};
  const leave=()=>options.onHoverChange(false);
  const drop=(e:DragEvent)=>{e.preventDefault();leave();const file=e.dataTransfer?.files[0];if(file)void importFile(file).then(options.onDrop).catch(err=>{const msg=err instanceof Error?err.message:String(err);if(options.onError)options.onError(msg);else console.warn(msg);});};
  el.addEventListener('dragover',over);el.addEventListener('dragleave',leave);el.addEventListener('drop',drop);
  return ()=>{el.removeEventListener('dragover',over);el.removeEventListener('dragleave',leave);el.removeEventListener('drop',drop);};
}
async function cameraVideo(facingMode:'environment'|'user', frameRate=24) {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error('Kamera benötigt HTTPS/localhost und Browser-Unterstützung.');
  const stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:facingMode},frameRate:{ideal:frameRate},width:{ideal:640},height:{ideal:480}},audio:false});
  const video=document.createElement('video');video.muted=true;video.playsInline=true;video.srcObject=stream;
  try { await video.play(); if (!video.videoWidth || !video.videoHeight) throw new Error('Kamera lieferte kein Bild.'); }
  catch(err){stream.getTracks().forEach(t=>t.stop());throw err;}
  return {video,stream};
}
async function capture({facingMode}:{facingMode:'environment'|'user'}) {
  const {video,stream}=await cameraVideo(facingMode);
  try {const canvas=document.createElement('canvas');canvas.width=video.videoWidth;canvas.height=video.videoHeight;canvas.getContext('2d')!.drawImage(video,0,0);return {base64:canvas.toDataURL('image/png').split(',')[1],mimeType:'image/png'};}
  finally {stream.getTracks().forEach(t=>t.stop());video.srcObject=null;}
}
async function streamCamera({facingMode,frameRate=24}:{facingMode:'environment'|'user';frameRate?:number;resolution?:string}) {
  const {video,stream}=await cameraVideo(facingMode,frameRate);
  let frame=0,stopped=false,busy=false,last=0;
  let callback:((frame:{bitmap:ImageBitmap;width:number;height:number})=>void)|undefined;
  const tick=async(now:number)=>{
    if(stopped)return;
    frame=requestAnimationFrame(tick);
    if(busy||!callback||now-last<1000/Math.max(1,frameRate))return;
    busy=true;last=now;
    let bitmap:ImageBitmap|undefined;
    try{bitmap=await createImageBitmap(video);if(!stopped)callback({bitmap,width:bitmap.width,height:bitmap.height});}
    finally{bitmap?.close();busy=false;}
  };
  frame=requestAnimationFrame(tick);
  const stop=async()=>{if(stopped)return;stopped=true;cancelAnimationFrame(frame);stream.getTracks().forEach(t=>t.stop());video.srcObject=null;window.removeEventListener('pagehide',stop);};
  window.addEventListener('pagehide',stop);
  return {onFrame:(cb:typeof callback)=>{callback=cb;},stop};
}
async function download({base64,mimeType,filename}:{base64:string;mimeType:string;filename:string}) {
  const binary=atob(base64), data=Uint8Array.from(binary,c=>c.charCodeAt(0));
  const url=URL.createObjectURL(new Blob([data],{type:mimeType}));
  const anchor=document.createElement('a');anchor.href=url;anchor.download=filename.replace(/[\\/\x00]/g,'_');
  document.body.append(anchor);anchor.click();anchor.remove();
  setTimeout(()=>URL.revokeObjectURL(url),30_000);
  return {isSuccess:true};
}
export const Flow = {
  storage:{async getItem(key:string):Promise<unknown>{const data=localStorage.getItem(STORAGE_PREFIX+key);return data===null?null:JSON.parse(data);},async setItem(key:string,value:unknown){localStorage.setItem(STORAGE_PREFIX+key,JSON.stringify(value));}},
  media:{select:(_input:{filter:'image'})=>selectMedia(),registerDropTarget,async getBase64({mediaId}:{mediaId:string}){const {base64,mimeType}=await readMedia(mediaId);return {base64,mimeType};},async getUrl({mediaId}:{mediaId:string}){const {base64,mimeType}=await readMedia(mediaId);return {url:`data:${mimeType};base64,${base64}`};}},
  upload:storeMedia,
  save:async (input:UploadInput)=>{await download({base64:input.base64,mimeType:input.mimeType,filename:input.name.endsWith('.png')?input.name:input.name+'.png'});return {mediaId:'local-download'};},
  download,
  camera:{capture,stream:streamCamera},
  generate:{image:rejectCloud as (...args:unknown[])=>Promise<{mediaId:string}>,text:rejectCloud as (...args:unknown[])=>Promise<{text:string}>},
};
