import React, { useEffect, useMemo, useState } from 'react';
import {
  ArrowRight,
  Check,
  Code2,
  Copy,
  Download,
  FileCode2,
  Package,
  RefreshCw,
  X,
} from 'lucide-react';
import {
  DEFAULT_TRANSLATOR_SNIPPET,
  ENGINE_TARGETS,
  buildZipArchive,
  generateEnginePackage,
  translateWaterShaderCode,
  type ShaderDialect,
  type TargetGameEngine,
} from '../services/gameEngineExporter';
import {
  downloadEngineTextFile,
  downloadEngineZipPackage,
} from '../services/exportService';
import type { TerrainExportSnapshot } from '../services/heightmapCodec';
import type { SimulationConfig } from '../types';

interface GameEngineExportModalProps {
  open: boolean;
  config: SimulationConfig;
  terrainSnapshot?: TerrainExportSnapshot | null;
  onClose: () => void;
  onNotify?: (message: string) => void;
}

type ModalMode = 'package' | 'translator';

const DIALECT_OPTIONS: ReadonlyArray<{
  id: ShaderDialect;
  label: string;
  ext: string;
}> = [
  { id: 'hlsl', label: 'HLSL (Unity / UE5)', ext: '.hlsl' },
  { id: 'godot', label: 'Godot 4 Spatial', ext: '.gdshader' },
  { id: 'wgsl', label: 'WebGPU WGSL', ext: '.wgsl' },
  { id: 'glsl', label: 'GLSL ES 3.00', ext: '.glsl' },
];

export const GameEngineExportModal: React.FC<GameEngineExportModalProps> = ({
  open,
  config,
  terrainSnapshot,
  onClose,
  onNotify,
}) => {
  const [mode, setMode] = useState<ModalMode>('package');
  const [selectedEngine, setSelectedEngine] = useState<TargetGameEngine>('unity');
  const [includePhysics, setIncludePhysics] = useState(true);
  const [includeShader, setIncludeShader] = useState(true);
  const [autoConvertCoords, setAutoConvertCoords] = useState(true);
  const [includeHeightmap, setIncludeHeightmap] = useState(true);
  const [selectedFileId, setSelectedFileId] = useState<string>('');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const [sourceCode, setSourceCode] = useState<string>(DEFAULT_TRANSLATOR_SNIPPET);
  const [targetDialect, setTargetDialect] = useState<ShaderDialect>('hlsl');

  const pkg = useMemo(
    () =>
      generateEnginePackage(
        selectedEngine,
        config,
        {
          includePhysics,
          includeShader,
          autoConvertCoords,
          includeHeightmap,
        },
        undefined,
        terrainSnapshot ?? null,
      ),
    [selectedEngine, config, includePhysics, includeShader, autoConvertCoords, includeHeightmap, terrainSnapshot],
  );

  const activeFile = useMemo(() => {
    return pkg.files.find((f) => f.id === selectedFileId) ?? pkg.files[0];
  }, [pkg.files, selectedFileId]);

  useEffect(() => {
    if (!pkg.files.some((f) => f.id === selectedFileId) && pkg.files.length > 0) {
      setSelectedFileId(pkg.files[0].id);
    }
  }, [pkg.files, selectedFileId]);

  const translated = useMemo(
    () => translateWaterShaderCode(sourceCode, targetDialect),
    [sourceCode, targetDialect],
  );

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const handleCopy = async (text: string, key: string, label: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      onNotify?.(`${label} in die Zwischenablage kopiert`);
      window.setTimeout(() => setCopiedKey((prev) => (prev === key ? null : prev)), 1800);
    } catch {
      onNotify?.('Zwischenablage nicht verfügbar — bitte Datei direkt herunterladen');
    }
  };

  const handleDownloadActiveFile = async () => {
    if (!activeFile) return;
    await downloadEngineTextFile(activeFile.filename, activeFile.content, activeFile.mimeType);
    onNotify?.(`${activeFile.filename} heruntergeladen`);
  };

  const handleDownloadZip = async () => {
    const zipEntries: Array<{ filename: string; content: string | Uint8Array }> = [
      ...pkg.files.map((f) => ({ filename: f.filename, content: f.content })),
      ...pkg.binaryFiles.map((b) => ({ filename: b.filename, content: b.bytes })),
    ];
    const zipBytes = buildZipArchive(zipEntries);
    await downloadEngineZipPackage(pkg.zipFilename, zipBytes);
    onNotify?.(
      `Komplettpaket ${pkg.zipFilename} (${zipEntries.length} Dateien inkl. Heightmaps) heruntergeladen`,
    );
  };

  const handleDownloadTranslated = async () => {
    const meta = DIALECT_OPTIONS.find((d) => d.id === targetDialect) ?? DIALECT_OPTIONS[0];
    const filename = `TinyAqua_WaterShader_Translated${meta.ext}`;
    await downloadEngineTextFile(filename, translated.code, 'text/plain');
    onNotify?.(`${filename} heruntergeladen`);
  };

  const activeCodeLines = activeFile ? activeFile.content.split('\n') : [];

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Game-Engine Code-Export und Übersetzer"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 backdrop-blur-md p-3 sm:p-6"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-5xl h-[86vh] max-h-[820px] flex flex-col rounded-2xl bg-[#07111f]/96 border border-sky-200/15 text-sky-50 shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between gap-4 px-5 py-4 border-b border-sky-200/10 shrink-0">
          <div className="min-w-0">
            <h2
              className="text-base sm:text-lg font-semibold tracking-tight text-white truncate"
              style={{ fontFamily: "'Plus Jakarta Sans', sans-serif" }}
            >
              Game-Engine Export &amp; Code-Übersetzer
            </h2>
            <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-sky-200/65">
              <span>Aktiver Solver: {config.solverMode.toUpperCase()}</span>
              <span aria-hidden="true">·</span>
              <span className="tabular-nums">
                Gitter {config.gridSize}×{config.gridSize}
              </span>
              <span aria-hidden="true">·</span>
              <span className="tabular-nums">g = {config.gravity.toFixed(2)} m/s²</span>
              <span aria-hidden="true">·</span>
              <span className="tabular-nums">T = {config.temperatureC.toFixed(0)} °C</span>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <div className="flex items-center gap-1 p-1 rounded-xl bg-slate-900/90 border border-sky-200/10">
              <button
                type="button"
                onClick={() => setMode('package')}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap cursor-pointer transition-colors ${
                  mode === 'package'
                    ? 'bg-sky-500/25 text-white border border-sky-300/40'
                    : 'text-sky-200/70 hover:text-white'
                }`}
              >
                Engine-Paket
              </button>
              <button
                type="button"
                onClick={() => setMode('translator')}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap cursor-pointer transition-colors ${
                  mode === 'translator'
                    ? 'bg-sky-500/25 text-white border border-sky-300/40'
                    : 'text-sky-200/70 hover:text-white'
                }`}
              >
                Shader-Übersetzer
              </button>
            </div>

            <button
              type="button"
              onClick={onClose}
              aria-label="Export-Fenster schließen"
              className="p-2 rounded-xl text-sky-200/70 hover:text-white hover:bg-sky-300/10 cursor-pointer transition-colors"
            >
              <X size={18} />
            </button>
          </div>
        </div>

        {/* MODE 1: ENGINE PACKAGE GENERATOR */}
        {mode === 'package' && (
          <div className="flex-1 min-h-0 flex flex-col">
            {/* Engine Selector Row */}
            <div className="px-5 pt-4 pb-3 border-b border-sky-200/10 space-y-3 shrink-0">
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                {ENGINE_TARGETS.map((eng) => {
                  const active = selectedEngine === eng.id;
                  return (
                    <button
                      key={eng.id}
                      type="button"
                      onClick={() => setSelectedEngine(eng.id)}
                      className={`text-left px-3 py-2.5 rounded-xl border transition-colors cursor-pointer ${
                        active
                          ? 'bg-sky-500/18 border-sky-300/50 text-white'
                          : 'bg-slate-900/55 border-sky-200/10 text-sky-100/80 hover:border-sky-300/30 hover:bg-slate-900/85'
                      }`}
                    >
                      <div className="text-xs font-semibold truncate">{eng.shortName}</div>
                      <div className="text-[11px] text-sky-200/60 truncate mt-0.5">
                        {eng.languages}
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Automatic Transpiler Bridge Mapping + Options */}
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-2.5 text-xs">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sky-200/75">
                  <span className="text-sky-300 font-medium">Übersetzer aktiv:</span>
                  {pkg.translations.slice(0, 3).map((step, idx) => (
                    <span key={step.category} className="inline-flex items-center gap-1.5">
                      {idx > 0 && <span className="text-sky-200/30">·</span>}
                      <span className="text-sky-100/90">{step.category}:</span>
                      <span className="text-sky-200/65">{step.target}</span>
                    </span>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-4 shrink-0 text-sky-100/80">
                  <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={includePhysics}
                      onChange={(e) => setIncludePhysics(e.target.checked)}
                      className="accent-sky-400"
                    />
                    <span>Physik-Solver</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={includeShader}
                      onChange={(e) => setIncludeShader(e.target.checked)}
                      className="accent-sky-400"
                    />
                    <span>PBR-Shader</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={autoConvertCoords}
                      onChange={(e) => setAutoConvertCoords(e.target.checked)}
                      className="accent-sky-400"
                    />
                    <span>Achsen &amp; Einheiten</span>
                  </label>
                  {terrainSnapshot && (
                    <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={includeHeightmap}
                        onChange={(e) => setIncludeHeightmap(e.target.checked)}
                        className="accent-sky-400"
                      />
                      <span>Terrain (.png + .raw)</span>
                    </label>
                  )}
                </div>
              </div>

              {pkg.terrainPreview && (
                <div className="flex items-center justify-between gap-3 px-3 py-2 rounded-xl bg-slate-900/65 border border-sky-200/10 text-xs">
                  <div className="flex items-center gap-3 min-w-0">
                    <img
                      src={pkg.terrainPreview.previewDataUrl}
                      alt="Aktuelle Gelände- und Damm-Heightmap Vorschau"
                      className="w-10 h-10 rounded-md border border-sky-300/25 object-cover shrink-0 bg-slate-950"
                    />
                    <div className="min-w-0">
                      <div className="text-sky-100 font-medium truncate">
                        Live-Gelände &amp; Dämme im ZIP-Paket enthalten
                      </div>
                      <div className="text-[11px] text-sky-200/65 tabular-nums truncate">
                        heightmap_terrain.png · heightmap_terrain_16bit.raw ·{' '}
                        {pkg.terrainPreview.gridSize}×{pkg.terrainPreview.gridSize} ·{' '}
                        {pkg.terrainPreview.minHeightM.toFixed(2)}–{pkg.terrainPreview.maxHeightM.toFixed(2)} m
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* File Tabs + Export Actions */}
            <div className="px-5 py-2.5 border-b border-sky-200/10 flex flex-wrap lg:flex-nowrap items-center justify-between gap-2 bg-slate-950/40 shrink-0">
              <div className="flex items-center gap-1 overflow-x-auto min-w-0">
                {pkg.files.map((file) => {
                  const active = activeFile?.id === file.id;
                  return (
                    <button
                      key={file.id}
                      type="button"
                      onClick={() => setSelectedFileId(file.id)}
                      className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-[11px] font-medium whitespace-nowrap cursor-pointer transition-colors ${
                        active
                          ? 'bg-sky-400/20 text-white border border-sky-300/40'
                          : 'text-sky-200/70 hover:text-white hover:bg-sky-300/10 border border-transparent'
                      }`}
                    >
                      <FileCode2 size={13} />
                      <span>{file.label}</span>
                    </button>
                  );
                })}
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={() =>
                    activeFile && handleCopy(activeFile.content, activeFile.id, activeFile.filename)
                  }
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-800/90 hover:bg-slate-700 text-sky-100 border border-sky-200/15 cursor-pointer whitespace-nowrap transition-colors"
                >
                  {copiedKey === activeFile?.id ? (
                    <Check size={13} className="text-emerald-300" />
                  ) : (
                    <Copy size={13} />
                  )}
                  <span>{copiedKey === activeFile?.id ? 'Kopiert' : 'Kopieren'}</span>
                </button>
                <button
                  type="button"
                  onClick={handleDownloadActiveFile}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-800/90 hover:bg-slate-700 text-sky-100 border border-sky-200/15 cursor-pointer whitespace-nowrap transition-colors"
                >
                  <Download size={13} />
                  <span>Datei</span>
                </button>
                <button
                  type="button"
                  onClick={handleDownloadZip}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-sky-500 hover:bg-sky-400 text-slate-950 cursor-pointer whitespace-nowrap transition-colors"
                >
                  <Package size={13} />
                  <span>Paket (.zip)</span>
                </button>
              </div>
            </div>

            {/* Code Preview */}
            <div className="flex-1 min-h-0 flex flex-col bg-[#040a14]">
              {activeFile && (
                <div className="px-5 py-1.5 border-b border-sky-200/8 flex items-center justify-between text-[11px] text-sky-200/55 shrink-0">
                  <span style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                    {activeFile.filename}
                  </span>
                  <span className="tabular-nums">
                    {activeCodeLines.length} Zeilen · {(activeFile.content.length / 1024).toFixed(1)} KB
                  </span>
                </div>
              )}
              <div className="flex-1 min-h-0 overflow-auto p-4">
                <pre
                  className="text-xs leading-relaxed text-sky-100/90 whitespace-pre"
                  style={{ fontFamily: "'JetBrains Mono', monospace" }}
                >
                  {activeCodeLines.map((line, i) => (
                    <div key={i} className="flex">
                      <span className="select-none w-10 pr-4 text-right text-sky-300/30 tabular-nums shrink-0">
                        {i + 1}
                      </span>
                      <span className="flex-1">{line || ' '}</span>
                    </div>
                  ))}
                </pre>
              </div>
            </div>
          </div>
        )}

        {/* MODE 2: LIVE SHADER / CODE TRANSLATOR */}
        {mode === 'translator' && (
          <div className="flex-1 min-h-0 flex flex-col">
            <div className="px-5 py-2.5 border-b border-sky-200/10 flex flex-wrap lg:flex-nowrap items-center justify-between gap-2 shrink-0">
              <div className="flex flex-wrap items-center gap-1.5 text-xs">
                <span className="text-sky-200/75 mr-0.5">Ziel:</span>
                {DIALECT_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setTargetDialect(opt.id)}
                    className={`px-2.5 py-1.5 rounded-lg font-medium whitespace-nowrap cursor-pointer transition-colors ${
                      targetDialect === opt.id
                        ? 'bg-sky-500/25 text-white border border-sky-300/45'
                        : 'bg-slate-900/70 text-sky-200/70 hover:text-white border border-sky-200/10'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={() => setSourceCode(DEFAULT_TRANSLATOR_SNIPPET)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-800/90 hover:bg-slate-700 text-sky-100 border border-sky-200/15 cursor-pointer whitespace-nowrap"
                >
                  <RefreshCw size={12} />
                  <span>Beispiel</span>
                </button>
                <button
                  type="button"
                  onClick={() => handleCopy(translated.code, 'translated', 'Übersetzter Shader')}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-800/90 hover:bg-slate-700 text-sky-100 border border-sky-200/15 cursor-pointer whitespace-nowrap"
                >
                  {copiedKey === 'translated' ? (
                    <Check size={13} className="text-emerald-300" />
                  ) : (
                    <Copy size={13} />
                  )}
                  <span>{copiedKey === 'translated' ? 'Kopiert' : 'Kopieren'}</span>
                </button>
                <button
                  type="button"
                  onClick={handleDownloadTranslated}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-sky-500 hover:bg-sky-400 text-slate-950 cursor-pointer whitespace-nowrap"
                >
                  <Download size={13} />
                  <span>Shader laden</span>
                </button>
              </div>
            </div>

            {/* Applied Translation Rules Strip */}
            <div className="px-5 py-2 border-b border-sky-200/10 bg-slate-950/40 text-xs text-sky-200/70 flex flex-wrap items-center gap-x-2 gap-y-1 shrink-0">
              <Code2 size={13} className="text-sky-300 shrink-0" />
              <span className="text-sky-100 font-medium">Übersetzungsregeln:</span>
              {translated.appliedRules.map((rule, idx) => (
                <span key={rule} className="inline-flex items-center gap-1.5">
                  {idx > 0 && <span className="text-sky-200/30">·</span>}
                  <span>{rule}</span>
                </span>
              ))}
            </div>

            {/* Dual-Pane Editor & Translated Output */}
            <div className="flex-1 min-h-0 grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x divide-sky-200/10">
              <div className="flex flex-col min-h-0 bg-[#050c18]">
                <div className="px-4 py-2 border-b border-sky-200/8 text-[11px] text-sky-200/65 flex items-center justify-between shrink-0">
                  <span>Eingabe (GLSL / TinyAqua-Wasser-Shader)</span>
                  <span className="text-sky-300/60">Editierbar</span>
                </div>
                <textarea
                  aria-label="GLSL Ausgangscode zum Übersetzen"
                  value={sourceCode}
                  onChange={(e) => setSourceCode(e.target.value)}
                  spellCheck={false}
                  className="flex-1 min-h-0 w-full resize-none bg-transparent p-4 text-xs leading-relaxed text-sky-100 focus:outline-none"
                  style={{ fontFamily: "'JetBrains Mono', monospace" }}
                />
              </div>

              <div className="flex flex-col min-h-0 bg-[#040a14]">
                <div className="px-4 py-2 border-b border-sky-200/8 text-[11px] text-sky-200/65 flex items-center gap-1.5 shrink-0">
                  <ArrowRight size={12} className="text-sky-300" />
                  <span>
                    Ausgabe (
                    {DIALECT_OPTIONS.find((d) => d.id === targetDialect)?.label ?? targetDialect})
                  </span>
                </div>
                <pre
                  className="flex-1 min-h-0 overflow-auto p-4 text-xs leading-relaxed text-emerald-100/90 whitespace-pre-wrap break-words"
                  style={{ fontFamily: "'JetBrains Mono', monospace" }}
                >
                  {translated.code}
                </pre>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
