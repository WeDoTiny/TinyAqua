import React, { useCallback, useEffect, useState } from 'react';
import {
  probeWebGL2Available,
  probeWebGPUCapabilities,
  type WebGPUProbeResult,
} from '../services/webgpuRenderer';
import { WaterViewport3D, type WaterViewport3DProps } from './WaterViewport3D';
import { WebGPUViewport3D } from './WebGPUViewport3D';
import { CpuViewport2D } from './CpuViewport2D';
import type {
  ActiveGraphicsBackend,
  GpuRuntimeDiagnostics,
  GraphicsSettings,
} from '../types';

type WebGLErrorBoundaryProps = {
  onError: (reason: string) => void;
  children: React.ReactNode;
};

type WebGLErrorBoundaryState = {
  hasError: boolean;
};

class WebGLErrorBoundary extends React.Component<
  WebGLErrorBoundaryProps,
  WebGLErrorBoundaryState
> {
  public state: WebGLErrorBoundaryState = { hasError: false };

  public static getDerivedStateFromError(): WebGLErrorBoundaryState {
    return { hasError: true };
  }

  public componentDidCatch(error: Error): void {
    this.props.onError(
      error?.message || 'WebGL2-Kontext konnte nicht initialisiert werden',
    );
  }

  public render(): React.ReactNode {
    if (this.state.hasError) return null;
    return this.props.children;
  }
}

export type ViewportRouterProps = WaterViewport3DProps & {
  graphics: GraphicsSettings;
  onDiagnostics: (diag: GpuRuntimeDiagnostics) => void;
};

export const ViewportRouter: React.FC<ViewportRouterProps> = React.memo(({
  graphics,
  onDiagnostics,
  ...viewportProps
}) => {
  const [probed, setProbed] = useState(false);
  const [webgpuProbe, setWebgpuProbe] = useState<WebGPUProbeResult | null>(null);
  const [webgl2Info, setWebgl2Info] = useState<{
    available: boolean;
    maxTextureSize: number;
    renderer: string;
  }>({ available: false, maxTextureSize: 0, renderer: 'n/a' });
  const [runtimeWebgpuFailed, setRuntimeWebgpuFailed] = useState<string | null>(null);
  const [runtimeWebglFailed, setRuntimeWebglFailed] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const [wgpu, wgl2] = await Promise.all([
        probeWebGPUCapabilities(),
        Promise.resolve(probeWebGL2Available()),
      ]);
      if (cancelled) return;
      setWebgpuProbe(wgpu);
      setWebgl2Info(wgl2);
      setProbed(true);
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Reset runtime failure flags when user explicitly switches backend preference
  useEffect(() => {
    setRuntimeWebgpuFailed(null);
    setRuntimeWebglFailed(null);
  }, [graphics.backendPreference]);

  const handleWebgpuFallback = useCallback((reason: string) => {
    setRuntimeWebgpuFailed(reason);
  }, []);

  const handleWebglFallback = useCallback((reason: string) => {
    setRuntimeWebglFailed(reason);
  }, []);

  // Determine effective backend
  const webgpuReady = Boolean(webgpuProbe?.available && !runtimeWebgpuFailed);
  const webgl2Ready = Boolean(webgl2Info.available && !runtimeWebglFailed);

  let activeBackend: ActiveGraphicsBackend = 'cpu2d';
  let fallbackReason: string | null = null;

  if (graphics.backendPreference === 'cpu2d') {
    activeBackend = 'cpu2d';
    fallbackReason = 'CPU-2D manuell gewählt';
  } else if (graphics.backendPreference === 'webgl2') {
    if (webgl2Ready) {
      activeBackend = 'webgl2';
      fallbackReason = 'WebGL2 manuell gewählt';
    } else {
      activeBackend = 'cpu2d';
      fallbackReason = runtimeWebglFailed ?? 'WebGL2-Kontext nicht verfügbar';
    }
  } else if (graphics.backendPreference === 'webgpu') {
    if (webgpuReady) {
      activeBackend = 'webgpu';
    } else if (webgl2Ready) {
      activeBackend = 'webgl2';
      fallbackReason =
        runtimeWebgpuFailed ?? webgpuProbe?.reason ?? 'WebGPU nicht verfügbar → WebGL2-Fallback';
    } else {
      activeBackend = 'cpu2d';
      fallbackReason =
        runtimeWebgpuFailed ??
        webgpuProbe?.reason ??
        'Weder WebGPU noch WebGL2 verfügbar';
    }
  } else {
    // 'auto': WebGPU -> WebGL2 -> CPU-2D
    if (webgpuReady) {
      activeBackend = 'webgpu';
    } else if (webgl2Ready) {
      activeBackend = 'webgl2';
      fallbackReason =
        runtimeWebgpuFailed ?? webgpuProbe?.reason ?? 'WebGPU nicht verfügbar → WebGL2-Fallback';
    } else {
      activeBackend = 'cpu2d';
      fallbackReason =
        runtimeWebglFailed ??
        runtimeWebgpuFailed ??
        webgpuProbe?.reason ??
        'Kein WebGPU/WebGL2-Kontext verfügbar';
    }
  }

  // Publish honest diagnostics when running in WebGL2 fallback mode
  useEffect(() => {
    if (!probed || activeBackend !== 'webgl2') return;
    onDiagnostics({
      activeBackend: 'webgl2',
      webgpuAvailable: Boolean(webgpuProbe?.available),
      webgl2Available: true,
      adapterName: webgl2Info.renderer,
      adapterVendor: 'WebGL2',
      adapterArch: 'Three.js R3F',
      maxTextureDimension2D: webgl2Info.maxTextureSize,
      maxBufferSizeMb: 0,
      features: ['webgl2'],
      timestampQuerySupported: false,
      pipelineStatus: graphics.backendPreference === 'webgl2' ? 'ok' : 'fallback',
      fallbackReason,
      renderWidth: viewportProps.canvasRef.current?.width ?? 0,
      renderHeight: viewportProps.canvasRef.current?.height ?? 0,
      renderScaleActual: 1,
      renderCpuMs: 0,
      renderGpuMs: null,
      frameMs: 0,
      fps: 0,
      drawCalls: 0,
      gpuMemoryEstimateKb: 0,
    });
  }, [
    activeBackend,
    fallbackReason,
    graphics.backendPreference,
    onDiagnostics,
    probed,
    viewportProps.canvasRef,
    webgl2Info.maxTextureSize,
    webgl2Info.renderer,
    webgpuProbe?.available,
  ]);

  if (!probed) {
    return (
      <div className="w-full h-full flex items-center justify-center bg-slate-950 text-xs text-slate-400">
        Prüfe WebGPU / WebGL2 Hardware-Fähigkeiten…
      </div>
    );
  }

  if (activeBackend === 'webgpu' && webgpuProbe) {
    return (
      <WebGPUViewport3D
        canvasRef={viewportProps.canvasRef}
        renderBeforeCaptureRef={viewportProps.renderBeforeCaptureRef}
        engineRef={viewportProps.engineRef}
        config={viewportProps.config}
        graphics={graphics}
        probeResult={webgpuProbe}
        webgl2Available={webgl2Info.available}
        isPlaying={viewportProps.isPlaying}
        stepSignal={viewportProps.stepSignal}
        toolMode={viewportProps.toolMode}
        probePos={viewportProps.probePos}
        onProbeSelect={viewportProps.onProbeSelect}
        onTelemetry={viewportProps.onTelemetry}
        onDiagnostics={onDiagnostics}
        onFallback={handleWebgpuFallback}
        terrainRaise={viewportProps.terrainRaise}
        onObstaclesChanged={viewportProps.onObstaclesChanged}
        onTiltChange={viewportProps.onTiltChange}
        cameraPreset={viewportProps.cameraPreset}
        cameraPresetNonce={viewportProps.cameraPresetNonce}
      />
    );
  }

  if (activeBackend === 'webgl2') {
    return (
      <WebGLErrorBoundary onError={handleWebglFallback}>
        <WaterViewport3D {...viewportProps} toneMapping={graphics.toneMapping} />
      </WebGLErrorBoundary>
    );
  }

  return (
    <CpuViewport2D
      canvasRef={viewportProps.canvasRef}
      engineRef={viewportProps.engineRef}
      config={viewportProps.config}
      isPlaying={viewportProps.isPlaying}
      stepSignal={viewportProps.stepSignal}
      toolMode={viewportProps.toolMode}
      probePos={viewportProps.probePos}
      onProbeSelect={viewportProps.onProbeSelect}
      onTelemetry={viewportProps.onTelemetry}
      onDiagnostics={onDiagnostics}
      fallbackReason={fallbackReason}
      terrainRaise={viewportProps.terrainRaise}
      onObstaclesChanged={viewportProps.onObstaclesChanged}
    />
  );
});
