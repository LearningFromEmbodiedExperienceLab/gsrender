import { WebGPURenderer } from 'three/webgpu';

export type GPUReport = (message: string) => void;
// Minimal structural types: the installed Three.js declarations don't include
// the browser's experimental WebGPU globals.
interface GPUDeviceHandle {
  features: ReadonlySet<string>;
  limits: { maxStorageBufferBindingSize: number };
  destroy(): void;
  lost: Promise<{ reason: string; message: string }>;
}
interface GPUProvider {
  requestAdapter(options: { featureLevel: string; powerPreference?: 'high-performance' }): Promise<{
    info?: { description?: string; vendor?: string; architecture?: string; device?: string };
    features: ReadonlySet<string>;
    requestDevice(options: { requiredFeatures: string[] }): Promise<GPUDeviceHandle>;
  } | null>;
}
export interface CoreDevice {
  device: GPUDeviceHandle;
  name: string;
}

/** Bypass Three's compatibility-adapter request; this viewer needs core WebGPU. */
export async function requestCoreDevice(gpu: GPUProvider, report: GPUReport): Promise<CoreDevice | null> {
  const requests = [
    { featureLevel: 'core', powerPreference: 'high-performance' as const },
    { featureLevel: 'core' },
  ];
  for (const options of requests) {
    const description = 'powerPreference' in options ? 'core / high-performance' : 'core / browser default';
    try {
      report(`Requesting adapter: ${description}`);
      const adapter = await gpu.requestAdapter(options);
      if (!adapter) { report(`${description}: no adapter returned`); continue; }
      const info = adapter.info;
      const name = info?.description || [info?.vendor, info?.architecture, info?.device].filter(Boolean).join(' ') || 'GPU name unavailable';
      report(`Adapter: ${name}`);
      report(`Features: ${[...adapter.features].join(', ')}`);
      // Requesting all browser-exposed supported features also enables the core
      // feature on compatibility-defaulting implementations, as Three does.
      const device = await adapter.requestDevice({ requiredFeatures: [...adapter.features] });
      if (!device.features.has('core-features-and-limits')) {
        report(`${description}: device lacks core-features-and-limits`);
        device.destroy();
        continue;
      }
      report(`Device created: ${name}; maxStorageBufferBindingSize=${device.limits.maxStorageBufferBindingSize}`);
      return { device, name };
    } catch (error) {
      report(`${description}: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
  return null;
}

export async function initializeRenderer(report: GPUReport) {
  const gpu = (navigator as Navigator & { gpu?: GPUProvider }).gpu;
  report(`Origin: ${location.origin}; secure context: ${isSecureContext}; navigator.gpu: ${!!gpu}`);
  let selected: CoreDevice | null = null;
  if (isSecureContext && gpu) selected = await requestCoreDevice(gpu, report);
  else report('WebGPU needs an available navigator.gpu in a secure context (localhost or HTTPS).');
  // Supplying our device prevents Three.js from making its own adapter request.
  const renderer = selected
    ? new WebGPURenderer({ antialias: false, device: selected.device })
    : new WebGPURenderer({ antialias: false, forceWebGL: true });
  await renderer.init();
  const native = (renderer.backend as typeof renderer.backend & { isWebGPUBackend?: boolean }).isWebGPUBackend === true;
  const label = native ? `WebGPU · ${selected?.name ?? 'GPU'}` : 'WebGL2 fallback · depth unavailable';
  report(`Active renderer: ${label}`);
  if (selected && !native) selected.device.destroy();
  if (selected && native) {
    void selected.device.lost.then(info => {
      if (info.reason !== 'destroyed') report(`WebGPU device lost: ${info.reason}: ${info.message}`);
    });
  }
  return { renderer, label };
}
