import { normalizeTrajectoryName } from './trajectory';

export const DEFAULT_VIDEO_FPS = 30;
export const DEFAULT_VIDEO_SPEED = 1;
export const MAX_VIDEO_FRAMES = 36_000;

export function videoFrameCount(duration: number, fps: number, speed: number) {
  if (!(duration >= 0) || !Number.isFinite(duration)) throw new Error('Invalid trajectory duration');
  if (!(fps > 0) || !Number.isFinite(fps)) throw new Error('FPS must be positive');
  if (!(speed > 0) || !Number.isFinite(speed)) throw new Error('Speed must be positive');
  const count = Math.max(1, Math.round(duration * fps / speed));
  if (count > MAX_VIDEO_FRAMES) throw new Error(`Video would be ${count} frames; raise speed or lower FPS (max ${MAX_VIDEO_FRAMES})`);
  return count;
}

export function trajectoryTimeAtFrame(index: number, fps: number, speed: number, duration: number) {
  return Math.min(duration, Math.max(0, index * speed / fps));
}

export function pickRecorderMime(supported = (type: string) => typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(type)) {
  return ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4;codecs=avc1.42E01E', 'video/mp4']
    .find(type => supported(type)) ?? '';
}

export function videoExtension(mime: string) {
  return mime.includes('mp4') ? 'mp4' : 'webm';
}

export function normalizeVideoName(value: string, mime: string) {
  return normalizeTrajectoryName(value).replace(/\.json$/i, `.${videoExtension(mime)}`);
}

export async function recordCanvasVideo(options: {
  canvas: HTMLCanvasElement;
  fps: number;
  frameCount: number;
  mimeType: string;
  draw: (index: number) => void | Promise<void>;
  cancelled: () => boolean;
}) {
  if (typeof MediaRecorder === 'undefined') throw new Error('This browser cannot record canvas video');
  const stream = options.canvas.captureStream(options.fps);
  const track = stream.getVideoTracks()[0] as MediaStreamTrack & { requestFrame?: () => void };
  const recorder = new MediaRecorder(stream, { mimeType: options.mimeType, videoBitsPerSecond: 12_000_000 });
  const chunks: Blob[] = [];
  const finished = new Promise<Blob>((resolve, reject) => {
    recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
    recorder.onerror = () => reject(new Error('Video encoding failed'));
    recorder.onstop = () => {
      stream.getTracks().forEach(item => item.stop());
      resolve(new Blob(chunks, { type: options.mimeType || recorder.mimeType }));
    };
  });
  recorder.start();
  const origin = performance.now();
  try {
    for (let index = 0; index < options.frameCount; index++) {
      if (options.cancelled()) throw new Error('Video recording cancelled');
      await options.draw(index);
      track.requestFrame?.();
      const wait = origin + (index + 1) * 1000 / options.fps - performance.now();
      if (wait > 0) await new Promise(resolve => setTimeout(resolve, wait));
    }
  } finally {
    if (recorder.state !== 'inactive') recorder.stop();
  }
  return finished;
}
