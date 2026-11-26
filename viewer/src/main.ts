import * as THREE from 'three';
import { initializeRenderer } from './gpu';
import { GaussianSplatRenderer, Lcc2StreamScheduler, SplatMesh } from 'gaussian-splat-lite';
import { FlyControls } from './controls';
import { SceneMeshes } from './meshes';
import { SplatDepthView, type ViewMode } from './depth';
import { CameraTrajectory, TrajectoryView, normalizeTrajectoryName, parseTrajectory, serializeTrajectory, suggestedTrajectoryName } from './trajectory';
import { eyeAboveSurface, samplesFromWaypoints, type Vec3 } from './waypoints';
import { loadScene } from './scene';
import {
  DEFAULT_VIDEO_FPS, DEFAULT_VIDEO_SPEED, normalizeVideoName, pickRecorderMime, recordCanvasVideo,
  trajectoryTimeAtFrame, videoFrameCount,
} from './video';
import './style.css';

const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = element('status');
const enter = element<HTMLButtonElement>('enter');
const overview = element<HTMLButtonElement>('overview');
const fly = element<HTMLButtonElement>('fly');
const speed = element<HTMLInputElement>('speed');
const budget = element<HTMLSelectElement>('budget');
const scene = new THREE.Scene();
scene.background = new THREE.Color('#111820');
const camera = new THREE.PerspectiveCamera(65, innerWidth / innerHeight, 0.05, 10000);
const sceneBounds = new THREE.Box3();
let entry = new THREE.Vector3(0, 1.7, 0);
let ready = false;

async function main() {
  const bundle = await loadScene();
  document.title = bundle.name;
  const diagnosticLines: string[] = [];
  const { renderer, label } = await initializeRenderer(message => {
    diagnosticLines.push(message);
    element('gpu-diagnostics').textContent = diagnosticLines.join('\n');
    console.info('[Viewer GPU]', message);
  });
  element('backend-status').textContent = label;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  renderer.setSize(innerWidth, innerHeight);
  element('viewport').appendChild(renderer.domElement);
  const splatRenderer = new GaussianSplatRenderer({ renderer });
  scene.add(splatRenderer);
  const depth = new SplatDepthView(renderer, splatRenderer);
  const view = element<HTMLSelectElement>('view');
  const depthNear = element<HTMLInputElement>('depth-near');
  const depthFar = element<HTMLInputElement>('depth-far');
  const coverage = element<HTMLInputElement>('coverage');
  if (!depth.available) {
    for (const option of Array.from(view.options)) option.disabled = option.value !== 'rgb';
    element('depth-status').textContent = 'Depth comparison requires native WebGPU. RGB remains available.';
  }
  function updateAspect() {
    camera.aspect = (innerWidth / innerHeight) / (depth.mode === 'compare' ? 2 : 1);
    camera.updateProjectionMatrix();
  }
  view.addEventListener('change', () => {
    depth.mode = view.value as ViewMode;
    element('depth-options').hidden = depth.mode === 'rgb';
    element('comparison-labels').hidden = depth.mode !== 'compare';
    element('depth-status').textContent = depth.mode === 'rgb' ? '' : 'One splat pass · shared range and coverage mask';
    updateAspect();
    view.blur();
  });
  function updateDepthRange() {
    const minimum = Number(depthNear.value), maximum = Number(depthFar.value);
    if (!Number.isFinite(minimum) || !Number.isFinite(maximum) || minimum < 0 || maximum <= minimum || maximum > camera.far) {
      depthFar.setCustomValidity(`Far must exceed near and be at most ${camera.far}.`);
      depthFar.reportValidity();
      return;
    }
    depthFar.setCustomValidity('');
    depth.setRange(minimum, maximum, Number(coverage.value));
    element('coverage-value').textContent = `${Math.round(Number(coverage.value) * 100)}%`;
  }
  depthNear.addEventListener('change', updateDepthRange);
  depthFar.addEventListener('change', updateDepthRange);
  coverage.addEventListener('input', updateDepthRange);
  const controls = new FlyControls(camera, renderer.domElement, (value) => {
    speed.value = String(value); element('speed-value').textContent = value.toFixed(1);
  });
  speed.addEventListener('input', () => {
    controls.speed = Number(speed.value); element('speed-value').textContent = controls.speed.toFixed(1);
    if (surfaceHits.length) applyWaypoints();
    refreshTrajectoryUi();
  });
  const trajectory = new CameraTrajectory();
  const pathView = new TrajectoryView();
  scene.add(pathView.group);
  const record = element<HTMLButtonElement>('record');
  const waypoints = element<HTMLButtonElement>('waypoints');
  const eyeHeight = element<HTMLInputElement>('eye-height');
  const play = element<HTMLButtonElement>('play');
  const trajLoad = element<HTMLButtonElement>('traj-load');
  const trajSave = element<HTMLButtonElement>('traj-save');
  const trajClear = element<HTMLButtonElement>('traj-clear');
  const trajFiles = element<HTMLSelectElement>('traj-files');
  const trajName = element<HTMLInputElement>('traj-name');
  const trajScrub = element<HTMLInputElement>('traj-scrub');
  const showPath = element<HTMLInputElement>('show-path');
  const videoFps = element<HTMLSelectElement>('video-fps');
  const videoSpeed = element<HTMLInputElement>('video-speed');
  const videoRecord = element<HTMLButtonElement>('video-record');
  const tubeRadius = element<HTMLInputElement>('tube-radius');
  const abovePath = element<HTMLInputElement>('above');
  const simplifyEdge = element<HTMLInputElement>('edge');
  const tubePreview = element<HTMLButtonElement>('tube-preview');
  const tubeClear = element<HTMLButtonElement>('tube-clear');
  const saveMesh = element<HTMLButtonElement>('save-mesh');
  const dropSpecks = element<HTMLInputElement>('drop-specks');
  const speckMin = element<HTMLInputElement>('speck-min');
  const trajStatus = element('traj-status');
  const recIndicator = element('rec-indicator');
  let capturing = false;
  let cancelCapture = false;
  let cropping = false;
  let placing = false;
  let meshCropped = false;
  const surfaceHits: { point: Vec3; normal: Vec3; ray: Vec3 }[] = [];
  const uiField = (target: EventTarget | null) =>
    target instanceof HTMLInputElement || target instanceof HTMLSelectElement || target instanceof HTMLButtonElement || target instanceof HTMLTextAreaElement;
  function setFlying(on: boolean) {
    controls.enabled = on && ready && !trajectory.playing && !capturing;
  }
  function videoSettings() {
    return { fps: Number(videoFps.value) || DEFAULT_VIDEO_FPS, speed: Number(videoSpeed.value) || DEFAULT_VIDEO_SPEED };
  }
  function refreshTrajectoryUi() {
    const count = trajectory.samples.length;
    const duration = trajectory.duration;
    const busy = trajectory.recording || capturing;
    record.disabled = !ready || capturing || placing;
    record.textContent = trajectory.recording ? 'Stop recording' : 'Record';
    waypoints.disabled = !ready || capturing || trajectory.recording || trajectory.playing;
    waypoints.textContent = placing ? 'Stop waypoints' : 'Waypoints';
    waypoints.classList.toggle('live', placing);
    record.classList.toggle('live', trajectory.recording);
    play.disabled = !ready || count < 2 || busy;
    play.textContent = trajectory.playing ? 'Stop replay' : 'Play';
    play.classList.toggle('live', trajectory.playing);
    trajFiles.disabled = !ready || busy;
    trajName.disabled = !ready || busy;
    trajSave.disabled = !ready || busy || count === 0;
    trajLoad.disabled = !ready || busy || !trajFiles.value;
    trajClear.disabled = (count === 0 && !trajectory.recording && !trajectory.playing) || capturing;
    trajScrub.disabled = count < 2 || busy;
    videoFps.disabled = !ready || busy;
    videoSpeed.disabled = !ready || busy;
    videoRecord.disabled = !ready || count < 2 || trajectory.recording;
    tubePreview.disabled = !bundle.meshChunks.length || !ready || count < 2 || busy || cropping;
    saveMesh.disabled = !meshCropped || cropping;
    videoRecord.textContent = capturing ? 'Stop video' : 'Record RGB video';
    videoRecord.classList.toggle('live', capturing);
    trajScrub.max = String(duration);
    recIndicator.hidden = !trajectory.recording && !capturing;
    recIndicator.textContent = capturing ? 'VID' : 'REC';
    pathView.setVisible(showPath.checked && !capturing);
    pathView.markEverySample = placing;
    pathView.sync(trajectory.samples);
    if (trajectory.playing) trajScrub.value = String(trajectory.playbackTime(performance.now()));
    else if (trajectory.recording) trajScrub.value = String(duration);
    const clock = Number(trajScrub.value) || 0;
    element('traj-time').textContent = `${clock.toFixed(1)} / ${duration.toFixed(1)} s`;
    if (placing) trajStatus.textContent = surfaceHits.length
      ? `Waypoints · ${surfaceHits.length} on the mesh · ${duration.toFixed(1)} s at ${controls.speed.toFixed(1)} m/s`
      : 'Waypoints · click the mesh. This replaces the current take.';
    else if (trajectory.full) trajStatus.textContent = `Sample cap reached · ${count.toLocaleString()} poses`;
    else if (trajectory.recording) trajStatus.textContent = `Recording · ${count.toLocaleString()} poses`;
    else if (trajectory.playing) trajStatus.textContent = `Replaying · ${count.toLocaleString()} poses`;
    else if (count >= 2) {
      try {
        const { fps, speed } = videoSettings();
        const frames = videoFrameCount(duration, fps, speed);
        trajStatus.textContent = `${count.toLocaleString()} poses · ${duration.toFixed(1)} s · RGB ${fps} fps ×${speed.toFixed(2)} → ${(frames / fps).toFixed(1)} s (${frames} frames)`;
      } catch (error) {
        trajStatus.textContent = error instanceof Error ? error.message : String(error);
      }
    } else if (count) trajStatus.textContent = `${count.toLocaleString()} poses · ${duration.toFixed(1)} s`;
    else trajStatus.textContent = 'No trajectory';
  }
  function stopReplay() {
    trajectory.stopPlayback();
    setFlying(true);
    refreshTrajectoryUi();
  }
  function applyWaypoints() {
    const height = Number(eyeHeight.value);
    const points = surfaceHits.map(hit => eyeAboveSurface(hit.point, hit.normal, hit.ray, height));
    trajectory.replaceSamples(samplesFromWaypoints(points, controls.speed));
  }
  function startRecording() {
    if (!ready || trajectory.recording || placing) return;
    trajectory.startRecording(performance.now(), camera);
    refreshTrajectoryUi();
  }
  function stopRecording() {
    trajectory.stopRecording();
    refreshTrajectoryUi();
  }
  function toggleRecording() {
    if (trajectory.recording) stopRecording(); else startRecording();
  }
  function toggleReplay() {
    if (!ready) return;
    if (trajectory.playing) { stopReplay(); return; }
    if (!trajectory.startPlayback(performance.now())) return;
    setFlying(false);
    refreshTrajectoryUi();
  }
  record.addEventListener('click', () => { toggleRecording(); record.blur(); });
  play.addEventListener('click', () => { toggleReplay(); play.blur(); });
  trajClear.addEventListener('click', () => {
    trajectory.clear();
    surfaceHits.length = 0;
    setFlying(true);
    refreshTrajectoryUi();
    trajClear.blur();
  });
  async function refreshTrajectoryList(selected?: string) {
    try {
      const response = await fetch('/trajectories');
      if (!response.ok) throw new Error('Trajectory folder unavailable');
      const files: string[] = await response.json();
      const current = selected ?? trajFiles.value;
      trajFiles.replaceChildren();
      if (!files.length) trajFiles.append(new Option('No saved takes', ''));
      else for (const name of files) trajFiles.append(new Option(name.replace(/\.json$/i, ''), name));
      trajFiles.value = files.includes(current) ? current : '';
    } catch {
      trajFiles.replaceChildren(new Option('Disk save needs npm run dev', ''));
    }
    refreshTrajectoryUi();
  }
  trajSave.addEventListener('click', async () => {
    trajSave.blur();
    if (!trajectory.samples.length) return;
    try {
      const name = normalizeTrajectoryName(trajName.value || suggestedTrajectoryName());
      trajName.value = name.replace(/\.json$/i, '');
      const response = await fetch(`/trajectories/${encodeURIComponent(name)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(serializeTrajectory(camera, trajectory.samples)),
      });
      if (!response.ok) throw new Error((await response.text()) || response.statusText);
      await refreshTrajectoryList(name);
      trajStatus.textContent = `Saved ${name} in trajectories/`;
    } catch (error) {
      trajStatus.textContent = `Could not save: ${error instanceof Error ? error.message : String(error)}`;
    }
  });
  trajLoad.addEventListener('click', async () => {
    trajLoad.blur();
    const name = trajFiles.value;
    if (!name) return;
    try {
      const response = await fetch(`/trajectories/${encodeURIComponent(name)}`);
      if (!response.ok) throw new Error((await response.text()) || response.statusText);
      trajectory.load(parseTrajectory(await response.json()));
      stopReplay();
      trajectory.poseAt(0, camera);
      camera.updateMatrixWorld(true);
      refreshTrajectoryUi();
      trajScrub.value = '0';
      element('traj-time').textContent = `0.0 / ${trajectory.duration.toFixed(1)} s`;
      trajName.value = name.replace(/\.json$/i, '');
      trajStatus.textContent = `Loaded ${name} from trajectories/`;
    } catch (error) {
      trajStatus.textContent = `Could not load: ${error instanceof Error ? error.message : String(error)}`;
    }
  });
  trajFiles.addEventListener('change', () => {
    if (trajFiles.value) trajName.value = trajFiles.value.replace(/\.json$/i, '');
    trajFiles.blur();
    refreshTrajectoryUi();
  });
  videoFps.addEventListener('change', () => { refreshTrajectoryUi(); videoFps.blur(); });
  videoSpeed.addEventListener('input', () => {
    element('video-speed-value').textContent = `${Number(videoSpeed.value).toFixed(2)}×`;
    refreshTrajectoryUi();
  });
  showPath.addEventListener('change', () => { pathView.setVisible(showPath.checked && !capturing); showPath.blur(); });
  trajScrub.addEventListener('input', () => {
    if (trajectory.recording || trajectory.samples.length < 2) return;
    trajectory.stopPlayback();
    setFlying(true);
    trajectory.poseAt(Number(trajScrub.value), camera);
    camera.updateMatrixWorld(true);
    element('traj-time').textContent = `${Number(trajScrub.value).toFixed(1)} / ${trajectory.duration.toFixed(1)} s`;
  });
  window.addEventListener('keydown', (event) => {
    if (!ready || capturing || uiField(event.target)) return;
    if (event.code === 'KeyR') { event.preventDefault(); toggleRecording(); }
    if (event.code === 'KeyP') { event.preventDefault(); toggleReplay(); }
  });
  refreshTrajectoryUi();
  const streaming = new Lcc2StreamScheduler({
    splatBudget: Number(budget.value), maxSh: 0,
    onError: (error, url) => { console.error(error, url); status.textContent = `Could not load ${url}: ${error instanceof Error ? error.message : String(error)}`; },
  });
  const worldToViewer = new THREE.Matrix4().makeRotationX(-Math.PI / 2);
  const sourceToViewer = worldToViewer.clone().multiply(bundle.worldFromSource);
  sourceToViewer.decompose(streaming.group.position, streaming.group.quaternion, streaming.group.scale);
  scene.add(streaming.group);
  const meshes = new SceneMeshes(element('mesh-status'), bundle.meshChunks, bundle.worldFromSource);
  meshes.group.rotation.x = -Math.PI / 2;
  scene.add(meshes.group);
  const meshToggle = element<HTMLInputElement>('meshes');
  meshToggle.disabled = !bundle.meshChunks.length;
  const wireframeToggle = element<HTMLInputElement>('wireframe');
  meshToggle.addEventListener('change', () => { meshes.setVisible(meshToggle.checked); meshToggle.blur(); });
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let pointerDown = { x: 0, y: 0 };
  eyeHeight.addEventListener('input', () => {
    element('eye-height-value').textContent = `${Number(eyeHeight.value).toFixed(1)} m`;
    if (surfaceHits.length) { applyWaypoints(); refreshTrajectoryUi(); }
  });
  waypoints.addEventListener('click', () => {
    waypoints.blur();
    if (placing) {
      placing = false;
      controls.lockOnClick = true;
      pathView.markEverySample = false;
      renderer.domElement.style.cursor = '';
      refreshTrajectoryUi();
      return;
    }
    if (trajectory.recording) stopRecording();
    stopReplay();
    document.exitPointerLock?.();
    placing = true;
    controls.lockOnClick = false;
    surfaceHits.length = 0;
    trajectory.clear();
    pathView.markEverySample = true;
    meshToggle.checked = true;
    renderer.domElement.style.cursor = 'crosshair';
    refreshTrajectoryUi();
    void meshes.prepareForPicking().then(readyMesh => {
      if (!placing) return;
      trajStatus.textContent = readyMesh
        ? 'Waypoints · click the mesh. This replaces the current take.'
        : 'Waypoints · the mesh did not load.';
    });
  });
  renderer.domElement.addEventListener('pointerdown', (event) => {
    pointerDown = { x: event.clientX, y: event.clientY };
  });
  renderer.domElement.addEventListener('pointerup', (event) => {
    if (!placing || event.button !== 0) return;
    if (Math.hypot(event.clientX - pointerDown.x, event.clientY - pointerDown.y) > 5) return;
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    camera.updateMatrixWorld(true);
    raycaster.setFromCamera(pointer, camera);
    raycaster.far = camera.far;
    const hit = meshes.pick(raycaster);
    if (!hit) {
      trajStatus.textContent = 'No mesh under the cursor.';
      return;
    }
    surfaceHits.push({ point: hit.point, normal: hit.normal, ray: [raycaster.ray.direction.x, raycaster.ray.direction.y, raycaster.ray.direction.z] });
    applyWaypoints();
    refreshTrajectoryUi();
  });
  wireframeToggle.addEventListener('change', () => { meshes.setWireframe(wireframeToggle.checked); wireframeToggle.blur(); });
  const lineWidth = element<HTMLInputElement>('line-width');
  const applyLineWidth = () => {
    const width = Number(lineWidth.value);
    element('line-width-value').textContent = `${width.toFixed(1)} px`;
    pathView.setLineWidth(width);
    meshes.setLineWidth(width);
  };
  lineWidth.addEventListener('input', applyLineWidth);
  applyLineWidth();
  function syncAboveMax() {
    const radius = Number(tubeRadius.value);
    abovePath.max = String(radius);
    if (Number(abovePath.value) > radius) abovePath.value = String(radius);
    element('above-value').textContent = `${Number(abovePath.value).toFixed(1)} m`;
  }
  tubeRadius.addEventListener('input', () => {
    element('tube-radius-value').textContent = `${Number(tubeRadius.value).toFixed(1)} m`;
    syncAboveMax();
  });
  abovePath.addEventListener('input', () => {
    element('above-value').textContent = `${Number(abovePath.value).toFixed(1)} m`;
  });
  abovePath.addEventListener('change', () => {
    if (meshCropped) void meshes.setAbove(Number(abovePath.value));
  });
  simplifyEdge.addEventListener('input', () => {
    element('edge-value').textContent = `${Number(simplifyEdge.value).toFixed(2)} m`;
  });
  simplifyEdge.addEventListener('change', () => {
    if (meshCropped) void meshes.setEdge(Number(simplifyEdge.value));
  });
  function speckLimit() {
    return dropSpecks.checked ? Math.max(2, Math.round(Number(speckMin.value)) || 50) : 0;
  }
  tubePreview.addEventListener('click', async () => {
    tubePreview.blur();
    if (cropping || trajectory.samples.length < 2) return;
    cropping = true;
    tubeClear.disabled = true;
    meshCropped = false;
    meshToggle.checked = true;
    refreshTrajectoryUi();
    try {
      await meshes.previewTube(
        trajectory.samples, Number(tubeRadius.value), speckLimit(), Number(abovePath.value), Number(simplifyEdge.value),
      );
      meshCropped = meshes.tubeActive;
      if (meshCropped) tubeClear.disabled = false;
    } catch (error) {
      element('mesh-status').textContent = `Tube preview failed: ${error instanceof Error ? error.message : String(error)}`;
    } finally {
      cropping = false;
      refreshTrajectoryUi();
    }
  });
  dropSpecks.addEventListener('change', () => {
    dropSpecks.blur();
    if (meshCropped) void meshes.setSpeckFilter(speckLimit());
  });
  speckMin.addEventListener('change', () => {
    if (dropSpecks.checked && meshCropped) void meshes.setSpeckFilter(speckLimit());
  });
  saveMesh.addEventListener('click', async () => {
    saveMesh.blur();
    if (!meshCropped) return;
    const name = (trajName.value.trim() || suggestedTrajectoryName()).replace(/\.json$/, '');
    try {
      const response = await fetch('/terrain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name, trajectory: serializeTrajectory(camera, trajectory.samples),
          radius: meshes.filteredRadius, above: meshes.filteredAbove,
          speckMin: meshes.filteredSpeckMin, edge: meshes.filteredEdge,
        }),
      });
      if (!response.ok) throw new Error((await response.text()) || response.statusText);
      const result = await response.json();
      element('mesh-status').textContent = 'Saved terrain to ' + result.directory;
    } catch (error) {
      element('mesh-status').textContent = `Could not save mesh: ${error instanceof Error ? error.message : String(error)}`;
    }
  });
  tubeClear.addEventListener('click', () => {
    meshes.clearTube();
    meshCropped = false;
    tubeClear.disabled = true;
    tubeClear.blur();
    refreshTrajectoryUi();
  });
  streaming.setCamera(camera);
  budget.addEventListener('change', () => { streaming.splatBudget = Number(budget.value); });
  function frameOverview() {
    const center = sceneBounds.getCenter(new THREE.Vector3());
    const radius = sceneBounds.getSize(new THREE.Vector3()).length() / 2;
    const halfFov = Math.min(THREE.MathUtils.degToRad(camera.fov) / 2, Math.atan(Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) * camera.aspect));
    const distance = radius * 1.15 / Math.sin(halfFov);
    camera.position.copy(center).add(new THREE.Vector3(0, 0.5, 1).normalize().multiplyScalar(distance));
    camera.lookAt(center); camera.updateMatrixWorld(true);
  }
  function enterScene() {
    camera.position.copy(entry);
    camera.lookAt(entry.clone().add(new THREE.Vector3(0, 0, -10)));
    camera.updateMatrixWorld(true);
  }
  enter.addEventListener('click', () => { if (capturing) return; stopReplay(); enterScene(); enter.blur(); });
  overview.addEventListener('click', () => { if (capturing) return; stopReplay(); frameOverview(); overview.blur(); });
  fly.addEventListener('click', () => { fly.blur(); controls.lock(); });
  document.addEventListener('pointerlockchange', () => {
    const locked = document.pointerLockElement === renderer.domElement;
    element('reticle').hidden = !locked;
    element('hint').hidden = locked;
    fly.textContent = locked ? 'Flying · Esc to release' : 'Start flying · click to look';
  });
  document.addEventListener('pointerlockerror', () => {
    element('hint').textContent = 'Mouse capture unavailable · right-drag to look · WASD to move';
  });
  window.addEventListener('resize', () => {
    if (capturing) return;
    updateAspect(); renderer.setSize(innerWidth, innerHeight);
  });
  async function drawVideoFrame(index: number, fps: number, speed: number, frames: number) {
    const time = trajectoryTimeAtFrame(index, fps, speed, trajectory.duration);
    trajectory.poseAt(time, camera);
    camera.updateMatrixWorld(true);
    streaming.update();
    pathView.group.visible = false;
    const gpu = renderer as typeof renderer & { renderAsync?: (scene: THREE.Scene, camera: THREE.Camera) => Promise<void> };
    if (gpu.renderAsync) await gpu.renderAsync(scene, camera);
    else depth.render(scene, camera, meshes.group);
    trajScrub.value = String(time);
    element('traj-time').textContent = `${time.toFixed(1)} / ${trajectory.duration.toFixed(1)} s`;
    trajStatus.textContent = `RGB video · ${index + 1} / ${frames}`;
  }
  videoRecord.addEventListener('click', async () => {
    videoRecord.blur();
    if (capturing) { cancelCapture = true; return; }
    if (trajectory.samples.length < 2) return;
    const mimeType = pickRecorderMime();
    if (!mimeType) { trajStatus.textContent = 'This browser cannot encode canvas video'; return; }
    const { fps, speed } = videoSettings();
    let frames: number;
    try { frames = videoFrameCount(trajectory.duration, fps, speed); }
    catch (error) { trajStatus.textContent = error instanceof Error ? error.message : String(error); return; }
    const previousMode = depth.mode;
    capturing = true; cancelCapture = false;
    stopReplay();
    if (trajectory.recording) stopRecording();
    setFlying(false);
    document.exitPointerLock?.();
    depth.mode = 'rgb';
    element('depth-options').hidden = true;
    element('comparison-labels').hidden = true;
    view.value = 'rgb';
    updateAspect();
    refreshTrajectoryUi();
    renderer.setAnimationLoop(null);
    let result = '';
    try {
      const blob = await recordCanvasVideo({
        canvas: renderer.domElement,
        fps, frameCount: frames, mimeType,
        cancelled: () => cancelCapture,
        draw: index => drawVideoFrame(index, fps, speed, frames),
      });
      const name = normalizeVideoName(trajName.value || suggestedTrajectoryName(), mimeType);
      const response = await fetch(`/videos/${encodeURIComponent(name)}`, { method: 'PUT', body: blob });
      if (!response.ok) throw new Error((await response.text()) || response.statusText);
      result = `Saved ${name} in videos/ · ${frames} frames @ ${fps} fps`;
    } catch (error) {
      result = `Video failed: ${error instanceof Error ? error.message : String(error)}`;
    } finally {
      capturing = false;
      depth.mode = previousMode;
      view.value = previousMode;
      element('depth-options').hidden = previousMode === 'rgb';
      element('comparison-labels').hidden = previousMode !== 'compare';
      updateAspect();
      setFlying(true);
      renderer.setAnimationLoop(tick);
      refreshTrajectoryUi();
      if (result) trajStatus.textContent = result;
    }
  });
  let previous = performance.now();
  let lastStats = 0;
  function tick() {
    if (capturing) return;
    const now = performance.now();
    if (trajectory.playing) {
      if (!trajectory.updatePlayback(now, camera)) {
        setFlying(true);
        trajScrub.value = String(trajectory.duration);
        refreshTrajectoryUi();
      }
    } else {
      controls.update((now - previous) / 1000);
    }
    previous = now;
    camera.updateMatrixWorld(true);
    if (trajectory.recording) trajectory.sample(now, camera);
    if (ready) streaming.update();
    const pathVisible = pathView.group.visible;
    if (depth.mode !== 'rgb') pathView.group.visible = false;
    depth.render(scene, camera, meshes.group);
    pathView.group.visible = pathVisible;
    if (trajectory.recording || trajectory.playing) refreshTrajectoryUi();
    if (ready && now - lastStats > 400) {
      const stats = streaming.stats;
      element('stats').textContent = `${stats.visibleSplats.toLocaleString()} splats · ${stats.loadingChunks} chunks loading · ${Math.round(stats.residentBytes / 1048576)} MiB cached`;
      element('position').textContent = `X ${camera.position.x.toFixed(1)}  Y ${camera.position.y.toFixed(1)}  Z ${camera.position.z.toFixed(1)}`;
      lastStats = now;
    }
  }
  renderer.setAnimationLoop(tick);
  let firstImage: Promise<unknown> | undefined;
  if (bundle.cloud?.toLowerCase().endsWith('.lcc2')) {
    firstImage = streaming.firstRenderable.catch((error: unknown) => {
      status.textContent = 'Scene rendering failed: ' + String(error);
    });
    await streaming.addSource({ url: bundle.cloud });
    streaming.group.updateMatrixWorld(true);
    sceneBounds.copy(streaming.getBoundingBox()).applyMatrix4(streaming.group.matrixWorld);
  } else if (bundle.cloud) {
    const cloud = new SplatMesh({ url: bundle.cloud });
    const group = new THREE.Group();
    sourceToViewer.decompose(group.position, group.quaternion, group.scale);
    group.add(cloud);
    scene.add(group);
    await cloud.initialized;
    group.updateMatrixWorld(true);
    sceneBounds.copy(cloud.getBoundingBox(true)).applyMatrix4(cloud.matrixWorld);
  } else {
    meshToggle.checked = true;
    await meshes.setVisible(true);
    sceneBounds.setFromObject(meshes.group);
  }
  if (sceneBounds.isEmpty()) throw new Error('Scene has no drawable geometry');
  sceneBounds.getCenter(entry);
  entry.y = sceneBounds.min.y + 1.7;
  frameOverview();
  ready = true;
  setFlying(true);
  enter.disabled = overview.disabled = fly.disabled = false;
  if (!trajName.value) trajName.value = suggestedTrajectoryName();
  await refreshTrajectoryList();
  if (firstImage) {
    status.textContent = 'Loading first visible splats…';
    await firstImage;
  }
  status.textContent = bundle.name;

}
main().catch((error: unknown) => {
  console.error(error); status.textContent = `Viewer failed to start: ${error instanceof Error ? error.message : String(error)}. Check the browser console and use a current Chrome or Edge.`;
});
