import { Euler, PerspectiveCamera, Vector3 } from 'three';

export class FlyControls {
  speed = 5;
  enabled = false;
  /** Left-click locks the mouse. Waypoint placement turns this off. */
  lockOnClick = true;
  private keys = new Set<string>();
  private angles = new Euler(0, 0, 0, 'YXZ');
  private dragging = false;
  private forward = new Vector3();
  private right = new Vector3();
  private motion = new Vector3();
  constructor(private camera: PerspectiveCamera, private canvas: HTMLCanvasElement, private onSpeed: (speed: number) => void) {
    const clear = () => { this.keys.clear(); this.dragging = false; };
    window.addEventListener('blur', clear);
    document.addEventListener('visibilitychange', clear);
    document.addEventListener('pointerlockchange', clear);
    window.addEventListener('keydown', (e) => {
      if (!this.enabled || e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement || e.target instanceof HTMLButtonElement) return;
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'ShiftLeft', 'ShiftRight'].includes(e.code)) {
        e.preventDefault(); this.keys.add(e.code);
      }
    });
    window.addEventListener('keyup', (e) => this.keys.delete(e.code));
    canvas.addEventListener('click', () => { if (this.lockOnClick && this.enabled && !document.pointerLockElement) this.lock(); });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('pointerdown', (e) => {
      if (this.enabled && e.button === 2) { this.dragging = true; canvas.setPointerCapture(e.pointerId); }
    });
    canvas.addEventListener('pointerup', () => { this.dragging = false; });
    canvas.addEventListener('pointercancel', clear);
    document.addEventListener('mousemove', (e) => {
      if (!this.enabled || (document.pointerLockElement !== canvas && !this.dragging)) return;
      this.angles.setFromQuaternion(camera.quaternion, 'YXZ');
      this.angles.y -= e.movementX * 0.002;
      this.angles.x = Math.max(-Math.PI / 2 + 0.01, Math.min(Math.PI / 2 - 0.01, this.angles.x - e.movementY * 0.002));
      this.angles.z = 0;
      camera.quaternion.setFromEuler(this.angles);
    });
    canvas.addEventListener('wheel', (e) => {
      if (!this.enabled) return;
      e.preventDefault();
      this.speed = Math.max(0.5, Math.min(100, this.speed * Math.exp(-e.deltaY * 0.001)));
      this.onSpeed(this.speed);
    }, { passive: false });
  }
  lock() {
    // Pointer lock requires a user gesture; right-drag remains available if denied.
    try { this.canvas.requestPointerLock()?.catch(() => {}); } catch { /* browser denied capture */ }
  }
  update(dt: number) {
    if (!this.enabled || !this.keys.size) return;
    const axis = (positive: string, negative: string) => Number(this.keys.has(positive)) - Number(this.keys.has(negative));
    this.camera.getWorldDirection(this.forward);
    this.right.set(1, 0, 0).applyQuaternion(this.camera.quaternion).normalize();
    this.motion.copy(this.forward).multiplyScalar(axis('KeyW', 'KeyS'));
    this.motion.addScaledVector(this.right, axis('KeyD', 'KeyA'));
    this.motion.y += axis('KeyE', 'KeyQ');
    const boost = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') ? 4 : 1;
    this.motion.normalize().multiplyScalar(this.speed * boost * Math.min(dt, 0.05));
    this.camera.position.add(this.motion);
  }
}
