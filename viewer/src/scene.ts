import { Matrix4, Quaternion, Vector3 } from 'three';

export async function loadScene() {
  const response = await fetch('/scene/scene.json');
  if (!response.ok) throw new Error('Set GSRENDER_SCENE to a scene.json manifest');
  const data = await response.json();
  if (data.version !== 1 || data.coordinateSystem !== 'z-up' || data.units !== 'meters') {
    throw new Error('Expected a version 1 Z-up scene in meters');
  }
  function asset(name: string) {
    if (typeof name !== 'string' || !name || name.includes('\\') || name.split('/').some(
      part => !part || part === '..' || part === '.',
    )) throw new Error('Scene asset paths must be relative to the manifest');
    return '/scene/' + name.split('/').map(encodeURIComponent).join('/');
  }
  const transform = data.worldFromSource;
  if (!Array.isArray(transform) || transform.length !== 7 || !transform.every(Number.isFinite)) {
    throw new Error('worldFromSource must contain finite XYZ and XYZW values');
  }
  const translation = new Vector3(transform[0], transform[1], transform[2]);
  const rotation = new Quaternion(transform[3], transform[4], transform[5], transform[6]);
  if (Math.abs(rotation.lengthSq() - 1) > 1e-6) throw new Error('worldFromSource quaternion must be unit length');
  const worldFromSource = new Matrix4().compose(translation, rotation, new Vector3(1, 1, 1));
  const meshChunks: string[] = (data.meshChunks ?? []).map(asset);
  const cloud = data.cloud || data.renderCloud;
  if (cloud && !/\.(lcc2|ply|spz)$/i.test(cloud)) throw new Error('Invalid scene cloud format');
  return { name: typeof data.name === 'string' ? data.name : 'Scene viewer', worldFromSource, meshChunks, cloud: cloud ? asset(cloud) : null };
}
