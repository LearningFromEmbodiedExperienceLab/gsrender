/** Merge vertices onto an `edge`-metre grid and drop collapsed triangles. */
export function clusterDecimate(positions: Float32Array, faces: Uint32Array, edge: number) {
  if (!(edge > 0) || faces.length === 0) return { positions, faces };
  const scale = 1 / edge;
  const cells = new Map<string, { x: number; y: number; z: number; n: number; id: number }>();
  const map = new Int32Array(positions.length / 3);
  let next = 0;
  for (let vertex = 0; vertex < map.length; vertex++) {
    const offset = vertex * 3;
    const key = `${Math.round(positions[offset] * scale)},${Math.round(positions[offset + 1] * scale)},${Math.round(positions[offset + 2] * scale)}`;
    let cell = cells.get(key);
    if (!cell) {
      cell = { x: 0, y: 0, z: 0, n: 0, id: next++ };
      cells.set(key, cell);
    }
    cell.x += positions[offset];
    cell.y += positions[offset + 1];
    cell.z += positions[offset + 2];
    cell.n++;
    map[vertex] = cell.id;
  }
  const clustered = new Float32Array(next * 3);
  for (const cell of cells.values()) {
    clustered[cell.id * 3] = cell.x / cell.n;
    clustered[cell.id * 3 + 1] = cell.y / cell.n;
    clustered[cell.id * 3 + 2] = cell.z / cell.n;
  }
  const kept: number[] = [];
  for (let face = 0; face < faces.length; face += 3) {
    const a = map[faces[face]];
    const b = map[faces[face + 1]];
    const c = map[faces[face + 2]];
    if (a !== b && b !== c && a !== c) kept.push(a, b, c);
  }
  return { positions: clustered, faces: Uint32Array.from(kept) };
}

/**
 * Triangles that share a welded vertex are one piece.
 * `keys[i]` is the three vertex keys of triangle i. Pieces smaller than
 * `minTriangles` are marked 0.
 */
export function componentKeep(keys: readonly (readonly [string, string, string])[], minTriangles: number) {
  const count = keys.length;
  const keep = new Uint8Array(count);
  if (minTriangles <= 1) {
    keep.fill(1);
    return keep;
  }
  const parent = new Int32Array(count);
  for (let i = 0; i < count; i++) parent[i] = i;
  const find = (index: number) => {
    let root = index;
    while (parent[root] !== root) root = parent[root];
    while (parent[index] !== root) {
      const next = parent[index];
      parent[index] = root;
      index = next;
    }
    return root;
  };
  const union = (a: number, b: number) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[ra] = rb;
  };
  const owner = new Map<string, number>();
  for (let triangle = 0; triangle < count; triangle++) {
    for (const key of keys[triangle]) {
      const previous = owner.get(key);
      if (previous === undefined) owner.set(key, triangle);
      else union(previous, triangle);
    }
  }
  const sizes = new Map<number, number>();
  const roots = new Int32Array(count);
  for (let triangle = 0; triangle < count; triangle++) {
    const root = find(triangle);
    roots[triangle] = root;
    sizes.set(root, (sizes.get(root) ?? 0) + 1);
  }
  for (let triangle = 0; triangle < count; triangle++) {
    keep[triangle] = (sizes.get(roots[triangle]) ?? 0) >= minTriangles ? 1 : 0;
  }
  return keep;
}
