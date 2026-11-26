import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

const source = await readFile(new URL('../src/meshSpecks.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText;
const { clusterDecimate, componentKeep } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

test('a lone triangle is dropped and a connected pair is kept', () => {
  const keys = [
    ['a', 'b', 'c'],
    ['b', 'c', 'd'],
    ['x', 'y', 'z'],
  ];
  assert.deepEqual([...componentKeep(keys, 2)], [1, 1, 0]);
  assert.deepEqual([...componentKeep(keys, 1)], [1, 1, 1]);
});

test('clustering merges a grid cell and drops the collapsed triangle', () => {
  const positions = new Float32Array([
    0, 0, 0, 0.2, 0, 0, 0, 0.2, 0,
    1, 0, 0, 1.04, 0, 0, 1, 0.04, 0,
  ]);
  const faces = new Uint32Array([0, 1, 2, 3, 4, 5]);
  const simplified = clusterDecimate(positions, faces, 0.1);
  assert.equal(simplified.faces.length / 3, 1);
});
