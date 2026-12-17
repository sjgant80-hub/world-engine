// The kernel that is mutation-gated on the build's own rail (scripts/gates.mjs GATED_OFF_CI) must be the exact bytes that were
// gated: a change here is red until the gate is run again and this pin moved with it.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

test('src/kernel.mjs is the gated bytes (forked byte for byte from platonic-stitch)', () => {
  const sha = createHash('sha256').update(readFileSync(new URL('../src/kernel.mjs', import.meta.url))).digest('hex');
  assert.equal(sha, '6efe352716e1e150d3f25d16f3beb3f6e5f482f941e49290a3a47adea76d2775');
});
