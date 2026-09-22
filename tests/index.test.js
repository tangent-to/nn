import { describe, it, expect } from 'vitest';
import { version } from '../src/index.js';

describe('package', () => {
  it('exports a version', () => {
    expect(version).toMatch(/^\d+\.\d+\.\d+/);
  });
});
