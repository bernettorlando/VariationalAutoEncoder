import { describe, it, expect } from 'vitest';
import { validate } from '../src/validator/index.js';

function makeDSL(scenes: any[]) {
  return {
    meta: { title: 'Test' },
    scenes,
  };
}

function makeScene(overrides: any = {}) {
  return {
    layout: 'center',
    elements: [],
    animations: [],
    ...overrides,
  };
}

describe('Validator - Structural', () => {
  it('passes for a valid minimal DSL', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [{ type: 'text', id: 't1', content: 'Hello' }],
        animations: [{ action: { type: 'enter' }, target: 't1' }],
      }),
    ]));
    expect(result.success).toBe(true);
  });

  it('fails for completely invalid input', () => {
    const result = validate('not an object');
    expect(result.success).toBe(false);
    expect(result.errors[0].code).toBe('SCHEMA_ERROR');
  });

  it('fails for missing scenes', () => {
    const result = validate({ meta: { title: 'Test' } });
    expect(result.success).toBe(false);
  });
});

describe('Validator - Duplicate IDs', () => {
  it('catches duplicate element IDs within a scene', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [
          { type: 'text', id: 'dup', content: 'First' },
          { type: 'text', id: 'dup', content: 'Second' },
        ],
        animations: [],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'DUPLICATE_ID')).toBe(true);
  });

  it('catches duplicate IDs in nested groups', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [
          { type: 'text', id: 'x', content: 'Outer' },
          {
            type: 'group',
            id: 'g1',
            children: [
              { type: 'text', id: 'x', content: 'Inner' },
            ],
          },
        ],
        animations: [],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'DUPLICATE_ID')).toBe(true);
  });
});

describe('Validator - Arrow references', () => {
  it('passes when arrow references valid elements', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [
          { type: 'text', id: 'a', content: 'A' },
          { type: 'text', id: 'b', content: 'B' },
          { type: 'arrow', id: 'arr', from: 'a', to: 'b' },
        ],
        animations: [],
      }),
    ]));
    expect(result.success).toBe(true);
  });

  it('fails when arrow references non-existent element', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [
          { type: 'text', id: 'a', content: 'A' },
          { type: 'arrow', id: 'arr', from: 'a', to: 'missing' },
        ],
        animations: [],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'INVALID_REF')).toBe(true);
  });
});

describe('Validator - Callout references', () => {
  it('fails when callout references non-existent target', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [
          { type: 'callout', id: 'c1', target: 'missing', content: 'Note' },
        ],
        animations: [],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'INVALID_REF')).toBe(true);
  });
});

describe('Validator - Animation target references', () => {
  it('fails when animation targets non-existent element', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [{ type: 'text', id: 't1', content: 'Hi' }],
        animations: [{ action: { type: 'enter' }, target: 'missing' }],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'INVALID_REF')).toBe(true);
  });
});

describe('Validator - Array bounds', () => {
  it('catches swap with out-of-bounds indices', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [{ type: 'array', id: 'a', data: [1, 2, 3] }],
        animations: [{ action: { type: 'swap', indices: [0, 5] }, target: 'a' }],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'OUT_OF_BOUNDS')).toBe(true);
  });

  it('catches remove with out-of-bounds index', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [{ type: 'array', id: 'a', data: [1, 2] }],
        animations: [{ action: { type: 'remove', index: 5 }, target: 'a' }],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'OUT_OF_BOUNDS')).toBe(true);
  });

  it('passes valid swap indices', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [{ type: 'array', id: 'a', data: [1, 2, 3] }],
        animations: [{ action: { type: 'swap', indices: [0, 2] }, target: 'a' }],
      }),
    ]));
    expect(result.success).toBe(true);
  });
});

describe('Validator - Tree node references', () => {
  it('catches traverse with non-existent node IDs', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [{
          type: 'tree',
          id: 'tree1',
          root: { value: 10, id: 'root', children: [{ value: 5, id: 'left' }] },
        }],
        animations: [{
          action: { type: 'traverse', path: ['root', 'nonexistent'] },
          target: 'tree1',
        }],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'INVALID_REF')).toBe(true);
  });
});

describe('Validator - Graph edge references', () => {
  it('catches graph edge with non-existent node', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [{
          type: 'graph',
          id: 'g1',
          nodes: [{ id: 'a', label: 'A' }],
          edges: [{ from: 'a', to: 'missing' }],
        }],
        animations: [],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'INVALID_REF')).toBe(true);
  });
});

describe('Validator - Number line', () => {
  it('catches min >= max', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [{ type: 'numberline', id: 'nl', min: 10, max: 5 }],
        animations: [],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'SEMANTIC_ERROR')).toBe(true);
  });
});

describe('Validator - Table', () => {
  it('catches row length mismatch with headers', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [{
          type: 'table',
          id: 't1',
          headers: ['A', 'B', 'C'],
          rows: [[1, 2]], // only 2 columns, needs 3
        }],
        animations: [],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'SEMANTIC_ERROR')).toBe(true);
  });

  it('catches highlight cell out of bounds', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [{
          type: 'table',
          id: 't1',
          headers: ['A', 'B'],
          rows: [[1, 2]],
          highlightCells: [{ row: 5, col: 0 }],
        }],
        animations: [],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'OUT_OF_BOUNDS')).toBe(true);
  });
});

describe('Validator - Coordinate plane', () => {
  it('catches invalid xRange', () => {
    const result = validate(makeDSL([
      makeScene({
        elements: [{
          type: 'coordinate-plane',
          id: 'cp',
          xRange: [10, 5],
          yRange: [-5, 5],
        }],
        animations: [],
      }),
    ]));
    expect(result.success).toBe(false);
    expect(result.errors.some((e) => e.code === 'SEMANTIC_ERROR')).toBe(true);
  });
});
