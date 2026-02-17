import { describe, it, expect } from 'vitest';
import {
  EduMotionDSLSchema,
  TextElementSchema,
  ArrayElementSchema,
  TreeElementSchema,
  GraphElementSchema,
  ArrowElementSchema,
  CalloutElementSchema,
  RegionSchema,
  AnimationStepSchema,
  SceneSchema,
  ElementSchema,
} from '../src/schema/index.js';

describe('Schema - Region', () => {
  it('validates a valid region', () => {
    const result = RegionSchema.safeParse({ col: 1, row: 1, colSpan: 3, rowSpan: 2 });
    expect(result.success).toBe(true);
  });

  it('applies defaults for colSpan and rowSpan', () => {
    const result = RegionSchema.parse({ col: 5, row: 3 });
    expect(result.colSpan).toBe(1);
    expect(result.rowSpan).toBe(1);
  });

  it('rejects out-of-range col', () => {
    const result = RegionSchema.safeParse({ col: 0, row: 1 });
    expect(result.success).toBe(false);
  });

  it('rejects out-of-range row', () => {
    const result = RegionSchema.safeParse({ col: 1, row: 13 });
    expect(result.success).toBe(false);
  });
});

describe('Schema - TextElement', () => {
  it('validates minimal text element', () => {
    const result = TextElementSchema.safeParse({
      type: 'text',
      id: 'title1',
      content: 'Hello World',
    });
    expect(result.success).toBe(true);
    if (result.success) {
      expect(result.data.variant).toBe('body');
    }
  });

  it('validates text element with all fields', () => {
    const result = TextElementSchema.safeParse({
      type: 'text',
      id: 'title1',
      content: 'Hello',
      variant: 'title',
      emphasis: 'bold',
      color: '#ff0000',
      region: { col: 1, row: 1, colSpan: 6, rowSpan: 1 },
    });
    expect(result.success).toBe(true);
  });

  it('rejects missing content', () => {
    const result = TextElementSchema.safeParse({
      type: 'text',
      id: 'title1',
    });
    expect(result.success).toBe(false);
  });
});

describe('Schema - ArrayElement', () => {
  it('validates array with numeric data', () => {
    const result = ArrayElementSchema.safeParse({
      type: 'array',
      id: 'arr1',
      data: [5, 3, 8, 1, 9],
    });
    expect(result.success).toBe(true);
    if (result.success) {
      expect(result.data.showIndices).toBe(true);
      expect(result.data.cellShape).toBe('rounded');
      expect(result.data.orientation).toBe('horizontal');
    }
  });

  it('validates array with string data', () => {
    const result = ArrayElementSchema.safeParse({
      type: 'array',
      id: 'arr2',
      data: ['a', 'b', 'c'],
      showIndices: false,
      cellShape: 'circle',
    });
    expect(result.success).toBe(true);
  });
});

describe('Schema - TreeElement', () => {
  it('validates a binary tree', () => {
    const result = TreeElementSchema.safeParse({
      type: 'tree',
      id: 'bst1',
      root: {
        value: 10,
        id: 'root',
        children: [
          { value: 5, id: 'left' },
          { value: 15, id: 'right' },
        ],
      },
    });
    expect(result.success).toBe(true);
  });
});

describe('Schema - GraphElement', () => {
  it('validates a simple graph', () => {
    const result = GraphElementSchema.safeParse({
      type: 'graph',
      id: 'g1',
      nodes: [
        { id: 'a', label: 'A' },
        { id: 'b', label: 'B' },
      ],
      edges: [
        { from: 'a', to: 'b', directed: true },
      ],
    });
    expect(result.success).toBe(true);
  });
});

describe('Schema - AnimationStep', () => {
  it('validates enter animation', () => {
    const result = AnimationStepSchema.safeParse({
      action: { type: 'enter', style: 'fade' },
      target: 'title1',
      duration: 0.5,
    });
    expect(result.success).toBe(true);
  });

  it('validates swap animation with array target', () => {
    const result = AnimationStepSchema.safeParse({
      action: { type: 'swap', indices: [0, 1] },
      target: 'arr1',
    });
    expect(result.success).toBe(true);
  });

  it('validates multi-target animation', () => {
    const result = AnimationStepSchema.safeParse({
      action: { type: 'enter', style: 'grow' },
      target: ['elem1', 'elem2'],
      simultaneous: true,
    });
    expect(result.success).toBe(true);
  });

  it('validates transform-equation action', () => {
    const result = AnimationStepSchema.safeParse({
      action: { type: 'transform-equation', newLatex: 'x^2 + y^2 = r^2' },
      target: 'eq1',
      duration: 1.5,
    });
    expect(result.success).toBe(true);
  });

  it('validates wait action', () => {
    const result = AnimationStepSchema.safeParse({
      action: { type: 'wait', seconds: 2 },
      target: 'any',
    });
    expect(result.success).toBe(true);
  });
});

describe('Schema - Scene', () => {
  it('validates a minimal scene', () => {
    const result = SceneSchema.safeParse({
      layout: 'center',
      elements: [
        { type: 'text', id: 't1', content: 'Hello' },
      ],
      animations: [
        { action: { type: 'enter' }, target: 't1' },
      ],
    });
    expect(result.success).toBe(true);
  });
});

describe('Schema - Full DSL', () => {
  it('validates a complete DSL document', () => {
    const result = EduMotionDSLSchema.safeParse({
      meta: {
        title: 'Binary Search Tutorial',
        theme: 'dark',
      },
      scenes: [
        {
          id: 'intro',
          title: 'Binary Search',
          layout: 'center',
          elements: [
            { type: 'text', id: 'title', content: 'Binary Search Algorithm' },
          ],
          animations: [
            { action: { type: 'enter', style: 'fade' }, target: 'title' },
          ],
        },
        {
          id: 'demo',
          layout: 'top-bottom',
          elements: [
            { type: 'text', id: 'label', content: 'Sorted Array' },
            {
              type: 'array',
              id: 'arr',
              data: [1, 3, 5, 7, 9, 11, 13],
            },
          ],
          animations: [
            { action: { type: 'enter', style: 'slide-up' }, target: 'label' },
            { action: { type: 'enter', style: 'grow' }, target: 'arr' },
            { action: { type: 'highlight', color: '#ff0', indices: [3] }, target: 'arr' },
          ],
        },
      ],
    });
    expect(result.success).toBe(true);
  });

  it('rejects empty scenes array', () => {
    const result = EduMotionDSLSchema.safeParse({
      meta: { title: 'Test' },
      scenes: [],
    });
    expect(result.success).toBe(false);
  });

  it('rejects missing meta title', () => {
    const result = EduMotionDSLSchema.safeParse({
      meta: {},
      scenes: [{ layout: 'center', elements: [], animations: [] }],
    });
    expect(result.success).toBe(false);
  });
});
