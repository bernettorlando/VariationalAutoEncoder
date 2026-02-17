import { describe, it, expect } from 'vitest';
import { resolveLayouts } from '../src/layout/index.js';
import type { EduMotionDSL } from '../src/schema/index.js';

function makeDSL(overrides: Partial<EduMotionDSL> = {}): EduMotionDSL {
  return {
    meta: { title: 'Test', aspectRatio: '16:9', theme: 'dark' },
    scenes: [],
    ...overrides,
  } as EduMotionDSL;
}

describe('Layout Resolver', () => {
  it('resolves a scene with center layout', () => {
    const dsl = makeDSL({
      scenes: [
        {
          layout: 'center',
          elements: [
            { type: 'text', id: 't1', content: 'Hello World', variant: 'title' },
          ],
          animations: [],
        },
      ],
    });

    const resolved = resolveLayouts(dsl);
    expect(resolved).toHaveLength(1);
    expect(resolved[0].elements).toHaveLength(1);
    // Centered element should be near horizontal center
    const el = resolved[0].elements[0];
    expect(el.x).toBeCloseTo(960, -1); // ~1920/2
    expect(el.width).toBeGreaterThan(0);
    expect(el.height).toBeGreaterThan(0);
  });

  it('resolves a scene with title', () => {
    const dsl = makeDSL({
      scenes: [
        {
          title: 'My Scene',
          layout: 'center',
          elements: [
            { type: 'text', id: 't1', content: 'Content', variant: 'body' },
          ],
          animations: [],
        },
      ],
    });

    const resolved = resolveLayouts(dsl);
    // Should have title element + content element
    expect(resolved[0].elements.length).toBe(2);
    // Title should be first
    expect(resolved[0].elements[0].element.type).toBe('text');
  });

  it('resolves left-right layout with multiple elements', () => {
    const dsl = makeDSL({
      scenes: [
        {
          layout: 'left-right',
          elements: [
            { type: 'text', id: 'left', content: 'Left side', variant: 'body' },
            { type: 'text', id: 'right', content: 'Right side', variant: 'body' },
          ],
          animations: [],
        },
      ],
    });

    const resolved = resolveLayouts(dsl);
    const els = resolved[0].elements;
    expect(els).toHaveLength(2);
    // Left element should have smaller x than right
    expect(els[0].x).toBeLessThan(els[1].x);
  });

  it('resolves grid layout', () => {
    const dsl = makeDSL({
      scenes: [
        {
          layout: 'grid',
          elements: [
            { type: 'shape', id: 's1', shape: 'circle' },
            { type: 'shape', id: 's2', shape: 'rectangle' },
            { type: 'shape', id: 's3', shape: 'triangle' },
            { type: 'shape', id: 's4', shape: 'circle' },
          ],
          animations: [],
        },
      ],
    });

    const resolved = resolveLayouts(dsl);
    expect(resolved[0].elements).toHaveLength(4);
    // All should have valid positions
    for (const el of resolved[0].elements) {
      expect(el.x).toBeGreaterThan(0);
      expect(el.y).toBeGreaterThan(0);
    }
  });

  it('resolves freeform layout using regions', () => {
    const dsl = makeDSL({
      scenes: [
        {
          layout: 'freeform',
          elements: [
            {
              type: 'text',
              id: 't1',
              content: 'Top Left',
              variant: 'body',
              region: { col: 1, row: 1, colSpan: 6, rowSpan: 6 },
            },
            {
              type: 'text',
              id: 't2',
              content: 'Bottom Right',
              variant: 'body',
              region: { col: 7, row: 7, colSpan: 6, rowSpan: 6 },
            },
          ],
          animations: [],
        },
      ],
    });

    const resolved = resolveLayouts(dsl);
    expect(resolved[0].elements).toHaveLength(2);
    // t1 should be to the left/above t2
    expect(resolved[0].elements[0].x).toBeLessThan(resolved[0].elements[1].x);
    expect(resolved[0].elements[0].y).toBeLessThan(resolved[0].elements[1].y);
  });

  it('handles arrows as zero-size elements', () => {
    const dsl = makeDSL({
      scenes: [
        {
          layout: 'left-right',
          elements: [
            { type: 'text', id: 'a', content: 'A', variant: 'body' },
            { type: 'text', id: 'b', content: 'B', variant: 'body' },
            { type: 'arrow', id: 'arr', from: 'a', to: 'b' },
          ],
          animations: [],
        },
      ],
    });

    const resolved = resolveLayouts(dsl);
    const arrow = resolved[0].elements.find((e) => e.id === 'arr');
    expect(arrow).toBeDefined();
    expect(arrow!.width).toBe(0);
    expect(arrow!.height).toBe(0);
  });

  it('uses custom resolution', () => {
    const dsl = makeDSL({
      meta: {
        title: 'Test',
        aspectRatio: '16:9',
        theme: 'dark',
        resolution: { width: 3840, height: 2160 },
      },
      scenes: [
        {
          layout: 'center',
          elements: [{ type: 'text', id: 't1', content: 'Hi', variant: 'body' }],
          animations: [],
        },
      ],
    });

    const resolved = resolveLayouts(dsl);
    expect(resolved[0].width).toBe(3840);
    expect(resolved[0].height).toBe(2160);
  });
});
