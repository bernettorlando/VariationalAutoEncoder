import { describe, it, expect } from 'vitest';
import { compile } from '../src/index.js';

describe('Code Emitter - Full pipeline', () => {
  const validDSL = {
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
          { type: 'equation', id: 'eq1', latex: 'O(\\log n)' },
        ],
        animations: [
          { action: { type: 'enter', style: 'fade' }, target: 'title', duration: 0.5 },
          { action: { type: 'enter', style: 'grow' }, target: 'eq1' },
        ],
      },
      {
        id: 'array_demo',
        layout: 'top-bottom',
        elements: [
          { type: 'text', id: 'label', content: 'Sorted Array' },
          { type: 'array', id: 'arr', data: [1, 3, 5, 7, 9, 11, 13] },
        ],
        animations: [
          { action: { type: 'enter', style: 'slide-up' }, target: 'label' },
          { action: { type: 'enter' }, target: 'arr' },
          { action: { type: 'highlight', indices: [3] }, target: 'arr' },
          { action: { type: 'swap', indices: [1, 5] }, target: 'arr' },
        ],
      },
    ],
  };

  it('compiles a valid DSL to Motion Canvas project', () => {
    const result = compile(validDSL);
    expect(result.success).toBe(true);
    if (!result.success) return;

    const { files } = result.project;
    expect(files.size).toBeGreaterThan(0);

    // Should have project file
    expect(files.has('src/project.ts')).toBe(true);

    // Should have scene files
    expect(files.has('src/scenes/intro.tsx')).toBe(true);
    expect(files.has('src/scenes/array_demo.tsx')).toBe(true);
  });

  it('generates valid imports in scene files', () => {
    const result = compile(validDSL);
    if (!result.success) return;

    const introCode = result.project.files.get('src/scenes/intro.tsx')!;
    expect(introCode).toContain("import { makeScene2D }");
    expect(introCode).toContain("import { createRef");
  });

  it('generates element creation code', () => {
    const result = compile(validDSL);
    if (!result.success) return;

    const introCode = result.project.files.get('src/scenes/intro.tsx')!;
    expect(introCode).toContain('const title = createRef<Txt>()');
    expect(introCode).toContain('const eq1 = createRef<Latex>()');
  });

  it('generates animation code', () => {
    const result = compile(validDSL);
    if (!result.success) return;

    const introCode = result.project.files.get('src/scenes/intro.tsx')!;
    expect(introCode).toContain('title().opacity(1');
  });

  it('generates array element with Rect cells', () => {
    const result = compile(validDSL);
    if (!result.success) return;

    const arrCode = result.project.files.get('src/scenes/array_demo.tsx')!;
    expect(arrCode).toContain('const arr = createRef<Layout>()');
    expect(arrCode).toContain('<Rect');
  });

  it('generates project file with scene imports', () => {
    const result = compile(validDSL);
    if (!result.success) return;

    const projectCode = result.project.files.get('src/project.ts')!;
    expect(projectCode).toContain("import intro from './scenes/intro?scene'");
    expect(projectCode).toContain("import array_demo from './scenes/array_demo?scene'");
    expect(projectCode).toContain('scenes: [intro, array_demo]');
  });

  it('returns errors for invalid input', () => {
    const result = compile({ meta: { title: 'bad' }, scenes: [] });
    expect(result.success).toBe(false);
    if (result.success) return;
    expect(result.errors.length).toBeGreaterThan(0);
  });
});

describe('Code Emitter - Element types', () => {
  function compileWithElement(element: any, animations: any[] = []) {
    return compile({
      meta: { title: 'Test' },
      scenes: [{
        layout: 'center',
        elements: [element],
        animations,
      }],
    });
  }

  it('emits code block element', () => {
    const result = compileWithElement({
      type: 'code',
      id: 'code1',
      language: 'python',
      code: 'print("hello")',
    });
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain('createRef<Code>()');
  });

  it('emits shape element', () => {
    const result = compileWithElement({
      type: 'shape',
      id: 'shape1',
      shape: 'circle',
      color: '#ff0000',
    });
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain('createRef<Circle>()');
  });

  it('emits table element', () => {
    const result = compileWithElement({
      type: 'table',
      id: 'tbl',
      headers: ['Name', 'Age'],
      rows: [['Alice', 30], ['Bob', 25]],
    });
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain('direction={\'column\'}');
    expect(code).toContain('Alice');
  });

  it('emits number line element', () => {
    const result = compileWithElement({
      type: 'numberline',
      id: 'nl1',
      min: 0,
      max: 10,
      step: 2,
      points: [{ value: 5, label: 'mid', color: '#ff0' }],
    });
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain('endArrow');
    expect(code).toContain('mid');
  });

  it('emits coordinate plane element', () => {
    const result = compileWithElement({
      type: 'coordinate-plane',
      id: 'cp1',
      xRange: [-5, 5],
      yRange: [-5, 5],
      points: [{ x: 2, y: 3, label: 'P' }],
    });
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain('X axis');
    expect(code).toContain('Y axis');
  });

  it('emits image element', () => {
    const result = compileWithElement({
      type: 'image',
      id: 'img1',
      src: '/path/to/image.png',
      alt: 'A picture',
    });
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain('createRef<Img>()');
    expect(code).toContain('/path/to/image.png');
  });
});

describe('Code Emitter - Animation styles', () => {
  function compileWithAnimation(action: any, elementType: any = { type: 'text', id: 'el', content: 'test' }) {
    return compile({
      meta: { title: 'Test' },
      scenes: [{
        layout: 'center',
        elements: [elementType],
        animations: [{ action, target: 'el' }],
      }],
    });
  }

  it('emits exit animation', () => {
    const result = compileWithAnimation({ type: 'exit', style: 'fade' });
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain('opacity(0');
  });

  it('emits pulse animation', () => {
    const result = compileWithAnimation({ type: 'pulse' });
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain('scale(1.2');
  });

  it('emits transform-equation animation', () => {
    const result = compileWithAnimation(
      { type: 'transform-equation', newLatex: 'x^2' },
      { type: 'equation', id: 'el', latex: 'x' },
    );
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain("tex('x^2'");
  });

  it('emits zoom-in animation', () => {
    const result = compileWithAnimation({ type: 'zoom-in', target: 'el', scale: 3 });
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain('view.scale(3');
  });
});

describe('Code Emitter - Themes', () => {
  it('uses dark theme colors', () => {
    const result = compile({
      meta: { title: 'Test', theme: 'dark' },
      scenes: [{
        layout: 'center',
        elements: [{ type: 'text', id: 't', content: 'Hello' }],
        animations: [],
      }],
    });
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain('#1a1a2e'); // dark background
  });

  it('uses light theme colors', () => {
    const result = compile({
      meta: { title: 'Test', theme: 'light' },
      scenes: [{
        layout: 'center',
        elements: [{ type: 'text', id: 't', content: 'Hello' }],
        animations: [],
      }],
    });
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain('#ffffff'); // light background
  });

  it('uses 3b1b theme colors', () => {
    const result = compile({
      meta: { title: 'Test', theme: '3b1b' },
      scenes: [{
        layout: 'center',
        elements: [{ type: 'text', id: 't', content: 'Hello' }],
        animations: [],
      }],
    });
    expect(result.success).toBe(true);
    if (!result.success) return;
    const code = result.project.files.get('src/scenes/scene0.tsx')!;
    expect(code).toContain('#1c1c1c'); // 3b1b background
  });
});
