import type { ResolvedElement } from '../layout/types.js';
import type { ThemeConfig } from '../layout/types.js';
import type { Element } from '../schema/index.js';
import { elementVar, escapeString, num } from './utils.js';

/**
 * Emits Motion Canvas code to create and position an element.
 * Returns an array of code lines.
 */
export function emitElement(resolved: ResolvedElement, theme: ThemeConfig): string[] {
  const el = resolved.element;
  const varName = elementVar(el.id);

  switch (el.type) {
    case 'text':
      return emitText(varName, resolved, el, theme);
    case 'equation':
      return emitEquation(varName, resolved, el, theme);
    case 'array':
      return emitArray(varName, resolved, el, theme);
    case 'tree':
      return emitTree(varName, resolved, el, theme);
    case 'graph':
      return emitGraph(varName, resolved, el, theme);
    case 'code':
      return emitCode(varName, resolved, el, theme);
    case 'numberline':
      return emitNumberLine(varName, resolved, el, theme);
    case 'coordinate-plane':
      return emitCoordinatePlane(varName, resolved, el, theme);
    case 'table':
      return emitTable(varName, resolved, el, theme);
    case 'shape':
      return emitShape(varName, resolved, el, theme);
    case 'arrow':
      return emitArrow(varName, el);
    case 'group':
      return emitGroup(varName, resolved, el, theme);
    case 'callout':
      return emitCallout(varName, resolved, el, theme);
    case 'image':
      return emitImage(varName, resolved, el);
    default:
      return [`// Unknown element type: ${(el as any).type}`];
  }
}

function emitText(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'text' }>,
  theme: ThemeConfig,
): string[] {
  const fontSizeMap = {
    title: theme.fontSize.title,
    subtitle: theme.fontSize.subtitle,
    body: theme.fontSize.body,
    label: theme.fontSize.label,
    caption: theme.fontSize.caption,
  };
  const variant = el.variant ?? 'body';
  const fontSize = fontSizeMap[variant as keyof typeof fontSizeMap];
  const color = el.color ?? theme.colors.text;
  const fontWeight = el.emphasis === 'bold' ? 700 : 400;

  const lines = [
    `const ${varName} = createRef<Txt>();`,
    `view.add(`,
    `  <Txt`,
    `    ref={${varName}}`,
    `    text={'${escapeString(el.content)}'}`,
    `    fontSize={${fontSize}}`,
    `    fontFamily={'${escapeString(theme.fontFamily)}'}`,
    `    fontWeight={${fontWeight}}`,
    `    fill={'${color}'}`,
    `    x={${num(r.x)}}`,
    `    y={${num(r.y)}}`,
    `    opacity={0}`,
    `  />`,
    `);`,
  ];

  return lines;
}

function emitEquation(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'equation' }>,
  theme: ThemeConfig,
): string[] {
  const color = el.color ?? theme.colors.text;
  return [
    `const ${varName} = createRef<Latex>();`,
    `view.add(`,
    `  <Latex`,
    `    ref={${varName}}`,
    `    tex={'${escapeString(el.latex)}'}`,
    `    fill={'${color}'}`,
    `    x={${num(r.x)}}`,
    `    y={${num(r.y)}}`,
    `    width={${num(r.width)}}`,
    `    height={${num(r.height)}}`,
    `    opacity={0}`,
    `  />`,
    `);`,
  ];
}

function emitArray(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'array' }>,
  theme: ThemeConfig,
): string[] {
  const cellSize = 80;
  const gap = 8;
  const isHorizontal = (el.orientation ?? 'horizontal') === 'horizontal';
  const lines: string[] = [];

  lines.push(`const ${varName} = createRef<Layout>();`);
  lines.push(`view.add(`);
  lines.push(`  <Layout`);
  lines.push(`    ref={${varName}}`);
  lines.push(`    x={${num(r.x)}}`);
  lines.push(`    y={${num(r.y)}}`);
  lines.push(`    direction={'${isHorizontal ? 'row' : 'column'}'}`);
  lines.push(`    gap={${gap}}`);
  lines.push(`    opacity={0}`);
  lines.push(`  >`);

  for (let i = 0; i < el.data.length; i++) {
    const val = typeof el.data[i] === 'string' ? `'${escapeString(el.data[i] as string)}'` : el.data[i];
    const borderRadius = el.cellShape === 'circle' ? cellSize / 2 : el.cellShape === 'rounded' ? 12 : 0;
    lines.push(`    <Rect`);
    lines.push(`      width={${cellSize}}`);
    lines.push(`      height={${cellSize}}`);
    lines.push(`      radius={${borderRadius}}`);
    lines.push(`      stroke={'${theme.colors.primary}'}`);
    lines.push(`      lineWidth={2}`);
    lines.push(`      fill={'${theme.colors.background}'}`);
    lines.push(`    >`);
    lines.push(`      <Txt text={'${val}'} fontSize={${theme.fontSize.body}} fill={'${theme.colors.text}'} fontFamily={'${escapeString(theme.fontFamily)}'} />`);
    lines.push(`    </Rect>`);
  }

  lines.push(`  </Layout>`);
  lines.push(`);`);

  return lines;
}

function emitTree(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'tree' }>,
  theme: ThemeConfig,
): string[] {
  // Emit tree as a Layout with hierarchical structure
  const lines: string[] = [];
  lines.push(`const ${varName} = createRef<Layout>();`);
  lines.push(`// Tree: ${el.variant ?? 'binary'}, ${el.orientation ?? 'top-down'}`);
  lines.push(`view.add(`);
  lines.push(`  <Layout`);
  lines.push(`    ref={${varName}}`);
  lines.push(`    x={${num(r.x)}}`);
  lines.push(`    y={${num(r.y)}}`);
  lines.push(`    width={${num(r.width)}}`);
  lines.push(`    height={${num(r.height)}}`);
  lines.push(`    opacity={0}`);
  lines.push(`  />`);
  lines.push(`);`);
  lines.push(``);
  lines.push(`// Tree node rendering helper`);
  lines.push(`function drawTreeNode_${varName}(parent: Layout, value: string, x: number, y: number) {`);
  lines.push(`  parent.add(`);
  lines.push(`    <Circle`);
  lines.push(`      width={60} height={60}`);
  lines.push(`      x={x} y={y}`);
  lines.push(`      stroke={'${theme.colors.primary}'}`);
  lines.push(`      lineWidth={2}`);
  lines.push(`      fill={'${theme.colors.background}'}`);
  lines.push(`    >`);
  lines.push(`      <Txt text={value} fontSize={${theme.fontSize.label}} fill={'${theme.colors.text}'} fontFamily={'${escapeString(theme.fontFamily)}'} />`);
  lines.push(`    </Circle>`);
  lines.push(`  );`);
  lines.push(`}`);

  return lines;
}

function emitGraph(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'graph' }>,
  theme: ThemeConfig,
): string[] {
  const lines: string[] = [];
  lines.push(`const ${varName} = createRef<Layout>();`);
  lines.push(`view.add(`);
  lines.push(`  <Layout`);
  lines.push(`    ref={${varName}}`);
  lines.push(`    x={${num(r.x)}}`);
  lines.push(`    y={${num(r.y)}}`);
  lines.push(`    width={${num(r.width)}}`);
  lines.push(`    height={${num(r.height)}}`);
  lines.push(`    opacity={0}`);
  lines.push(`  />`);
  lines.push(`);`);
  lines.push(``);

  // Position nodes in a circle by default
  const nodeCount = el.nodes.length;
  const radius = Math.min(r.width, r.height) * 0.35;

  for (let i = 0; i < nodeCount; i++) {
    const node = el.nodes[i];
    const angle = (2 * Math.PI * i) / nodeCount - Math.PI / 2;
    const nx = Math.cos(angle) * radius;
    const ny = Math.sin(angle) * radius;
    const nodeVar = elementVar(node.id);
    lines.push(`const ${nodeVar} = createRef<Circle>();`);
    lines.push(`${varName}().add(`);
    lines.push(`  <Circle`);
    lines.push(`    ref={${nodeVar}}`);
    lines.push(`    width={60} height={60}`);
    lines.push(`    x={${num(nx)}} y={${num(ny)}}`);
    lines.push(`    stroke={'${theme.colors.primary}'}`);
    lines.push(`    lineWidth={2}`);
    lines.push(`    fill={'${theme.colors.background}'}`);
    lines.push(`  >`);
    lines.push(`    <Txt text={'${escapeString(node.label)}'} fontSize={${theme.fontSize.label}} fill={'${theme.colors.text}'} fontFamily={'${escapeString(theme.fontFamily)}'} />`);
    lines.push(`  </Circle>`);
    lines.push(`);`);
  }

  // Emit edges as lines
  for (const edge of el.edges) {
    const fromVar = elementVar(edge.from);
    const toVar = elementVar(edge.to);
    lines.push(`${varName}().add(`);
    lines.push(`  <Line`);
    lines.push(`    points={[${fromVar}().position(), ${toVar}().position()]}`);
    lines.push(`    stroke={'${theme.colors.primary}'}`);
    lines.push(`    lineWidth={2}`);
    if (edge.directed) {
      lines.push(`    endArrow`);
    }
    lines.push(`  />`);
    lines.push(`);`);
  }

  return lines;
}

function emitCode(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'code' }>,
  theme: ThemeConfig,
): string[] {
  return [
    `const ${varName} = createRef<Code>();`,
    `view.add(`,
    `  <Code`,
    `    ref={${varName}}`,
    `    code={'${escapeString(el.code)}'}`,
    `    fontSize={${theme.fontSize.label}}`,
    `    fontFamily={'${escapeString(theme.fontFamily)}'}`,
    `    x={${num(r.x)}}`,
    `    y={${num(r.y)}}`,
    `    opacity={0}`,
    `  />`,
    `);`,
  ];
}

function emitNumberLine(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'numberline' }>,
  theme: ThemeConfig,
): string[] {
  const lines: string[] = [];
  lines.push(`const ${varName} = createRef<Layout>();`);
  lines.push(`view.add(`);
  lines.push(`  <Layout ref={${varName}} x={${num(r.x)}} y={${num(r.y)}} opacity={0}>`);
  lines.push(`    <Line`);
  lines.push(`      points={[[-${num(r.width / 2)}, 0], [${num(r.width / 2)}, 0]]}`);
  lines.push(`      stroke={'${theme.colors.text}'}`);
  lines.push(`      lineWidth={2}`);
  lines.push(`      endArrow`);
  lines.push(`    />`);

  // Tick marks
  const step = el.step ?? 1;
  const range = el.max - el.min;
  for (let val = el.min; val <= el.max; val += step) {
    const t = (val - el.min) / range;
    const xPos = -r.width / 2 + t * r.width;
    lines.push(`    <Line points={[[${num(xPos)}, -8], [${num(xPos)}, 8]]} stroke={'${theme.colors.text}'} lineWidth={1} />`);
    lines.push(`    <Txt text={'${val}'} x={${num(xPos)}} y={20} fontSize={${theme.fontSize.caption}} fill={'${theme.colors.text}'} fontFamily={'${escapeString(theme.fontFamily)}'} />`);
  }

  // Points
  if (el.points) {
    for (const pt of el.points) {
      const t = (pt.value - el.min) / range;
      const xPos = -r.width / 2 + t * r.width;
      const color = pt.color ?? theme.colors.accent;
      lines.push(`    <Circle x={${num(xPos)}} y={0} width={12} height={12} fill={'${color}'} />`);
      if (pt.label) {
        lines.push(`    <Txt text={'${escapeString(pt.label)}'} x={${num(xPos)}} y={-20} fontSize={${theme.fontSize.caption}} fill={'${color}'} fontFamily={'${escapeString(theme.fontFamily)}'} />`);
      }
    }
  }

  lines.push(`  </Layout>`);
  lines.push(`);`);
  return lines;
}

function emitCoordinatePlane(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'coordinate-plane' }>,
  theme: ThemeConfig,
): string[] {
  const lines: string[] = [];
  lines.push(`const ${varName} = createRef<Layout>();`);
  lines.push(`view.add(`);
  lines.push(`  <Layout ref={${varName}} x={${num(r.x)}} y={${num(r.y)}} width={${num(r.width)}} height={${num(r.height)}} opacity={0}>`);

  // Axes
  lines.push(`    {/* X axis */}`);
  lines.push(`    <Line points={[[-${num(r.width / 2)}, 0], [${num(r.width / 2)}, 0]]} stroke={'${theme.colors.text}'} lineWidth={2} endArrow />`);
  lines.push(`    {/* Y axis */}`);
  lines.push(`    <Line points={[[0, ${num(r.height / 2)}], [0, -${num(r.height / 2)}]]} stroke={'${theme.colors.text}'} lineWidth={2} endArrow />`);

  // Points
  if (el.points) {
    const xRange = el.xRange[1] - el.xRange[0];
    const yRange = el.yRange[1] - el.yRange[0];
    for (const pt of el.points) {
      const px = ((pt.x - el.xRange[0]) / xRange - 0.5) * r.width;
      const py = -((pt.y - el.yRange[0]) / yRange - 0.5) * r.height;
      const color = pt.color ?? theme.colors.accent;
      lines.push(`    <Circle x={${num(px)}} y={${num(py)}} width={10} height={10} fill={'${color}'} />`);
      if (pt.label) {
        lines.push(`    <Txt text={'${escapeString(pt.label)}'} x={${num(px + 15)}} y={${num(py - 15)}} fontSize={${theme.fontSize.caption}} fill={'${color}'} fontFamily={'${escapeString(theme.fontFamily)}'} />`);
      }
    }
  }

  lines.push(`  </Layout>`);
  lines.push(`);`);
  return lines;
}

function emitTable(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'table' }>,
  theme: ThemeConfig,
): string[] {
  const lines: string[] = [];
  const colWidth = Math.floor(r.width / el.headers.length);
  const rowHeight = Math.floor(theme.fontSize.body * 1.8);

  lines.push(`const ${varName} = createRef<Layout>();`);
  lines.push(`view.add(`);
  lines.push(`  <Layout ref={${varName}} x={${num(r.x)}} y={${num(r.y)}} direction={'column'} opacity={0}>`);

  // Header row
  lines.push(`    <Layout direction={'row'}>`);
  for (const header of el.headers) {
    lines.push(`      <Rect width={${colWidth}} height={${rowHeight}} fill={'${theme.colors.primary}22'} stroke={'${theme.colors.primary}'} lineWidth={1}>`);
    lines.push(`        <Txt text={'${escapeString(header)}'} fontSize={${theme.fontSize.label}} fontWeight={700} fill={'${theme.colors.text}'} fontFamily={'${escapeString(theme.fontFamily)}'} />`);
    lines.push(`      </Rect>`);
  }
  lines.push(`    </Layout>`);

  // Data rows
  for (let ri = 0; ri < el.rows.length; ri++) {
    lines.push(`    <Layout direction={'row'}>`);
    for (let ci = 0; ci < el.rows[ri].length; ci++) {
      const val = el.rows[ri][ci];
      const highlight = el.highlightCells?.find((c: { row: number; col: number; color?: string }) => c.row === ri && c.col === ci);
      const bgColor = highlight?.color ?? 'transparent';
      lines.push(`      <Rect width={${colWidth}} height={${rowHeight}} fill={'${bgColor}'} stroke={'${theme.colors.primary}'} lineWidth={1}>`);
      lines.push(`        <Txt text={'${escapeString(String(val))}'} fontSize={${theme.fontSize.label}} fill={'${theme.colors.text}'} fontFamily={'${escapeString(theme.fontFamily)}'} />`);
      lines.push(`      </Rect>`);
    }
    lines.push(`    </Layout>`);
  }

  lines.push(`  </Layout>`);
  lines.push(`);`);
  return lines;
}

function emitShape(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'shape' }>,
  theme: ThemeConfig,
): string[] {
  const color = el.color ?? theme.colors.primary;
  const fill = el.fill !== false ? `fill={'${color}'}` : '';
  const lines: string[] = [];

  switch (el.shape) {
    case 'circle':
      lines.push(`const ${varName} = createRef<Circle>();`);
      lines.push(`view.add(`);
      lines.push(`  <Circle ref={${varName}} width={${num(r.width)}} height={${num(r.height)}} ${fill} stroke={'${color}'} lineWidth={2} x={${num(r.x)}} y={${num(r.y)}} opacity={0}>`);
      if (el.label) {
        lines.push(`    <Txt text={'${escapeString(el.label)}'} fontSize={${theme.fontSize.label}} fill={'${theme.colors.text}'} fontFamily={'${escapeString(theme.fontFamily)}'} />`);
      }
      lines.push(`  </Circle>`);
      lines.push(`);`);
      break;
    case 'rectangle':
      lines.push(`const ${varName} = createRef<Rect>();`);
      lines.push(`view.add(`);
      lines.push(`  <Rect ref={${varName}} width={${num(r.width)}} height={${num(r.height)}} ${fill} stroke={'${color}'} lineWidth={2} x={${num(r.x)}} y={${num(r.y)}} opacity={0}>`);
      if (el.label) {
        lines.push(`    <Txt text={'${escapeString(el.label)}'} fontSize={${theme.fontSize.label}} fill={'${theme.colors.text}'} fontFamily={'${escapeString(theme.fontFamily)}'} />`);
      }
      lines.push(`  </Rect>`);
      lines.push(`);`);
      break;
    case 'triangle':
      lines.push(`const ${varName} = createRef<Polygon>();`);
      lines.push(`view.add(`);
      lines.push(`  <Polygon ref={${varName}} sides={3} size={${num(r.width)}} ${fill} stroke={'${color}'} lineWidth={2} x={${num(r.x)}} y={${num(r.y)}} opacity={0}>`);
      if (el.label) {
        lines.push(`    <Txt text={'${escapeString(el.label)}'} fontSize={${theme.fontSize.label}} fill={'${theme.colors.text}'} fontFamily={'${escapeString(theme.fontFamily)}'} />`);
      }
      lines.push(`  </Polygon>`);
      lines.push(`);`);
      break;
    default:
      lines.push(`const ${varName} = createRef<Rect>();`);
      lines.push(`view.add(`);
      lines.push(`  <Rect ref={${varName}} width={${num(r.width)}} height={${num(r.height)}} ${fill} stroke={'${color}'} lineWidth={2} x={${num(r.x)}} y={${num(r.y)}} opacity={0} />`);
      lines.push(`);`);
  }

  return lines;
}

function emitArrow(
  varName: string,
  el: Extract<Element, { type: 'arrow' }>,
): string[] {
  const fromVar = elementVar(el.from);
  const toVar = elementVar(el.to);
  const color = el.color ?? '#ffffff';
  const dash = el.style === 'dashed' ? `lineDash={[10, 5]}` : el.style === 'dotted' ? `lineDash={[3, 3]}` : '';

  return [
    `const ${varName} = createRef<Line>();`,
    `view.add(`,
    `  <Line`,
    `    ref={${varName}}`,
    `    points={[${fromVar}().position(), ${toVar}().position()]}`,
    `    stroke={'${color}'}`,
    `    lineWidth={2}`,
    `    endArrow`,
    `    ${dash}`,
    `    opacity={0}`,
    `  />`,
    `);`,
  ];
}

function emitGroup(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'group' }>,
  theme: ThemeConfig,
): string[] {
  const lines: string[] = [];
  lines.push(`const ${varName} = createRef<Layout>();`);
  lines.push(`view.add(`);
  lines.push(`  <Layout ref={${varName}} x={${num(r.x)}} y={${num(r.y)}} opacity={0}>`);
  if (el.border) {
    lines.push(`    <Rect width={${num(r.width)}} height={${num(r.height)}} stroke={'${theme.colors.primary}'} lineWidth={1} />`);
  }
  lines.push(`  </Layout>`);
  lines.push(`);`);
  return lines;
}

function emitCallout(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'callout' }>,
  theme: ThemeConfig,
): string[] {
  const targetVar = elementVar(el.target);
  return [
    `const ${varName} = createRef<Txt>();`,
    `view.add(`,
    `  <Txt`,
    `    ref={${varName}}`,
    `    text={'${escapeString(el.content)}'}`,
    `    fontSize={${theme.fontSize.label}}`,
    `    fill={'${theme.colors.accent}'}`,
    `    fontFamily={'${escapeString(theme.fontFamily)}'}`,
    `    x={${targetVar}().x()}`,
    `    y={${targetVar}().y() - 60}`,
    `    opacity={0}`,
    `  />`,
    `);`,
  ];
}

function emitImage(
  varName: string,
  r: ResolvedElement,
  el: Extract<Element, { type: 'image' }>,
): string[] {
  return [
    `const ${varName} = createRef<Img>();`,
    `view.add(`,
    `  <Img`,
    `    ref={${varName}}`,
    `    src={'${escapeString(el.src)}'}`,
    `    width={${num(r.width)}}`,
    `    height={${num(r.height)}}`,
    `    x={${num(r.x)}}`,
    `    y={${num(r.y)}}`,
    `    opacity={0}`,
    `  />`,
    `);`,
  ];
}
