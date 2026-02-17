import type { Element } from '../schema/index.js';
import type { ThemeConfig } from './types.js';

/**
 * Estimates the intrinsic size of an element before layout.
 * These are approximations since we don't have a real text renderer.
 */
export function estimateElementSize(
  element: Element,
  theme: ThemeConfig,
): { width: number; height: number } {
  switch (element.type) {
    case 'text':
      return estimateTextSize(element, theme);
    case 'equation':
      return estimateEquationSize(element, theme);
    case 'array':
      return estimateArraySize(element);
    case 'tree':
      return estimateTreeSize(element);
    case 'graph':
      return estimateGraphSize(element);
    case 'code':
      return estimateCodeSize(element, theme);
    case 'numberline':
      return { width: 800, height: 100 };
    case 'coordinate-plane':
      return { width: 600, height: 600 };
    case 'table':
      return estimateTableSize(element, theme);
    case 'shape':
      return estimateShapeSize(element);
    case 'arrow':
      return { width: 0, height: 0 }; // arrows don't take space in layout
    case 'group':
      return { width: 400, height: 300 }; // groups are resolved recursively
    case 'callout':
      return estimateCalloutSize(element, theme);
    case 'image':
      return { width: 400, height: 300 };
    default:
      return { width: 200, height: 200 };
  }
}

function estimateTextSize(
  el: Extract<Element, { type: 'text' }>,
  theme: ThemeConfig,
): { width: number; height: number } {
  const variant = el.variant ?? 'body';
  const fontSize = theme.fontSize[variant as keyof typeof theme.fontSize];
  // Approximate: 0.6 chars per fontSize width, line wrapping at reasonable width
  const charWidth = fontSize * 0.6;
  const maxWidth = 1200;
  const textWidth = Math.min(el.content.length * charWidth, maxWidth);
  const lines = Math.ceil((el.content.length * charWidth) / maxWidth);
  const textHeight = lines * fontSize * 1.4;
  return { width: textWidth, height: Math.max(textHeight, fontSize * 1.4) };
}

function estimateEquationSize(
  el: Extract<Element, { type: 'equation' }>,
  theme: ThemeConfig,
): { width: number; height: number } {
  const isDisplay = (el.variant ?? 'display') === 'display';
  const baseFontSize = isDisplay ? theme.fontSize.body * 1.2 : theme.fontSize.body;
  // Rough LaTeX size estimate
  const width = Math.min(el.latex.length * baseFontSize * 0.5, 1000);
  const height = baseFontSize * 2;
  return { width: Math.max(width, 100), height };
}

function estimateArraySize(
  el: Extract<Element, { type: 'array' }>,
): { width: number; height: number } {
  const cellSize = 80;
  const gap = 8;
  const count = el.data.length;
  if ((el.orientation ?? 'horizontal') === 'horizontal') {
    return {
      width: count * cellSize + (count - 1) * gap,
      height: cellSize + (el.showIndices !== false ? 30 : 0),
    };
  }
  return {
    width: cellSize,
    height: count * cellSize + (count - 1) * gap,
  };
}

function estimateTreeSize(
  el: Extract<Element, { type: 'tree' }>,
): { width: number; height: number } {
  const depth = getTreeDepth(el.root);
  const leaves = getTreeLeafCount(el.root);
  const nodeSize = 60;
  const hGap = 40;
  const vGap = 80;
  return {
    width: leaves * (nodeSize + hGap),
    height: depth * (nodeSize + vGap),
  };
}

function estimateGraphSize(
  el: Extract<Element, { type: 'graph' }>,
): { width: number; height: number } {
  const nodeCount = el.nodes.length;
  const size = Math.max(300, Math.sqrt(nodeCount) * 150);
  return { width: size, height: size };
}

function estimateCodeSize(
  el: Extract<Element, { type: 'code' }>,
  theme: ThemeConfig,
): { width: number; height: number } {
  const lines = el.code.split('\n');
  const maxLineLen = Math.max(...lines.map((l: string) => l.length));
  const charWidth = theme.fontSize.label * 0.6;
  const lineHeight = theme.fontSize.label * 1.6;
  return {
    width: Math.min(maxLineLen * charWidth + 80, 1000), // +80 for line numbers/padding
    height: lines.length * lineHeight + 40,
  };
}

function estimateTableSize(
  el: Extract<Element, { type: 'table' }>,
  theme: ThemeConfig,
): { width: number; height: number } {
  const colWidth = 150;
  const rowHeight = theme.fontSize.body * 1.8;
  return {
    width: el.headers.length * colWidth,
    height: (el.rows.length + 1) * rowHeight, // +1 for header
  };
}

function estimateShapeSize(
  el: Extract<Element, { type: 'shape' }>,
): { width: number; height: number } {
  const sizes = { small: 80, medium: 150, large: 250 };
  const sizeKey = (el.size ?? 'medium') as keyof typeof sizes;
  const s = sizes[sizeKey];
  return { width: s, height: s };
}

function estimateCalloutSize(
  el: Extract<Element, { type: 'callout' }>,
  theme: ThemeConfig,
): { width: number; height: number } {
  const charWidth = theme.fontSize.label * 0.6;
  const width = Math.min(el.content.length * charWidth, 400);
  return { width, height: theme.fontSize.label * 2.5 };
}

// ─── Tree helpers ────────────────────────────────────────

function getTreeDepth(node: { children?: any[] }): number {
  if (!node.children || node.children.length === 0) return 1;
  return 1 + Math.max(...node.children.map(getTreeDepth));
}

function getTreeLeafCount(node: { children?: any[] }): number {
  if (!node.children || node.children.length === 0) return 1;
  return node.children.reduce((sum: number, child: any) => sum + getTreeLeafCount(child), 0);
}
