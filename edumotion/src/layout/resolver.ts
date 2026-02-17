import type { Element, LayoutType, Region, Scene } from '../schema/index.js';
import type { EduMotionDSL } from '../schema/index.js';
import type { LayoutConfig, ResolvedElement, ResolvedScene, ThemeConfig } from './types.js';
import { getTheme } from './themes.js';
import { estimateElementSize } from './size-estimator.js';

const DEFAULT_RESOLUTION = { width: 1920, height: 1080 };
const DEFAULT_PADDING = 80;
const DEFAULT_GAP = 40;

/**
 * Resolves all scenes in an EduMotion DSL into concrete pixel coordinates.
 */
export function resolveLayouts(dsl: EduMotionDSL): ResolvedScene[] {
  const resolution = dsl.meta.resolution ?? DEFAULT_RESOLUTION;
  const theme = getTheme(dsl.meta.theme ?? 'dark');

  // Apply style overrides
  if (dsl.style?.fontFamily) theme.fontFamily = dsl.style.fontFamily;
  if (dsl.style?.primaryColor) theme.colors.primary = dsl.style.primaryColor;
  if (dsl.style?.accentColor) theme.colors.accent = dsl.style.accentColor;
  if (dsl.style?.backgroundColor) theme.colors.background = dsl.style.backgroundColor;

  // Apply font size scaling
  if (dsl.style?.fontSize) {
    const scale = dsl.style.fontSize === 'small' ? 0.8 : dsl.style.fontSize === 'large' ? 1.2 : 1;
    for (const key of Object.keys(theme.fontSize) as (keyof typeof theme.fontSize)[]) {
      theme.fontSize[key] = Math.round(theme.fontSize[key] * scale);
    }
  }

  const config: LayoutConfig = {
    width: resolution.width,
    height: resolution.height,
    padding: DEFAULT_PADDING,
    elementGap: DEFAULT_GAP,
  };

  return dsl.scenes.map((scene, idx) => resolveScene(scene, idx, config, theme));
}

function resolveScene(
  scene: Scene,
  index: number,
  config: LayoutConfig,
  theme: ThemeConfig,
): ResolvedScene {
  // Filter out arrows and callouts — they don't participate in spatial layout
  const spatialElements = scene.elements.filter(
    (el) => el.type !== 'arrow' && el.type !== 'callout',
  );
  const nonSpatialElements = scene.elements.filter(
    (el) => el.type === 'arrow' || el.type === 'callout',
  );

  // Calculate available area (account for title if present)
  let contentTop = config.padding;
  if (scene.title) {
    contentTop = config.padding + theme.fontSize.title * 1.6;
  }

  const contentArea = {
    x: config.padding,
    y: contentTop,
    width: config.width - 2 * config.padding,
    height: config.height - contentTop - config.padding,
  };

  // Estimate sizes of all spatial elements
  const sizes = spatialElements.map((el) => estimateElementSize(el, theme));

  // Resolve positions based on layout type
  let resolved: ResolvedElement[];
  switch (scene.layout) {
    case 'center':
      resolved = layoutCenter(spatialElements, sizes, contentArea);
      break;
    case 'top-bottom':
      resolved = layoutTopBottom(spatialElements, sizes, contentArea, config.elementGap);
      break;
    case 'left-right':
      resolved = layoutLeftRight(spatialElements, sizes, contentArea, config.elementGap);
      break;
    case 'grid':
      resolved = layoutGrid(spatialElements, sizes, contentArea, config.elementGap);
      break;
    case 'stacked':
      resolved = layoutStacked(spatialElements, sizes, contentArea, config.elementGap);
      break;
    case 'tree':
      resolved = layoutTree(spatialElements, sizes, contentArea, config.elementGap);
      break;
    case 'freeform':
      resolved = layoutFreeform(spatialElements, sizes, contentArea, config);
      break;
    default:
      resolved = layoutCenter(spatialElements, sizes, contentArea);
  }

  // Add non-spatial elements (arrows, callouts) with zero-size positioning
  for (const el of nonSpatialElements) {
    resolved.push({
      id: el.id,
      type: el.type,
      x: 0,
      y: 0,
      width: 0,
      height: 0,
      element: el,
    });
  }

  // Add title element if present
  if (scene.title) {
    resolved.unshift({
      id: `__scene_title_${index}`,
      type: 'text',
      x: config.width / 2,
      y: config.padding + theme.fontSize.title * 0.7,
      width: config.width - 2 * config.padding,
      height: theme.fontSize.title * 1.4,
      element: {
        type: 'text',
        id: `__scene_title_${index}`,
        content: scene.title,
        variant: 'title',
      },
    });
  }

  return {
    sceneIndex: index,
    width: config.width,
    height: config.height,
    elements: resolved,
  };
}

// ─── Layout Strategies ───────────────────────────────────

interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface Size {
  width: number;
  height: number;
}

function layoutCenter(
  elements: Element[],
  sizes: Size[],
  area: Rect,
): ResolvedElement[] {
  if (elements.length === 0) return [];

  // Stack all elements vertically centered
  const totalHeight = sizes.reduce((sum, s) => sum + s.height, 0) + (elements.length - 1) * 20;
  let currentY = area.y + (area.height - totalHeight) / 2;

  return elements.map((el, i) => {
    const resolved: ResolvedElement = {
      id: el.id,
      type: el.type,
      x: area.x + area.width / 2,
      y: currentY + sizes[i].height / 2,
      width: Math.min(sizes[i].width, area.width),
      height: sizes[i].height,
      element: el,
    };
    currentY += sizes[i].height + 20;
    return resolved;
  });
}

function layoutTopBottom(
  elements: Element[],
  sizes: Size[],
  area: Rect,
  gap: number,
): ResolvedElement[] {
  if (elements.length === 0) return [];

  // Split: first element on top, rest on bottom
  const topCount = 1;
  const bottomElements = elements.slice(topCount);
  const bottomSizes = sizes.slice(topCount);

  const splitY = area.y + area.height * 0.35;

  const topArea: Rect = { x: area.x, y: area.y, width: area.width, height: splitY - area.y };
  const bottomArea: Rect = {
    x: area.x,
    y: splitY + gap,
    width: area.width,
    height: area.y + area.height - splitY - gap,
  };

  const topResolved = layoutCenter(elements.slice(0, topCount), sizes.slice(0, topCount), topArea);
  const bottomResolved = bottomElements.length > 0
    ? layoutCenter(bottomElements, bottomSizes, bottomArea)
    : [];

  return [...topResolved, ...bottomResolved];
}

function layoutLeftRight(
  elements: Element[],
  sizes: Size[],
  area: Rect,
  gap: number,
): ResolvedElement[] {
  if (elements.length === 0) return [];

  const halfWidth = (area.width - gap) / 2;
  const splitPoint = Math.ceil(elements.length / 2);

  const leftArea: Rect = { x: area.x, y: area.y, width: halfWidth, height: area.height };
  const rightArea: Rect = {
    x: area.x + halfWidth + gap,
    y: area.y,
    width: halfWidth,
    height: area.height,
  };

  const leftResolved = layoutCenter(
    elements.slice(0, splitPoint),
    sizes.slice(0, splitPoint),
    leftArea,
  );
  const rightResolved = layoutCenter(
    elements.slice(splitPoint),
    sizes.slice(splitPoint),
    rightArea,
  );

  return [...leftResolved, ...rightResolved];
}

function layoutGrid(
  elements: Element[],
  sizes: Size[],
  area: Rect,
  gap: number,
): ResolvedElement[] {
  if (elements.length === 0) return [];

  const count = elements.length;
  const cols = Math.ceil(Math.sqrt(count));
  const rows = Math.ceil(count / cols);

  const cellWidth = (area.width - (cols - 1) * gap) / cols;
  const cellHeight = (area.height - (rows - 1) * gap) / rows;

  return elements.map((el, i) => {
    const col = i % cols;
    const row = Math.floor(i / cols);
    const cellX = area.x + col * (cellWidth + gap);
    const cellY = area.y + row * (cellHeight + gap);

    const fitWidth = Math.min(sizes[i].width, cellWidth);
    const fitHeight = Math.min(sizes[i].height, cellHeight);

    return {
      id: el.id,
      type: el.type,
      x: cellX + cellWidth / 2,
      y: cellY + cellHeight / 2,
      width: fitWidth,
      height: fitHeight,
      element: el,
    };
  });
}

function layoutStacked(
  elements: Element[],
  sizes: Size[],
  area: Rect,
  gap: number,
): ResolvedElement[] {
  if (elements.length === 0) return [];

  const totalHeight = sizes.reduce((sum, s) => sum + s.height, 0);
  const totalGap = (elements.length - 1) * gap;
  const scale = totalHeight + totalGap > area.height
    ? area.height / (totalHeight + totalGap)
    : 1;

  let currentY = area.y;
  if (scale >= 1) {
    // Center vertically if there's room
    currentY = area.y + (area.height - totalHeight - totalGap) / 2;
  }

  return elements.map((el, i) => {
    const h = sizes[i].height * scale;
    const w = Math.min(sizes[i].width, area.width);
    const resolved: ResolvedElement = {
      id: el.id,
      type: el.type,
      x: area.x + area.width / 2,
      y: currentY + h / 2,
      width: w,
      height: h,
      element: el,
    };
    currentY += h + gap * scale;
    return resolved;
  });
}

function layoutTree(
  elements: Element[],
  sizes: Size[],
  area: Rect,
  gap: number,
): ResolvedElement[] {
  // Tree layout: first element as root, rest as children below
  // This is a simplified hierarchical layout
  if (elements.length === 0) return [];

  if (elements.length === 1) {
    return layoutCenter(elements, sizes, area);
  }

  // Root at top center
  const rootArea: Rect = {
    x: area.x,
    y: area.y,
    width: area.width,
    height: area.height * 0.3,
  };
  const childArea: Rect = {
    x: area.x,
    y: area.y + area.height * 0.35,
    width: area.width,
    height: area.height * 0.65,
  };

  const rootResolved = layoutCenter(elements.slice(0, 1), sizes.slice(0, 1), rootArea);
  const childResolved = layoutGrid(elements.slice(1), sizes.slice(1), childArea, gap);

  return [...rootResolved, ...childResolved];
}

function layoutFreeform(
  elements: Element[],
  sizes: Size[],
  area: Rect,
  config: LayoutConfig,
): ResolvedElement[] {
  const colWidth = area.width / 12;
  const rowHeight = area.height / 12;

  return elements.map((el, i) => {
    const region = getRegion(el);
    if (region) {
      const x = area.x + (region.col - 1) * colWidth + ((region.colSpan ?? 1) * colWidth) / 2;
      const y = area.y + (region.row - 1) * rowHeight + ((region.rowSpan ?? 1) * rowHeight) / 2;
      const w = (region.colSpan ?? 1) * colWidth;
      const h = (region.rowSpan ?? 1) * rowHeight;
      return {
        id: el.id,
        type: el.type,
        x,
        y,
        width: w,
        height: h,
        element: el,
      };
    }
    // Fallback: stack from top
    return {
      id: el.id,
      type: el.type,
      x: area.x + area.width / 2,
      y: area.y + i * (sizes[i].height + config.elementGap),
      width: sizes[i].width,
      height: sizes[i].height,
      element: el,
    };
  });
}

function getRegion(el: Element): Region | undefined {
  if ('region' in el) return (el as any).region;
  return undefined;
}
