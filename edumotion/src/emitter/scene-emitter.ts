import type { ResolvedScene } from '../layout/types.js';
import type { ThemeConfig } from '../layout/types.js';
import type { Scene } from '../schema/index.js';
import { emitElement } from './element-emitter.js';
import { emitAnimationStep } from './animation-emitter.js';
import { indent } from './utils.js';

/**
 * Emits a complete Motion Canvas scene file from a resolved scene.
 */
export function emitScene(
  resolved: ResolvedScene,
  scene: Scene,
  theme: ThemeConfig,
  sceneName: string,
): string {
  const lines: string[] = [];

  // Imports
  lines.push(`import { makeScene2D } from '@motion-canvas/2d';`);
  lines.push(`import { createRef, all, chain, waitFor } from '@motion-canvas/core';`);
  lines.push(`import { Circle, Layout, Line, Rect, Txt, Img, Polygon } from '@motion-canvas/2d/lib/components';`);
  lines.push(`import { Code, lines } from '@motion-canvas/2d/lib/components/Code';`);
  lines.push(`import { Latex } from '@motion-canvas/2d/lib/components/Latex';`);
  lines.push(`import { easeInCubic, easeOutCubic, easeInOutCubic, linear, spring } from '@motion-canvas/core/lib/tweening';`);
  lines.push(``);

  // Scene function
  lines.push(`export default makeScene2D(function* (view) {`);

  // Set background
  lines.push(`  view.fill('${theme.colors.background}');`);
  lines.push(``);

  // Emit elements
  lines.push(`  // ─── Elements ─────────────────────────────────────`);
  for (const resolvedEl of resolved.elements) {
    const elLines = emitElement(resolvedEl, theme);
    for (const line of elLines) {
      lines.push(`  ${line}`);
    }
    lines.push(``);
  }

  // Emit animations
  lines.push(`  // ─── Animations ───────────────────────────────────`);
  for (const anim of scene.animations) {
    const animLines = emitAnimationStep(anim);
    for (const line of animLines) {
      lines.push(`  ${line}`);
    }
    lines.push(``);
  }

  lines.push(`});`);

  return lines.join('\n');
}
