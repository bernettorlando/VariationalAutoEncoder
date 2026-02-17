import type { EduMotionDSL } from '../schema/index.js';
import type { ResolvedScene } from '../layout/types.js';
import { getTheme } from '../layout/themes.js';
import { emitScene } from './scene-emitter.js';
import { toIdentifier } from './utils.js';

export interface EmittedProject {
  /** Map of file path (relative) to file content */
  files: Map<string, string>;
}

/**
 * Emits a complete Motion Canvas project from an EduMotion DSL.
 */
export function emitProject(
  dsl: EduMotionDSL,
  resolvedScenes: ResolvedScene[],
): EmittedProject {
  const files = new Map<string, string>();
  const theme = getTheme(dsl.meta.theme ?? 'dark');

  // Apply style overrides
  if (dsl.style?.fontFamily) theme.fontFamily = dsl.style.fontFamily;
  if (dsl.style?.primaryColor) theme.colors.primary = dsl.style.primaryColor;
  if (dsl.style?.accentColor) theme.colors.accent = dsl.style.accentColor;
  if (dsl.style?.backgroundColor) theme.colors.background = dsl.style.backgroundColor;

  const sceneNames: string[] = [];

  // Emit each scene
  for (let i = 0; i < dsl.scenes.length; i++) {
    const scene = dsl.scenes[i];
    const resolved = resolvedScenes[i];
    const sceneName = scene.id
      ? toIdentifier(scene.id)
      : `scene${i}`;

    sceneNames.push(sceneName);
    const code = emitScene(resolved, scene, theme, sceneName);
    files.set(`src/scenes/${sceneName}.tsx`, code);
  }

  // Emit project file
  const projectCode = emitProjectFile(dsl, sceneNames);
  files.set(`src/project.ts`, projectCode);

  return { files };
}

function emitProjectFile(dsl: EduMotionDSL, sceneNames: string[]): string {
  const resolution = dsl.meta.resolution ?? { width: 1920, height: 1080 };
  const lines: string[] = [];

  lines.push(`import { makeProject } from '@motion-canvas/core';`);
  lines.push(``);

  for (const name of sceneNames) {
    lines.push(`import ${name} from './scenes/${name}?scene';`);
  }

  lines.push(``);
  lines.push(`export default makeProject({`);
  lines.push(`  scenes: [${sceneNames.join(', ')}],`);
  lines.push(`  size: { x: ${resolution.width}, y: ${resolution.height} },`);
  lines.push(`});`);

  return lines.join('\n');
}
