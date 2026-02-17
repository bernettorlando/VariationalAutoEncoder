/**
 * EduMotion - LLM-First Educational Animation Compiler
 *
 * Accepts a JSON DSL as input and deterministically compiles it into
 * Motion Canvas TypeScript code that renders into video.
 *
 * Pipeline: JSON DSL → Validate → Layout Resolve → Code Emit
 */

// Re-export schema types
export type {
  EduMotionDSL,
  Meta,
  Style,
  Scene,
  Element,
  TextElement,
  EquationElement,
  ArrayElement,
  TreeElement,
  GraphElement,
  CodeBlockElement,
  NumberLineElement,
  CoordinatePlaneElement,
  TableElement,
  ShapeElement,
  ArrowElement,
  GroupElement,
  CalloutElement,
  ImageElement,
  Region,
  TreeNode,
  LayoutType,
  TransitionType,
  AnimationStep,
  AnimationAction,
} from './schema/index.js';

export { EduMotionDSLSchema } from './schema/index.js';

// Re-export validator
export { validate } from './validator/index.js';
export type { ValidationResult, ValidationError } from './validator/index.js';

// Re-export layout
export { resolveLayouts } from './layout/index.js';
export type { ResolvedScene, ResolvedElement } from './layout/index.js';

// Re-export emitter
export { emitProject } from './emitter/index.js';
export type { EmittedProject } from './emitter/index.js';

// ─── Main compiler function ─────────────────────────────

import { validate } from './validator/index.js';
import { resolveLayouts } from './layout/index.js';
import { emitProject } from './emitter/index.js';
import type { EmittedProject } from './emitter/index.js';
import type { ValidationResult } from './validator/index.js';

export interface CompileResult {
  success: true;
  project: EmittedProject;
}

export interface CompileError {
  success: false;
  errors: ValidationResult['errors'];
}

/**
 * Compiles an EduMotion DSL JSON input into a Motion Canvas project.
 *
 * This is the main entry point for the EduMotion compiler.
 *
 * @param input - Raw JSON input (typically from an LLM)
 * @returns Either a CompileResult with generated files, or a CompileError with actionable messages
 */
export function compile(input: unknown): CompileResult | CompileError {
  // Step 1: Validate
  const validation = validate(input);
  if (!validation.success || !validation.data) {
    return {
      success: false,
      errors: validation.errors,
    };
  }

  // Step 2: Resolve layouts
  const resolvedScenes = resolveLayouts(validation.data);

  // Step 3: Emit code
  const project = emitProject(validation.data, resolvedScenes);

  return {
    success: true,
    project,
  };
}
