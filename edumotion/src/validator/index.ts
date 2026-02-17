import { ZodError } from 'zod';
import {
  EduMotionDSLSchema,
  type EduMotionDSL,
  type Element,
  type Scene,
  type AnimationStep,
  type TreeNode,
} from '../schema/index.js';

export interface ValidationError {
  path: string;
  message: string;
  code: 'SCHEMA_ERROR' | 'DUPLICATE_ID' | 'INVALID_REF' | 'OUT_OF_BOUNDS' | 'SEMANTIC_ERROR';
}

export interface ValidationResult {
  success: boolean;
  errors: ValidationError[];
  data?: EduMotionDSL;
}

/**
 * Validates an EduMotion DSL input.
 * Performs both structural (Zod) and semantic validation.
 */
export function validate(input: unknown): ValidationResult {
  // Phase 1: Structural validation with Zod
  const parseResult = EduMotionDSLSchema.safeParse(input);
  if (!parseResult.success) {
    return {
      success: false,
      errors: zodErrorsToValidationErrors(parseResult.error),
    };
  }

  const dsl = parseResult.data;

  // Phase 2: Semantic validation
  const semanticErrors = validateSemantics(dsl);
  if (semanticErrors.length > 0) {
    return { success: false, errors: semanticErrors };
  }

  return { success: true, errors: [], data: dsl };
}

function zodErrorsToValidationErrors(error: ZodError): ValidationError[] {
  return error.issues.map((issue) => ({
    path: issue.path.join('.'),
    message: issue.message,
    code: 'SCHEMA_ERROR' as const,
  }));
}

function validateSemantics(dsl: EduMotionDSL): ValidationError[] {
  const errors: ValidationError[] = [];

  for (let si = 0; si < dsl.scenes.length; si++) {
    const scene = dsl.scenes[si];
    const scenePath = `scenes[${si}]`;

    // Collect all element IDs in this scene
    const elementIds = collectElementIds(scene.elements);

    // Check for duplicate IDs
    const duplicates = findDuplicateIds(scene.elements);
    for (const dup of duplicates) {
      errors.push({
        path: scenePath,
        message: `Duplicate element ID "${dup}" in scene`,
        code: 'DUPLICATE_ID',
      });
    }

    // Validate arrow references
    for (let ei = 0; ei < scene.elements.length; ei++) {
      const el = scene.elements[ei];
      if (el.type === 'arrow') {
        if (!elementIds.has(el.from)) {
          errors.push({
            path: `${scenePath}.elements[${ei}].from`,
            message: `Arrow "from" references non-existent element "${el.from}"`,
            code: 'INVALID_REF',
          });
        }
        if (!elementIds.has(el.to)) {
          errors.push({
            path: `${scenePath}.elements[${ei}].to`,
            message: `Arrow "to" references non-existent element "${el.to}"`,
            code: 'INVALID_REF',
          });
        }
      }

      // Validate callout target
      if (el.type === 'callout') {
        if (!elementIds.has(el.target)) {
          errors.push({
            path: `${scenePath}.elements[${ei}].target`,
            message: `Callout target references non-existent element "${el.target}"`,
            code: 'INVALID_REF',
          });
        }
      }

      // Validate graph edge references
      if (el.type === 'graph') {
        const nodeIds = new Set(el.nodes.map((n: { id: string }) => n.id));
        for (let edgeIdx = 0; edgeIdx < el.edges.length; edgeIdx++) {
          const edge = el.edges[edgeIdx];
          if (!nodeIds.has(edge.from)) {
            errors.push({
              path: `${scenePath}.elements[${ei}].edges[${edgeIdx}].from`,
              message: `Graph edge "from" references non-existent node "${edge.from}"`,
              code: 'INVALID_REF',
            });
          }
          if (!nodeIds.has(edge.to)) {
            errors.push({
              path: `${scenePath}.elements[${ei}].edges[${edgeIdx}].to`,
              message: `Graph edge "to" references non-existent node "${edge.to}"`,
              code: 'INVALID_REF',
            });
          }
        }
      }

      // Validate number line min < max
      if (el.type === 'numberline') {
        if (el.min >= el.max) {
          errors.push({
            path: `${scenePath}.elements[${ei}]`,
            message: `Number line min (${el.min}) must be less than max (${el.max})`,
            code: 'SEMANTIC_ERROR',
          });
        }
      }

      // Validate coordinate plane ranges
      if (el.type === 'coordinate-plane') {
        if (el.xRange[0] >= el.xRange[1]) {
          errors.push({
            path: `${scenePath}.elements[${ei}].xRange`,
            message: `Coordinate plane xRange min (${el.xRange[0]}) must be less than max (${el.xRange[1]})`,
            code: 'SEMANTIC_ERROR',
          });
        }
        if (el.yRange[0] >= el.yRange[1]) {
          errors.push({
            path: `${scenePath}.elements[${ei}].yRange`,
            message: `Coordinate plane yRange min (${el.yRange[0]}) must be less than max (${el.yRange[1]})`,
            code: 'SEMANTIC_ERROR',
          });
        }
      }

      // Validate table row lengths match headers
      if (el.type === 'table') {
        const headerLen = el.headers.length;
        for (let ri = 0; ri < el.rows.length; ri++) {
          if (el.rows[ri].length !== headerLen) {
            errors.push({
              path: `${scenePath}.elements[${ei}].rows[${ri}]`,
              message: `Table row has ${el.rows[ri].length} columns but headers have ${headerLen}`,
              code: 'SEMANTIC_ERROR',
            });
          }
        }
        // Validate highlight cell bounds
        if (el.highlightCells) {
          for (const cell of el.highlightCells) {
            if (cell.row < 0 || cell.row >= el.rows.length) {
              errors.push({
                path: `${scenePath}.elements[${ei}].highlightCells`,
                message: `Highlight cell row ${cell.row} is out of bounds (0-${el.rows.length - 1})`,
                code: 'OUT_OF_BOUNDS',
              });
            }
            if (cell.col < 0 || cell.col >= headerLen) {
              errors.push({
                path: `${scenePath}.elements[${ei}].highlightCells`,
                message: `Highlight cell col ${cell.col} is out of bounds (0-${headerLen - 1})`,
                code: 'OUT_OF_BOUNDS',
              });
            }
          }
        }
      }
    }

    // Validate animation references
    for (let ai = 0; ai < scene.animations.length; ai++) {
      const anim = scene.animations[ai];
      const animPath = `${scenePath}.animations[${ai}]`;

      // Check target references
      const targets = Array.isArray(anim.target) ? anim.target : [anim.target];
      for (const t of targets) {
        if (!elementIds.has(t)) {
          errors.push({
            path: `${animPath}.target`,
            message: `Animation target references non-existent element "${t}"`,
            code: 'INVALID_REF',
          });
        }
      }

      // Validate array-specific animation bounds
      validateAnimationBounds(anim, scene.elements, animPath, errors);
    }
  }

  return errors;
}

/**
 * Validates that array animation indices are within bounds,
 * and tree animation nodeIds exist.
 */
function validateAnimationBounds(
  anim: AnimationStep,
  elements: Element[],
  path: string,
  errors: ValidationError[],
): void {
  const targets = Array.isArray(anim.target) ? anim.target : [anim.target];
  const action = anim.action;

  for (const targetId of targets) {
    const el = findElementById(elements, targetId);
    if (!el) continue;

    if (el.type === 'array') {
      const dataLen = el.data.length;

      if (action.type === 'swap') {
        const [i, j] = action.indices;
        if (i < 0 || i >= dataLen || j < 0 || j >= dataLen) {
          errors.push({
            path: `${path}.action.indices`,
            message: `Swap indices [${i}, ${j}] out of bounds for array of length ${dataLen}`,
            code: 'OUT_OF_BOUNDS',
          });
        }
      }

      if (action.type === 'remove') {
        if (action.index < 0 || action.index >= dataLen) {
          errors.push({
            path: `${path}.action.index`,
            message: `Remove index ${action.index} out of bounds for array of length ${dataLen}`,
            code: 'OUT_OF_BOUNDS',
          });
        }
      }

      if (action.type === 'insert') {
        if (action.index < 0 || action.index > dataLen) {
          errors.push({
            path: `${path}.action.index`,
            message: `Insert index ${action.index} out of bounds for array of length ${dataLen}`,
            code: 'OUT_OF_BOUNDS',
          });
        }
      }

      if (action.type === 'highlight' && action.indices) {
        for (const idx of action.indices) {
          if (idx < 0 || idx >= dataLen) {
            errors.push({
              path: `${path}.action.indices`,
              message: `Highlight index ${idx} out of bounds for array of length ${dataLen}`,
              code: 'OUT_OF_BOUNDS',
            });
          }
        }
      }

      if (action.type === 'update-value' && action.index !== undefined) {
        if (action.index < 0 || action.index >= dataLen) {
          errors.push({
            path: `${path}.action.index`,
            message: `Update index ${action.index} out of bounds for array of length ${dataLen}`,
            code: 'OUT_OF_BOUNDS',
          });
        }
      }
    }

    if (el.type === 'tree') {
      if (action.type === 'add-node') {
        const allNodeIds = collectTreeNodeIds(el.root);
        if (!allNodeIds.has(action.parentId)) {
          errors.push({
            path: `${path}.action.parentId`,
            message: `Add-node parentId "${action.parentId}" not found in tree`,
            code: 'INVALID_REF',
          });
        }
      }

      if (action.type === 'remove-node') {
        const allNodeIds = collectTreeNodeIds(el.root);
        if (!allNodeIds.has(action.nodeId)) {
          errors.push({
            path: `${path}.action.nodeId`,
            message: `Remove-node nodeId "${action.nodeId}" not found in tree`,
            code: 'INVALID_REF',
          });
        }
      }

      if (action.type === 'traverse') {
        const allNodeIds = collectTreeNodeIds(el.root);
        for (const nid of action.path) {
          if (!allNodeIds.has(nid)) {
            errors.push({
              path: `${path}.action.path`,
              message: `Traverse path references non-existent node "${nid}"`,
              code: 'INVALID_REF',
            });
          }
        }
      }

      if (action.type === 'update-value' && action.nodeId) {
        const allNodeIds = collectTreeNodeIds(el.root);
        if (!allNodeIds.has(action.nodeId)) {
          errors.push({
            path: `${path}.action.nodeId`,
            message: `Update-value nodeId "${action.nodeId}" not found in tree`,
            code: 'INVALID_REF',
          });
        }
      }
    }

    if (el.type === 'code') {
      if (action.type === 'highlight-lines') {
        const lineCount = el.code.split('\n').length;
        for (const line of action.lines) {
          if (line < 1 || line > lineCount) {
            errors.push({
              path: `${path}.action.lines`,
              message: `Highlight line ${line} out of bounds (1-${lineCount})`,
              code: 'OUT_OF_BOUNDS',
            });
          }
        }
      }

      if (action.type === 'scroll-to-line') {
        const lineCount = el.code.split('\n').length;
        if (action.line < 1 || action.line > lineCount) {
          errors.push({
            path: `${path}.action.line`,
            message: `Scroll-to-line ${action.line} out of bounds (1-${lineCount})`,
            code: 'OUT_OF_BOUNDS',
          });
        }
      }
    }

    if (action.type === 'move-to-element') {
      const allIds = collectElementIds(elements);
      if (!allIds.has(action.targetElement)) {
        errors.push({
          path: `${path}.action.targetElement`,
          message: `Move-to-element target "${action.targetElement}" not found`,
          code: 'INVALID_REF',
        });
      }
    }
  }
}

// ─── Helpers ─────────────────────────────────────────────

function collectElementIds(elements: Element[]): Set<string> {
  const ids = new Set<string>();
  for (const el of elements) {
    ids.add(el.id);
    if (el.type === 'group') {
      for (const childId of collectElementIds(el.children)) {
        ids.add(childId);
      }
    }
  }
  return ids;
}

function findDuplicateIds(elements: Element[]): string[] {
  const seen = new Set<string>();
  const duplicates: string[] = [];

  function walk(els: Element[]) {
    for (const el of els) {
      if (seen.has(el.id)) {
        duplicates.push(el.id);
      }
      seen.add(el.id);
      if (el.type === 'group') {
        walk(el.children);
      }
    }
  }

  walk(elements);
  return duplicates;
}

function findElementById(elements: Element[], id: string): Element | undefined {
  for (const el of elements) {
    if (el.id === id) return el;
    if (el.type === 'group') {
      const found = findElementById(el.children, id);
      if (found) return found;
    }
  }
  return undefined;
}

function collectTreeNodeIds(node: TreeNode): Set<string> {
  const ids = new Set<string>();
  if (node.id) ids.add(node.id);
  if (node.children) {
    for (const child of node.children) {
      for (const id of collectTreeNodeIds(child)) {
        ids.add(id);
      }
    }
  }
  return ids;
}
