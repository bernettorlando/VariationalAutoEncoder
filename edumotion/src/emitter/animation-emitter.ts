import type { AnimationStep, AnimationAction } from '../schema/index.js';
import { elementVar, escapeString, num } from './utils.js';

/**
 * Emits Motion Canvas animation code for a single animation step.
 * Returns lines of code that go inside the generator function body.
 */
export function emitAnimationStep(step: AnimationStep): string[] {
  const targets = Array.isArray(step.target) ? step.target : [step.target];
  const duration = step.duration ?? getDefaultDuration(step.action);
  const easing = mapEasing(step.easing);
  const lines: string[] = [];

  // Add delay if specified
  if (step.delay && step.delay > 0) {
    lines.push(`yield* waitFor(${num(step.delay)});`);
  }

  // Generate animation calls for each target
  const animCalls = targets.flatMap((targetId) =>
    emitActionForTarget(targetId, step.action, duration, easing),
  );

  if (step.simultaneous && animCalls.length > 0) {
    // Wrap in all() for simultaneous execution
    if (animCalls.length === 1) {
      lines.push(`yield* ${animCalls[0]}`);
    } else {
      lines.push(`yield* all(`);
      for (const call of animCalls) {
        lines.push(`  ${call},`);
      }
      lines.push(`);`);
    }
  } else {
    // Sequential execution
    for (const call of animCalls) {
      lines.push(`yield* ${call}`);
    }
  }

  return lines;
}

function emitActionForTarget(
  targetId: string,
  action: AnimationAction,
  duration: number,
  easing: string,
): string[] {
  const v = elementVar(targetId);
  const dur = num(duration);

  switch (action.type) {
    case 'enter':
      return emitEnter(v, action, dur, easing);
    case 'exit':
      return emitExit(v, action, dur, easing);
    case 'highlight':
      return [`${v}().fill('#ffff00', ${dur}, ${easing});`];
    case 'pulse':
      return [
        `chain(${v}().scale(1.2, ${num(duration / 2)}, ${easing}), ${v}().scale(1, ${num(duration / 2)}, ${easing}));`,
      ];
    case 'shake':
      return [
        `chain(${v}().x(${v}().x() + 10, 0.05), ${v}().x(${v}().x() - 20, 0.1), ${v}().x(${v}().x() + 20, 0.1), ${v}().x(${v}().x(), 0.05));`,
      ];
    case 'glow': {
      const color = action.color ?? '#ffff00';
      return [`${v}().shadowColor('${color}', ${dur}, ${easing});`, `${v}().shadowBlur(20, ${dur}, ${easing});`];
    }
    case 'swap':
      return emitSwap(v, action.indices, dur, easing);
    case 'update-value':
      return [`${v}().text('${action.newValue}', ${dur}, ${easing});`];
    case 'insert':
      return [`// insert value ${action.value} at index ${action.index} in ${v}`];
    case 'remove':
      return [`// remove index ${action.index} from ${v}`];
    case 'move-to':
      return [
        `${v}().x(${num(action.region.col * 160)}, ${dur}, ${easing});`,
        `${v}().y(${num(action.region.row * 90)}, ${dur}, ${easing});`,
      ];
    case 'move-to-element': {
      const targetVar = elementVar(action.targetElement);
      return [`${v}().position(${targetVar}().position(), ${dur}, ${easing});`];
    }
    case 'transform-equation':
      return [`${v}().tex('${escapeString(action.newLatex)}', ${dur}, ${easing});`];
    case 'highlight-lines':
      return [`${v}().selection(lines(${action.lines.join(', ')}), ${dur}, ${easing});`];
    case 'scroll-to-line':
      return [`// scroll ${v} to line ${action.line}`];
    case 'traverse':
      return [`// traverse ${v} path: [${action.path.join(', ')}]`];
    case 'add-node':
      return [`// add node to ${v} under parent ${action.parentId}`];
    case 'remove-node':
      return [`// remove node ${action.nodeId} from ${v}`];
    case 'add-edge':
      return [`// add edge from ${action.from} to ${action.to} in ${v}`];
    case 'zoom-in': {
      const scale = action.scale ?? 2;
      return [`view.scale(${scale}, ${dur}, ${easing});`];
    }
    case 'zoom-out':
      return [`view.scale(1, ${dur}, ${easing});`];
    case 'pan':
      return [`// pan to ${action.target}`];
    case 'wait':
      return [`waitFor(${num(action.seconds)});`];
    case 'show-label':
      return [`// show label '${escapeString(action.text)}' on ${v}`];
    case 'hide-label':
      return [`// hide label on ${v}`];
    default:
      return [`// unknown action type`];
  }
}

function emitEnter(
  v: string,
  action: Extract<AnimationAction, { type: 'enter' }>,
  dur: string,
  easing: string,
): string[] {
  const style = action.style ?? 'fade';
  switch (style) {
    case 'fade':
      return [`${v}().opacity(1, ${dur}, ${easing});`];
    case 'slide-up':
      return [
        `all(${v}().opacity(1, ${dur}, ${easing}), ${v}().y(${v}().y() - 50, 0).to(${v}().y(), ${dur}, ${easing}));`,
      ];
    case 'slide-left':
      return [
        `all(${v}().opacity(1, ${dur}, ${easing}), ${v}().x(${v}().x() + 100, 0).to(${v}().x(), ${dur}, ${easing}));`,
      ];
    case 'slide-right':
      return [
        `all(${v}().opacity(1, ${dur}, ${easing}), ${v}().x(${v}().x() - 100, 0).to(${v}().x(), ${dur}, ${easing}));`,
      ];
    case 'grow':
      return [
        `all(${v}().opacity(1, ${dur}, ${easing}), ${v}().scale(0, 0).to(1, ${dur}, ${easing}));`,
      ];
    case 'typewriter':
      return [`${v}().opacity(1, 0);`, `// typewriter effect for ${v}`];
    case 'draw':
      return [`${v}().opacity(1, 0);`, `${v}().end(0, 0).to(1, ${dur}, ${easing});`];
    default:
      return [`${v}().opacity(1, ${dur}, ${easing});`];
  }
}

function emitExit(
  v: string,
  action: Extract<AnimationAction, { type: 'exit' }>,
  dur: string,
  easing: string,
): string[] {
  const style = action.style ?? 'fade';
  switch (style) {
    case 'fade':
      return [`${v}().opacity(0, ${dur}, ${easing});`];
    case 'slide-left':
      return [
        `all(${v}().opacity(0, ${dur}, ${easing}), ${v}().x(${v}().x() - 100, ${dur}, ${easing}));`,
      ];
    case 'slide-up':
      return [
        `all(${v}().opacity(0, ${dur}, ${easing}), ${v}().y(${v}().y() - 50, ${dur}, ${easing}));`,
      ];
    case 'shrink':
      return [
        `all(${v}().opacity(0, ${dur}, ${easing}), ${v}().scale(0, ${dur}, ${easing}));`,
      ];
    default:
      return [`${v}().opacity(0, ${dur}, ${easing});`];
  }
}

function emitSwap(
  v: string,
  indices: [number, number],
  dur: string,
  easing: string,
): string[] {
  return [
    `// swap indices ${indices[0]} and ${indices[1]} in ${v}`,
    `{`,
    `  const children = ${v}().children();`,
    `  const a = children[${indices[0]}] as Layout;`,
    `  const b = children[${indices[1]}] as Layout;`,
    `  const ax = a.x(), bx = b.x();`,
    `  yield* all(a.x(bx, ${dur}, ${easing}), b.x(ax, ${dur}, ${easing}));`,
    `}`,
  ];
}

function getDefaultDuration(action: AnimationAction): number {
  switch (action.type) {
    case 'enter':
    case 'exit':
      return 0.6;
    case 'highlight':
    case 'glow':
      return 0.4;
    case 'pulse':
    case 'shake':
      return 0.5;
    case 'swap':
      return 0.8;
    case 'transform-equation':
      return 1.0;
    case 'wait':
      return action.seconds;
    case 'zoom-in':
    case 'zoom-out':
      return 0.8;
    default:
      return 0.6;
  }
}

function mapEasing(easing?: string): string {
  switch (easing) {
    case 'linear':
      return 'linear';
    case 'ease-in':
      return 'easeInCubic';
    case 'ease-out':
      return 'easeOutCubic';
    case 'ease-in-out':
      return 'easeInOutCubic';
    case 'spring':
      return 'spring(1, 80, 10)';
    default:
      return 'easeInOutCubic';
  }
}
