import { z } from 'zod';
import { RegionSchema, TreeNodeSchema } from './elements.js';

// ─── Animation Actions ───────────────────────────────────

export const EnterActionSchema = z.object({
  type: z.literal('enter'),
  style: z.enum(['fade', 'slide-up', 'slide-left', 'slide-right', 'grow', 'typewriter', 'draw']).optional(),
});

export const ExitActionSchema = z.object({
  type: z.literal('exit'),
  style: z.enum(['fade', 'slide-left', 'slide-up', 'shrink']).optional(),
});

export const HighlightActionSchema = z.object({
  type: z.literal('highlight'),
  color: z.string().optional(),
  indices: z.array(z.number().int()).optional(),
});

export const PulseActionSchema = z.object({ type: z.literal('pulse') });
export const ShakeActionSchema = z.object({ type: z.literal('shake') });

export const GlowActionSchema = z.object({
  type: z.literal('glow'),
  color: z.string().optional(),
});

export const SwapActionSchema = z.object({
  type: z.literal('swap'),
  indices: z.tuple([z.number().int(), z.number().int()]),
});

export const UpdateValueActionSchema = z.object({
  type: z.literal('update-value'),
  index: z.number().int().optional(),
  nodeId: z.string().optional(),
  newValue: z.union([z.string(), z.number()]),
});

export const InsertActionSchema = z.object({
  type: z.literal('insert'),
  index: z.number().int(),
  value: z.union([z.string(), z.number()]),
});

export const RemoveActionSchema = z.object({
  type: z.literal('remove'),
  index: z.number().int(),
});

export const MoveToActionSchema = z.object({
  type: z.literal('move-to'),
  region: RegionSchema,
});

export const MoveToElementActionSchema = z.object({
  type: z.literal('move-to-element'),
  targetElement: z.string(),
});

export const TransformEquationActionSchema = z.object({
  type: z.literal('transform-equation'),
  newLatex: z.string(),
});

export const HighlightLinesActionSchema = z.object({
  type: z.literal('highlight-lines'),
  lines: z.array(z.number().int()),
});

export const ScrollToLineActionSchema = z.object({
  type: z.literal('scroll-to-line'),
  line: z.number().int(),
});

export const TraverseActionSchema = z.object({
  type: z.literal('traverse'),
  path: z.array(z.string()),
  style: z.enum(['bfs', 'dfs']).optional(),
});

export const AddNodeActionSchema = z.object({
  type: z.literal('add-node'),
  parentId: z.string(),
  node: TreeNodeSchema,
});

export const RemoveNodeActionSchema = z.object({
  type: z.literal('remove-node'),
  nodeId: z.string(),
});

export const AddEdgeActionSchema = z.object({
  type: z.literal('add-edge'),
  from: z.string(),
  to: z.string(),
});

export const ZoomInActionSchema = z.object({
  type: z.literal('zoom-in'),
  target: z.string(),
  scale: z.number().optional(),
});

export const ZoomOutActionSchema = z.object({ type: z.literal('zoom-out') });

export const PanActionSchema = z.object({
  type: z.literal('pan'),
  target: z.string(),
});

export const WaitActionSchema = z.object({
  type: z.literal('wait'),
  seconds: z.number().positive(),
});

export const ShowLabelActionSchema = z.object({
  type: z.literal('show-label'),
  text: z.string(),
  position: z.enum(['above', 'below', 'left', 'right']).optional(),
});

export const HideLabelActionSchema = z.object({ type: z.literal('hide-label') });

// ─── Animation Action Union ──────────────────────────────

export const AnimationActionSchema = z.discriminatedUnion('type', [
  EnterActionSchema,
  ExitActionSchema,
  HighlightActionSchema,
  PulseActionSchema,
  ShakeActionSchema,
  GlowActionSchema,
  SwapActionSchema,
  UpdateValueActionSchema,
  InsertActionSchema,
  RemoveActionSchema,
  MoveToActionSchema,
  MoveToElementActionSchema,
  TransformEquationActionSchema,
  HighlightLinesActionSchema,
  ScrollToLineActionSchema,
  TraverseActionSchema,
  AddNodeActionSchema,
  RemoveNodeActionSchema,
  AddEdgeActionSchema,
  ZoomInActionSchema,
  ZoomOutActionSchema,
  PanActionSchema,
  WaitActionSchema,
  ShowLabelActionSchema,
  HideLabelActionSchema,
]);

export type AnimationAction = z.infer<typeof AnimationActionSchema>;

// ─── Animation Step ──────────────────────────────────────

export const AnimationStepSchema = z.object({
  action: AnimationActionSchema,
  target: z.union([z.string(), z.array(z.string())]),
  duration: z.number().positive().optional(),
  delay: z.number().min(0).optional(),
  easing: z.enum(['linear', 'ease-in', 'ease-out', 'ease-in-out', 'spring']).optional(),
  simultaneous: z.boolean().default(false),
});

export type AnimationStep = z.infer<typeof AnimationStepSchema>;
