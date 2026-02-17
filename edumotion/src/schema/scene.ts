import { z } from 'zod';
import { ElementSchema, LayoutTypeSchema } from './elements.js';
import { AnimationStepSchema } from './animations.js';

export const TransitionTypeSchema = z.enum([
  'fade', 'slide-left', 'slide-right', 'slide-up', 'wipe', 'none',
]);
export type TransitionType = z.infer<typeof TransitionTypeSchema>;

export const SceneSchema = z.object({
  id: z.string().optional(),
  title: z.string().optional(),
  layout: LayoutTypeSchema,
  elements: z.array(ElementSchema),
  animations: z.array(AnimationStepSchema),
  duration: z.number().positive().optional(),
  transition: TransitionTypeSchema.optional(),
  narration: z.string().optional(),
});

export type Scene = z.infer<typeof SceneSchema>;
