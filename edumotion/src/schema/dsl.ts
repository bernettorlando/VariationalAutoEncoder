import { z } from 'zod';
import { SceneSchema } from './scene.js';

export const StyleSchema = z.object({
  fontFamily: z.string().optional(),
  primaryColor: z.string().optional(),
  accentColor: z.string().optional(),
  backgroundColor: z.string().optional(),
  fontSize: z.enum(['small', 'medium', 'large']).default('medium'),
});

export const MetaSchema = z.object({
  title: z.string(),
  aspectRatio: z.enum(['16:9', '4:3', '1:1']).default('16:9'),
  theme: z.enum(['dark', 'light', '3b1b']).default('dark'),
  resolution: z.object({
    width: z.number().int().positive(),
    height: z.number().int().positive(),
  }).optional(),
});

export const EduMotionDSLSchema = z.object({
  meta: MetaSchema,
  style: StyleSchema.optional(),
  scenes: z.array(SceneSchema).min(1),
});

export type EduMotionDSL = z.infer<typeof EduMotionDSLSchema>;
export type Meta = z.infer<typeof MetaSchema>;
export type Style = z.infer<typeof StyleSchema>;
