import { z } from 'zod';

// ─── Region (for freeform layout) ────────────────────────
export const RegionSchema = z.object({
  col: z.number().int().min(1).max(12),
  row: z.number().int().min(1).max(12),
  colSpan: z.number().int().min(1).max(12).default(1),
  rowSpan: z.number().int().min(1).max(12).default(1),
});
export type Region = z.infer<typeof RegionSchema>;

// ─── Tree Node ───────────────────────────────────────────
export interface TreeNode {
  value: string | number;
  id?: string;
  children?: TreeNode[];
}

export const TreeNodeSchema: z.ZodType<TreeNode> = z.lazy(() =>
  z.object({
    value: z.union([z.string(), z.number()]),
    id: z.string().optional(),
    children: z.array(TreeNodeSchema).optional(),
  })
);

// ─── Layout Type ─────────────────────────────────────────
export const LayoutTypeSchema = z.enum([
  'center', 'top-bottom', 'left-right', 'grid', 'stacked', 'tree', 'freeform',
]);
export type LayoutType = z.infer<typeof LayoutTypeSchema>;

// ─── TEXT ─────────────────────────────────────────────────
export const TextElementSchema = z.object({
  type: z.literal('text'),
  id: z.string(),
  content: z.string(),
  variant: z.enum(['title', 'subtitle', 'body', 'label', 'caption']).default('body'),
  emphasis: z.enum(['none', 'bold', 'highlight', 'underline']).optional(),
  color: z.string().optional(),
  region: RegionSchema.optional(),
});
export type TextElement = z.infer<typeof TextElementSchema>;

// ─── EQUATION (LaTeX) ────────────────────────────────────
export const EquationElementSchema = z.object({
  type: z.literal('equation'),
  id: z.string(),
  latex: z.string(),
  variant: z.enum(['inline', 'display']).default('display'),
  color: z.string().optional(),
  region: RegionSchema.optional(),
});
export type EquationElement = z.infer<typeof EquationElementSchema>;

// ─── ARRAY / LIST ────────────────────────────────────────
export const ArrayElementSchema = z.object({
  type: z.literal('array'),
  id: z.string(),
  data: z.array(z.union([z.number(), z.string()])),
  showIndices: z.boolean().default(true),
  cellShape: z.enum(['square', 'rounded', 'circle']).default('rounded'),
  orientation: z.enum(['horizontal', 'vertical']).default('horizontal'),
  labels: z.array(z.object({
    index: z.number().int(),
    text: z.string(),
    position: z.enum(['above', 'below']).optional(),
  })).optional(),
  region: RegionSchema.optional(),
});
export type ArrayElement = z.infer<typeof ArrayElementSchema>;

// ─── TREE ────────────────────────────────────────────────
export const TreeElementSchema = z.object({
  type: z.literal('tree'),
  id: z.string(),
  root: TreeNodeSchema,
  variant: z.enum(['binary', 'general', 'trie']).default('binary'),
  nodeShape: z.enum(['circle', 'square', 'rounded']).default('circle'),
  orientation: z.enum(['top-down', 'left-right']).default('top-down'),
  region: RegionSchema.optional(),
});
export type TreeElement = z.infer<typeof TreeElementSchema>;

// ─── GRAPH (nodes + edges) ───────────────────────────────
export const GraphElementSchema = z.object({
  type: z.literal('graph'),
  id: z.string(),
  nodes: z.array(z.object({
    id: z.string(),
    label: z.string(),
    position: z.literal('auto').optional(),
  })),
  edges: z.array(z.object({
    from: z.string(),
    to: z.string(),
    label: z.string().optional(),
    directed: z.boolean().optional(),
    weight: z.number().optional(),
  })),
  layoutAlgorithm: z.enum(['force', 'circular', 'layered']).default('force'),
  region: RegionSchema.optional(),
});
export type GraphElement = z.infer<typeof GraphElementSchema>;

// ─── CODE BLOCK ──────────────────────────────────────────
export const CodeBlockElementSchema = z.object({
  type: z.literal('code'),
  id: z.string(),
  language: z.string(),
  code: z.string(),
  showLineNumbers: z.boolean().default(true),
  highlightLines: z.array(z.number().int()).optional(),
  region: RegionSchema.optional(),
});
export type CodeBlockElement = z.infer<typeof CodeBlockElementSchema>;

// ─── NUMBER LINE ─────────────────────────────────────────
export const NumberLineElementSchema = z.object({
  type: z.literal('numberline'),
  id: z.string(),
  min: z.number(),
  max: z.number(),
  step: z.number().optional(),
  points: z.array(z.object({
    value: z.number(),
    label: z.string().optional(),
    color: z.string().optional(),
  })).optional(),
  region: RegionSchema.optional(),
});
export type NumberLineElement = z.infer<typeof NumberLineElementSchema>;

// ─── COORDINATE PLANE ────────────────────────────────────
export const CoordinatePlaneElementSchema = z.object({
  type: z.literal('coordinate-plane'),
  id: z.string(),
  xRange: z.tuple([z.number(), z.number()]),
  yRange: z.tuple([z.number(), z.number()]),
  functions: z.array(z.object({
    expression: z.string(),
    color: z.string().optional(),
    label: z.string().optional(),
  })).optional(),
  points: z.array(z.object({
    x: z.number(),
    y: z.number(),
    label: z.string().optional(),
    color: z.string().optional(),
  })).optional(),
  showGrid: z.boolean().default(true),
  region: RegionSchema.optional(),
});
export type CoordinatePlaneElement = z.infer<typeof CoordinatePlaneElementSchema>;

// ─── TABLE ───────────────────────────────────────────────
export const TableElementSchema = z.object({
  type: z.literal('table'),
  id: z.string(),
  headers: z.array(z.string()),
  rows: z.array(z.array(z.union([z.string(), z.number()]))),
  highlightCells: z.array(z.object({
    row: z.number().int(),
    col: z.number().int(),
    color: z.string().optional(),
  })).optional(),
  region: RegionSchema.optional(),
});
export type TableElement = z.infer<typeof TableElementSchema>;

// ─── SHAPE ───────────────────────────────────────────────
export const ShapeElementSchema = z.object({
  type: z.literal('shape'),
  id: z.string(),
  shape: z.enum(['circle', 'rectangle', 'triangle', 'ellipse', 'line', 'polygon']),
  color: z.string().optional(),
  fill: z.boolean().default(true),
  label: z.string().optional(),
  size: z.enum(['small', 'medium', 'large']).default('medium'),
  region: RegionSchema.optional(),
});
export type ShapeElement = z.infer<typeof ShapeElementSchema>;

// ─── ARROW / CONNECTOR ──────────────────────────────────
export const ArrowElementSchema = z.object({
  type: z.literal('arrow'),
  id: z.string(),
  from: z.string(),
  to: z.string(),
  label: z.string().optional(),
  style: z.enum(['solid', 'dashed', 'dotted']).optional(),
  color: z.string().optional(),
  curve: z.enum(['straight', 'arc']).default('straight'),
});
export type ArrowElement = z.infer<typeof ArrowElementSchema>;

// ─── CALLOUT / ANNOTATION ────────────────────────────────
export const CalloutElementSchema = z.object({
  type: z.literal('callout'),
  id: z.string(),
  target: z.string(),
  content: z.string(),
  position: z.enum(['above', 'below', 'left', 'right', 'auto']).default('auto'),
  style: z.enum(['speech', 'thought', 'note', 'arrow']).default('arrow'),
});
export type CalloutElement = z.infer<typeof CalloutElementSchema>;

// ─── IMAGE ───────────────────────────────────────────────
export const ImageElementSchema = z.object({
  type: z.literal('image'),
  id: z.string(),
  src: z.string(),
  alt: z.string(),
  fit: z.enum(['contain', 'cover', 'fill']).default('contain'),
  region: RegionSchema.optional(),
});
export type ImageElement = z.infer<typeof ImageElementSchema>;

// ─── Element Union (explicit interface to avoid circular inference) ────

export type Element =
  | TextElement
  | EquationElement
  | ArrayElement
  | TreeElement
  | GraphElement
  | CodeBlockElement
  | NumberLineElement
  | CoordinatePlaneElement
  | TableElement
  | ShapeElement
  | ArrowElement
  | GroupElement
  | CalloutElement
  | ImageElement;

export interface GroupElement {
  type: 'group';
  id: string;
  children: Element[];
  layout?: LayoutType;
  border?: boolean;
  label?: string;
  region?: Region;
}

// Runtime schemas (GroupElement uses explicit interface to break circular ref)
export const GroupElementSchema: z.ZodType<GroupElement> = z.lazy(() =>
  z.object({
    type: z.literal('group'),
    id: z.string(),
    children: z.array(ElementSchema),
    layout: LayoutTypeSchema.optional(),
    border: z.boolean().optional(),
    label: z.string().optional(),
    region: z.object({
      col: z.number().int().min(1).max(12),
      row: z.number().int().min(1).max(12),
      colSpan: z.number().int().min(1).max(12).optional(),
      rowSpan: z.number().int().min(1).max(12).optional(),
    }).optional(),
  }) as unknown as z.ZodType<GroupElement>
);

export const ElementSchema = z.union([
  TextElementSchema,
  EquationElementSchema,
  ArrayElementSchema,
  TreeElementSchema,
  GraphElementSchema,
  CodeBlockElementSchema,
  NumberLineElementSchema,
  CoordinatePlaneElementSchema,
  TableElementSchema,
  ShapeElementSchema,
  ArrowElementSchema,
  GroupElementSchema,
  CalloutElementSchema,
  ImageElementSchema,
]);
