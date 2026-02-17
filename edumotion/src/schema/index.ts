export {
  RegionSchema,
  TreeNodeSchema,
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
  ElementSchema,
  LayoutTypeSchema,
} from './elements.js';

export type {
  Region,
  TreeNode,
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
  Element,
  LayoutType,
} from './elements.js';

export {
  AnimationActionSchema,
  AnimationStepSchema,
  EnterActionSchema,
  ExitActionSchema,
  HighlightActionSchema,
  SwapActionSchema,
  UpdateValueActionSchema,
  InsertActionSchema,
  RemoveActionSchema,
  MoveToActionSchema,
  TransformEquationActionSchema,
  HighlightLinesActionSchema,
  TraverseActionSchema,
  AddNodeActionSchema,
  RemoveNodeActionSchema,
  AddEdgeActionSchema,
  ZoomInActionSchema,
  ZoomOutActionSchema,
  WaitActionSchema,
  ShowLabelActionSchema,
  HideLabelActionSchema,
} from './animations.js';

export type { AnimationAction, AnimationStep } from './animations.js';

export { SceneSchema, TransitionTypeSchema } from './scene.js';
export type { Scene, TransitionType } from './scene.js';

export { EduMotionDSLSchema, MetaSchema, StyleSchema } from './dsl.js';
export type { EduMotionDSL, Meta, Style } from './dsl.js';
