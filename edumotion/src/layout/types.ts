import type { Element, LayoutType, Region } from '../schema/index.js';

/**
 * A resolved element has concrete pixel positions and sizes.
 */
export interface ResolvedElement {
  id: string;
  type: Element['type'];
  x: number;          // center X in pixels
  y: number;          // center Y in pixels
  width: number;      // width in pixels
  height: number;     // height in pixels
  element: Element;   // original element data
  children?: ResolvedElement[];  // for groups
}

export interface ResolvedScene {
  sceneIndex: number;
  width: number;
  height: number;
  elements: ResolvedElement[];
}

export interface LayoutConfig {
  width: number;
  height: number;
  padding: number;
  elementGap: number;
}

/**
 * Theme-derived defaults for layout sizing.
 */
export interface ThemeConfig {
  fontSize: {
    title: number;
    subtitle: number;
    body: number;
    label: number;
    caption: number;
  };
  colors: {
    primary: string;
    accent: string;
    background: string;
    text: string;
  };
  fontFamily: string;
}
