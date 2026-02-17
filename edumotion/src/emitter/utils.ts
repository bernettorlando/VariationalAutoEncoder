/**
 * Utility functions for code generation.
 */

/** Indent a block of text by the given number of spaces. */
export function indent(text: string, spaces: number): string {
  const prefix = ' '.repeat(spaces);
  return text
    .split('\n')
    .map((line) => (line.trim() ? prefix + line : line))
    .join('\n');
}

/** Escape a string for use in a TypeScript string literal. */
export function escapeString(s: string): string {
  return s
    .replace(/\\/g, '\\\\')
    .replace(/'/g, "\\'")
    .replace(/\n/g, '\\n')
    .replace(/\r/g, '\\r')
    .replace(/\t/g, '\\t');
}

/** Convert a camelCase or kebab-case string to a valid TS identifier. */
export function toIdentifier(s: string): string {
  return s
    .replace(/[^a-zA-Z0-9_]/g, '_')
    .replace(/^(\d)/, '_$1');
}

/** Generate a unique variable name from an element ID. */
export function elementVar(id: string): string {
  return toIdentifier(id);
}

/** Format a number for code output (max 1 decimal). */
export function num(n: number): string {
  return Number.isInteger(n) ? n.toString() : n.toFixed(1);
}
