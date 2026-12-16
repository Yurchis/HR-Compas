import type { Citation } from '../core/api';

/** A chunk label in the answer: "[ai_course/UA/HR-Paid Vacation.pdf#0]" (the chunk_id of a source). */
const LABEL = /\s?\[([^[\]\n]+#\d+)\]/g;

export interface Cited {
  /** The answer with each label as a reference number to its document, unknown labels removed. */
  readonly text: string;
  /** The documents, numbered in the order of the references (1 = the first). */
  readonly sources: readonly string[];
}

/**
 * The model cites a source by its chunk id; the employee needs the document. Labels of the same document get the
 * same number. While the answer streams the citations are not known yet: labels are hidden until `done`.
 */
export function cite(text: string, citations: readonly Citation[] = []): Cited {
  const titleOf = new Map(citations.map((c) => [c.chunk_id, c.title]));
  const sources: string[] = [];
  const number = (title: string) => {
    let n = sources.indexOf(title);
    if (n < 0) n = sources.push(title) - 1;
    return n + 1;
  };
  const replaced = text.replace(LABEL, (_, id: string) => {
    const title = titleOf.get(id);
    return title ? `<sup>${number(title)}</sup>` : '';
  });
  for (const c of citations) number(c.title); // a cited document the text does not label still is a source
  return { text: replaced, sources };
}
