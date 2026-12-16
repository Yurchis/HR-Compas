import type { TraceSpan, TurnTrace } from '../core/api';

export function ms(value: number | null | undefined): string {
  if (value === null || value === undefined) return '–';
  return value < 1000 ? `${Math.round(value)} ms` : `${(value / 1000).toFixed(2)} s`;
}

export function usd(value: number | null | undefined): string {
  if (value === null || value === undefined) return '–';
  if (value === 0) return '$0';
  if (value < 0.0001) return '<$0.0001';
  return `$${value.toFixed(4)}`;
}

export function count(value: number | null | undefined): string {
  return value === null || value === undefined ? '–' : value.toLocaleString('en-US');
}

/** One row of the timeline: a span placed on the turn's time axis, in percent. */
export interface Bar {
  readonly stage: string;
  /** A part of the stage above it (search.embed inside tool:search_docs). */
  readonly part: boolean;
  readonly kind: 'llm' | 'tool' | 'check' | 'other';
  readonly left: number;
  readonly width: number;
  readonly ms: number;
  readonly note: string;
}

function kind(stage: string): Bar['kind'] {
  if (stage === 'llm') return 'llm';
  if (stage.startsWith('tool:') || stage.startsWith('search.')) return 'tool';
  if (stage.startsWith('guard') || stage === 'critic') return 'check';
  return 'other';
}

function note(s: TraceSpan): string {
  const parts: string[] = [];
  if (s.stage === 'llm') {
    if (s.model) parts.push(s.model);
    if (s.tokens_in !== null && s.tokens_in !== undefined) {
      parts.push(`${count(s.tokens_in)}${s.tokens_cached ? ` (${count(s.tokens_cached)} cached)` : ''} → `
        + `${count(s.tokens_out)} tok`);
    }
    if (s.usd !== null && s.usd !== undefined) parts.push(usd(s.usd));
    if (s.ttft_ms !== null && s.ttft_ms !== undefined) parts.push(`first token ${ms(s.ttft_ms)}`);
    if (s.tool_calls) parts.push(`${s.tool_calls} tool call${s.tool_calls > 1 ? 's' : ''}`);
    if (s.error) parts.push(`failed: ${s.error}`);
  }
  if (s.status) parts.push(s.status);
  if (s.waited_ms && s.waited_ms >= 1) parts.push(`waited ${ms(s.waited_ms)} for a slot`);
  if (s.candidates) parts.push(`${s.candidates} candidates`);
  if (s.model_load) parts.push('model loaded');
  return parts.join(' · ');
}

/** The spans of a turn as a timeline: where each stage starts and how long it takes, relative to the turn. */
export function timeline(trace: TurnTrace): Bar[] {
  const spans = trace.spans ?? [];
  const total = Math.max(1, ...spans.map((s) => s.at_ms + s.ms));
  return spans.map((s) => ({
    stage: s.stage === 'llm' && s.step ? `llm #${s.step}` : s.stage,
    part: s.stage.includes('.'),
    kind: kind(s.stage),
    left: (s.at_ms / total) * 100,
    width: Math.max((s.ms / total) * 100, 0.4),
    ms: s.ms,
    note: note(s),
  }));
}

/** The models that answered the turn's calls, in order, each once: two of them mean a fallback. */
export function models(trace: TurnTrace | null | undefined): string[] {
  return [...new Set((trace?.spans ?? []).filter((s) => s.stage === 'llm' && s.model).map((s) => s.model!))];
}
