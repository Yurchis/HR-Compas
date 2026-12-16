import type { TurnTrace } from '../core/api';
import { count, models, ms, timeline, usd } from './format';

function trace(spans: TurnTrace['spans']): TurnTrace {
  return {
    seconds: 2, model_calls: 2, tool_calls: [], critic_returns: 0, critic_unresolved: false, guards: [], searches: 1,
    retrieved: 5, dropped_turns: 0, memory_chars: 0, pii: {}, spans,
  };
}

describe('format', () => {
  it('writes times, money and counts for people', () => {
    expect([ms(12.4), ms(999), ms(1234), ms(undefined)]).toEqual(['12 ms', '999 ms', '1.23 s', '–']);
    expect([usd(0), usd(0.00004), usd(0.0123456), usd(null)]).toEqual(['$0', '<$0.0001', '$0.0123', '–']);
    expect(count(12345)).toBe('12,345');
  });

  it('places the spans on the turn\'s time axis and describes a model call', () => {
    const bars = timeline(trace([
      { stage: 'guard_in', at_ms: 0, ms: 2 },
      { stage: 'llm', at_ms: 10, ms: 490, step: 1, model: 'openai/gpt-6-luna', tokens_in: 3500, tokens_cached: 3000,
        tokens_out: 40, usd: 0.0021, ttft_ms: 310, tool_calls: 1 },
      { stage: 'tool:search_docs', at_ms: 500, ms: 300, status: 'ok', waited_ms: 12 },
      { stage: 'search.rerank', at_ms: 600, ms: 150, candidates: 30 },
      { stage: 'llm', at_ms: 800, ms: 200, step: 2, model: 'openai/gpt-6-luna' },
    ]));

    expect(bars.map((b) => [b.stage, b.kind, b.part, b.left, b.width])).toEqual([
      ['guard_in', 'check', false, 0, 0.2],
      ['llm #1', 'llm', false, 1, 49],
      ['tool:search_docs', 'tool', false, 50, 30],
      ['search.rerank', 'tool', true, 60, 15],
      ['llm #2', 'llm', false, 80, 20],
    ].map(([s, k, p, l, w]) => [s, k, p, l, Math.max(w as number, 0.4)]));
    expect(bars[1].note).toBe('openai/gpt-6-luna · 3,500 (3,000 cached) → 40 tok · $0.0021 · first token 310 ms · '
      + '1 tool call');
    expect(bars[2].note).toBe('ok · waited 12 ms for a slot');
    expect(bars[3].note).toBe('30 candidates');
    expect(timeline(trace([{ stage: 'tool:calculate', at_ms: 0, ms: 1, status: 'ok', waited_ms: 0.02 }]))[0].note)
      .toBe('ok');
  });

  it('names every model that answered, so a fallback shows', () => {
    expect(models(trace([
      { stage: 'llm', at_ms: 0, ms: 1, model: 'openai/gpt-6-luna' },
      { stage: 'llm', at_ms: 1, ms: 1, model: 'deepseek/deepseek-v4.1-flash' },
      { stage: 'llm', at_ms: 2, ms: 1, model: 'deepseek/deepseek-v4.1-flash' },
    ]))).toEqual(['openai/gpt-6-luna', 'deepseek/deepseek-v4.1-flash']);
    expect(models(null)).toEqual([]);
  });
});
