import { vi } from 'vitest';

/** A request the page made, as the fake server saw it. */
export interface Seen {
  readonly method: string;
  readonly path: string;
  readonly userId: string | null;
  readonly body: unknown;
  readonly signal?: AbortSignal;
}

type Handler = (request: Seen) => Response | Promise<Response>;

/**
 * The network boundary of the tests: `fetch` answers from routes ("POST /v1/ask/stream"), everything else is the
 * real code (client, SSE parser, stores, components). Unknown routes answer 404 in the API's error shape.
 */
export class FakeApi {
  readonly seen: Seen[] = [];
  private readonly routes = new Map<string, Handler>();

  constructor() {
    vi.stubGlobal('fetch', vi.fn((input: string, init: RequestInit = {}) => this.handle(input, init)));
  }

  on(route: string, handler: Handler): this {
    this.routes.set(route, handler);
    return this;
  }

  restore(): void {
    vi.unstubAllGlobals();
  }

  private async handle(input: string, init: RequestInit): Promise<Response> {
    const method = init.method ?? 'GET';
    const path = new URL(input, 'http://ui.test').pathname;
    const headers = new Headers(init.headers);
    if (init.signal?.aborted) throw new DOMException('The operation was aborted.', 'AbortError');
    const request: Seen = {
      method, path, userId: headers.get('X-User-Id'),
      body: typeof init.body === 'string' ? JSON.parse(init.body) : undefined,
      signal: init.signal ?? undefined,
    };
    this.seen.push(request);
    const handler = this.routes.get(`${method} ${path}`);
    return handler ? handler(request) : error(404, 'not_found', `${path} not found`);
  }
}

export function json(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status, headers: { 'Content-Type': 'application/json', 'X-Request-ID': 'req-1', ...headers },
  });
}

export function error(status: number, code: string, message: string, headers: Record<string, string> = {}): Response {
  return json({ error: { code, message, request_id: 'req-err' } }, status, headers);
}

/** A text/event-stream, cut into pieces at awkward places, as a network would deliver it. */
export function sse(events: [string, unknown][], pieceSize = 7): Response {
  const text = events.map(([event, data]) => `event: ${event}\r\ndata: ${JSON.stringify(data)}\r\n\r\n`).join('');
  const bytes = new TextEncoder().encode(text);
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let i = 0; i < bytes.length; i += pieceSize) controller.enqueue(bytes.slice(i, i + pieceSize));
      controller.close();
    },
  });
  return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
}

/** A stream that sends `events`, then stays open until the request is aborted. */
export function openSse(events: [string, unknown][], signal: AbortSignal): Response {
  const text = events.map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`).join('');
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(text));
      signal.addEventListener('abort', () => controller.error(new DOMException('aborted', 'AbortError')));
    },
  });
  return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
}

export const ME_UA = {
  profile: { employee_id: 'UA-001', name: 'Olena K.', country: 'UA', position: 'QA engineer', employment: 'employee' },
  budget: { daily_usd: 0.5, spent_usd: 0.1, rate_per_minute: 10 },
};

export function answer(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    answer: 'You have **24** days of paid vacation.', conversation_id: 'a'.repeat(32), request_id: 'req-1',
    cached: false, partial: false, stop: 'answer', model: 'test-model',
    citations: [{ chunk_id: 'c1', title: 'Vacation policy' }, { chunk_id: 'c2', title: 'Vacation policy' }],
    pending_actions: [], usage: { tokens_in: 7000, tokens_cached: 3000, tokens_out: 60, usd: 0.0042 },
    trace: {
      seconds: 1.5, model_calls: 2, tool_calls: [{ name: 'search_docs', status: 'ok', step: 1 }], critic_returns: 0,
      critic_unresolved: false, guards: [{ stage: 'input', decision: 'allow', ms: 0.4 }], searches: 1, retrieved: 5,
      dropped_turns: 0, memory_chars: 120, pii: {},
      spans: [
        { stage: 'guard_in', at_ms: 0, ms: 0.4 },
        { stage: 'llm', at_ms: 5, ms: 600, step: 1, model: 'test-model', tokens_in: 3500, tokens_out: 20, usd: 0.002 },
        { stage: 'tool:search_docs', at_ms: 610, ms: 250, status: 'ok' },
        { stage: 'llm', at_ms: 870, ms: 620, step: 2, model: 'test-model', tokens_in: 3500, tokens_out: 40,
          usd: 0.0022, ttft_ms: 300 },
      ],
    },
    ...overrides,
  };
}

/** Lets the promises queued so far (fetch, stream reads) run. */
export async function settle(): Promise<void> {
  for (let i = 0; i < 20; i++) await new Promise((resolve) => setTimeout(resolve, 0));
}
