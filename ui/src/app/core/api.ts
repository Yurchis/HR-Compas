import { Injectable, InjectionToken, inject } from '@angular/core';

import type { components } from './api-schema';
import { ApiError } from './api-error';
import { SseParser } from './sse';

// The contract: api-schema.ts is generated from the API's OpenAPI schema (make ui-types), never edited by hand.
type Schemas = components['schemas'];
export type AskIn = Schemas['AskIn'];
export type AskOut = Schemas['AskOut'];
export type ActionOut = Schemas['ActionOut'];
export type Citation = Schemas['Citation'];
export type ErrorBody = Schemas['ErrorBody'];
export type MeOut = Schemas['MeOut'];
export type EndOut = Schemas['EndOut'];
export type TurnTrace = Schemas['TurnTrace'];
export type TraceSpan = Schemas['TraceSpan'];

/** The events of POST /v1/ask/stream (hr_compass/api/routes/chat.py). */
export type Progress = { stage: string; step?: number; name?: string; status?: string };
export type StreamEvent =
  | { event: 'start'; data: { conversation_id: string } }
  | { event: 'progress'; data: Progress }
  | { event: 'token'; data: { text: string } }
  | { event: 'reset'; data: { reason: string } }
  | { event: 'done'; data: AskOut }
  | { event: 'error'; data: ErrorBody };

/** Where the API is: '' = the origin of the page (the dev server and nginx both proxy /v1 to the API). */
export const API_BASE_URL = new InjectionToken<string>('API_BASE_URL', { providedIn: 'root', factory: () => '' });

/** The HTTP client of HR Compass. Every call is for one employee: the X-User-Id header. */
@Injectable({ providedIn: 'root' })
export class ApiClient {
  private readonly base = inject(API_BASE_URL);

  me(userId: string): Promise<MeOut> {
    return this.json('GET', '/v1/me', userId);
  }

  confirmAction(userId: string, actionId: string): Promise<ActionOut> {
    return this.json('POST', `/v1/actions/${encodeURIComponent(actionId)}/confirm`, userId);
  }

  rejectAction(userId: string, actionId: string): Promise<ActionOut> {
    return this.json('POST', `/v1/actions/${encodeURIComponent(actionId)}/reject`, userId);
  }

  endConversation(userId: string, conversationId: string): Promise<EndOut> {
    return this.json('POST', `/v1/conversations/${encodeURIComponent(conversationId)}/end`, userId);
  }

  /**
   * One turn as a stream: `onEvent` gets every event as it arrives. Resolves when the stream ends; rejects with an
   * ApiError when the request fails its checks (the status comes before the stream), or with the abort.
   */
  async askStream(userId: string, body: AskIn, onEvent: (event: StreamEvent) => void,
                  signal: AbortSignal): Promise<void> {
    const res = await fetch(`${this.base}/v1/ask/stream`, {
      method: 'POST',
      headers: { ...this.headers(userId), 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok) throw await ApiError.fromResponse(res);
    if (!res.body) throw new ApiError('http_error', 'The answer stream is empty.', res.status);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    const parser = new SseParser();
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        for (const message of parser.feed(decoder.decode(value, { stream: true }))) {
          onEvent({ event: message.event, data: JSON.parse(message.data) } as StreamEvent);
        }
      }
    } finally {
      reader.releaseLock();
    }
  }

  private headers(userId: string): Record<string, string> {
    return { 'X-User-Id': userId };
  }

  private async json<T>(method: string, path: string, userId: string): Promise<T> {
    const res = await fetch(`${this.base}${path}`, { method, headers: this.headers(userId) });
    if (!res.ok) throw await ApiError.fromResponse(res);
    return (await res.json()) as T;
  }
}
