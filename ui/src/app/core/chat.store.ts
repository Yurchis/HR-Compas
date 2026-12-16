import { Injectable, effect, inject, signal, untracked } from '@angular/core';

import { ApiClient, type ActionOut, type AskOut, type Citation, type Progress, type StreamEvent } from './api';
import { ApiError, describeError } from './api-error';
import { EmployeeStore } from './employee.store';

export type MessageState = 'pending' | 'streaming' | 'done' | 'stopped' | 'error';

/** An invoice or a claim the assistant prepared: it runs only when the employee confirms it. */
export interface ActionView {
  readonly action: ActionOut;
  readonly busy: boolean;
  readonly error?: string;
}

/** One line of a turn's log, as the page saw the stream. */
export interface TurnLog {
  /** From the moment the question was sent. */
  readonly atMs: number;
  readonly kind: 'request' | 'model' | 'tool' | 'answer' | 'warn' | 'error';
  readonly text: string;
}

/** What the page knows about one turn: its own timings of the stream, and the server's final answer. */
export interface TurnInfo {
  readonly question: string;
  readonly log: readonly TurnLog[];
  readonly tokenEvents: number;
  /** The first piece of the answer on the screen (a piece later reset counts too: it was shown). */
  readonly firstTokenMs?: number;
  /** Until `done`, `error`, the stop or the failure. */
  readonly totalMs?: number;
  /** The `done` payload: model, usage, stop, the server's trace. */
  readonly result?: AskOut;
  readonly errorCode?: string;
}

export interface ChatMessage {
  readonly id: number;
  readonly role: 'user' | 'assistant';
  readonly text: string;
  readonly state: MessageState;
  /** What the assistant is doing while there is no text yet. */
  readonly activity?: string;
  readonly citations?: readonly Citation[];
  readonly actions?: readonly ActionView[];
  /** The turn stopped on a limit: the answer says what was done. */
  readonly partial?: boolean;
  readonly error?: string;
  /** To quote when reporting a problem. */
  readonly requestId?: string;
  /** The assistant's turn: its log, timings, cost and trace (the details panel). */
  readonly turn?: TurnInfo;
}

const TOOLS: Record<string, string> = {
  search_docs: 'Searching the HR documents…',
  get_employee_profile: 'Reading your profile…',
  calculate: 'Calculating…',
  days_between: 'Counting the days…',
  business_days: 'Counting the working days…',
  convert_currency: 'Converting the currency…',
  draft_hr_letter: 'Drafting the letter…',
  create_contractor_invoice: 'Preparing the invoice…',
  submit_claim: 'Preparing the claim…',
};

function progressLog(p: Progress): Pick<TurnLog, 'kind' | 'text'> {
  if (p.stage === 'model') return { kind: 'model', text: p.step ? `model call ${p.step} started` : 'model call started' };
  if (p.stage === 'tool') return { kind: 'tool', text: `tool ${p.name ?? '?'}: ${p.status ?? 'done'}` };
  if (p.stage === 'critic') return { kind: 'warn', text: 'critic sent the answer back for a fix' };
  return { kind: 'model', text: p.stage };
}

function activity(progress: Progress): string {
  if (progress.stage === 'tool') return TOOLS[progress.name ?? ''] ?? 'Working on it…';
  if (progress.stage === 'critic') return 'Checking the answer…';
  return 'Thinking…';
}

/**
 * The conversation of the signed-in employee with the assistant, over POST /v1/ask/stream. A new employee starts
 * from an empty chat; "New conversation" closes the current one, so its summary goes to the employee's memory.
 */
@Injectable({ providedIn: 'root' })
export class ChatStore {
  private readonly api = inject(ApiClient);
  private readonly employees = inject(EmployeeStore);

  readonly messages = signal<readonly ChatMessage[]>([]);
  readonly conversationId = signal<string | null>(null);
  readonly busy = signal(false);

  private owner: string | null = null;
  private controller: AbortController | null = null;
  private nextId = 1;

  constructor() {
    effect(() => {
      const id = this.employees.id();
      untracked(() => this.switchTo(id));
    });
  }

  async send(raw: string): Promise<void> {
    const question = raw.trim();
    const userId = this.employees.id();
    if (!question || !userId || this.busy()) return;
    this.switchTo(userId);

    const controller = new AbortController();
    this.controller = controller;
    this.busy.set(true);
    this.append({ role: 'user', text: question, state: 'done' });
    const before = this.conversationId();
    const started = performance.now();
    const at = () => Math.round(performance.now() - started);
    const reply = this.append({
      role: 'assistant', text: '', state: 'pending', activity: 'Thinking…',
      turn: { question, tokenEvents: 0, log: [{ atMs: 0, kind: 'request', text: before
        ? `POST /v1/ask/stream (conversation ${before.slice(0, 8)})` : 'POST /v1/ask/stream (new conversation)' }] },
    });
    try {
      await this.api.askStream(userId, before ? { question, conversation_id: before } : { question },
        (event) => this.onEvent(reply, event, at()), controller.signal);
      const cut = this.messages().find((m) => m.id === reply && (m.state === 'pending' || m.state === 'streaming'));
      if (cut) {
        this.log(reply, at(), 'error', 'the stream ended without an answer', true);
        this.update(reply, (m) => ({ ...m, state: 'error', activity: undefined,
          error: 'The answer was cut off. Please ask again.' }));
      }
    } catch (e) {
      if (controller.signal.aborted) {
        // the server saves nothing for a cut turn: a conversation it only started does not exist
        if (this.owner === userId) this.conversationId.set(before);
        this.log(reply, at(), 'warn', 'stopped by the employee: the server cancels the turn', true);
        this.update(reply, (m) => ({ ...m, state: 'stopped', activity: undefined }));
      } else {
        this.log(reply, at(), 'error', e instanceof ApiError
          ? `HTTP ${e.status} ${e.code}${e.retryAfter !== null ? `, Retry-After ${e.retryAfter} s` : ''}`
          : 'network error: no answer from the server', true);
        this.fail(reply, e, before);
      }
    } finally {
      if (this.controller === controller) {
        this.controller = null;
        this.busy.set(false);
      }
      void this.employees.refresh();
    }
  }

  /** Stop the answer being generated: the server cancels the turn. */
  stop(): void {
    this.controller?.abort();
  }

  /** Close the current conversation (its summary goes to memory) and start an empty one. */
  newConversation(): void {
    const userId = this.employees.id();
    const conversationId = this.conversationId();
    this.clear();
    if (userId && conversationId) {
      // housekeeping in the background: the chat is already empty, a failure only means no summary is kept
      this.api.endConversation(userId, conversationId).catch(() => undefined);
    }
  }

  async decide(messageId: number, actionId: string, decision: 'confirm' | 'reject'): Promise<void> {
    const userId = this.employees.id();
    if (!userId) return;
    this.updateAction(messageId, actionId, (a) => ({ ...a, busy: true, error: undefined }));
    try {
      const action = decision === 'confirm' ? await this.api.confirmAction(userId, actionId)
        : await this.api.rejectAction(userId, actionId);
      this.updateAction(messageId, actionId, () => ({ action, busy: false }));
    } catch (e) {
      this.updateAction(messageId, actionId, (a) => ({ ...a, busy: false, error: describeError(e) }));
    }
  }

  private onEvent(id: number, event: StreamEvent, atMs: number): void {
    switch (event.event) {
      case 'start':
        this.conversationId.set(event.data.conversation_id);
        this.log(id, atMs, 'request', `stream started, conversation ${event.data.conversation_id.slice(0, 8)}`);
        break;
      case 'progress': {
        const line = progressLog(event.data);
        this.log(id, atMs, line.kind, line.text);
        this.update(id, (m) => ({ ...m, activity: activity(event.data) }));
        break;
      }
      case 'token':
        this.update(id, (m) => {
          const turn = m.turn!;
          const first = turn.firstTokenMs === undefined;
          return {
            ...m, state: 'streaming', activity: undefined, text: m.text + event.data.text,
            turn: {
              ...turn, tokenEvents: turn.tokenEvents + 1, firstTokenMs: first ? atMs : turn.firstTokenMs,
              log: first ? [...turn.log, { atMs, kind: 'answer', text: 'first token on the screen' }] : turn.log,
            },
          };
        });
        break;
      case 'reset': // the text so far was not the answer: the model turned to a tool, or the critic sent it back
        this.log(id, atMs, 'warn', `reset (${event.data.reason}): the text shown so far is dropped`);
        this.update(id, (m) => ({ ...m, state: 'pending', text: '', activity: 'Thinking…' }));
        break;
      case 'done': {
        const out = event.data;
        this.conversationId.set(out.conversation_id);
        this.log(id, atMs, 'answer', `done: ${out.stop}${out.cached ? ', from the cache' : ''}`
          + `${out.partial ? ', partial' : ''}`);
        this.update(id, (m) => ({
          ...m, state: 'done', text: out.answer, activity: undefined, partial: out.partial,
          citations: out.citations ?? [], requestId: out.request_id,
          actions: (out.pending_actions ?? []).map((action) => ({ action, busy: false })),
          turn: { ...m.turn!, result: out, totalMs: atMs },
        }));
        break;
      }
      case 'error':
        this.log(id, atMs, 'error', `error event: ${event.data.error.code}`, true);
        this.fail(id, ApiError.fromBody(event.data), null);
        break;
    }
  }

  private fail(id: number, error: unknown, sentConversation: string | null): void {
    let text = describeError(error);
    if (error instanceof ApiError && error.code === 'not_found' && sentConversation) {
      // the conversation expired on the server: the next question starts a new one
      this.conversationId.set(null);
      text = 'This conversation has expired. Ask again: your question starts a new conversation.';
    }
    this.update(id, (m) => ({
      ...m, state: 'error', activity: undefined, error: text,
      requestId: error instanceof ApiError ? error.requestId ?? undefined : undefined,
      turn: m.turn && { ...m.turn, errorCode: error instanceof ApiError ? error.code : 'network' },
    }));
  }

  /** A line of the turn's log; `end`: the turn ended with it (its time is the turn's total). */
  private log(id: number, atMs: number, kind: TurnLog['kind'], text: string, end = false): void {
    this.update(id, (m) => m.turn ? {
      ...m, turn: { ...m.turn, log: [...m.turn.log, { atMs, kind, text }], totalMs: end ? atMs : m.turn.totalMs },
    } : m);
  }

  private switchTo(id: string | null): void {
    if (id === this.owner) return;
    this.owner = id;
    this.clear();
  }

  private clear(): void {
    this.controller?.abort();
    this.controller = null;
    this.busy.set(false);
    this.messages.set([]);
    this.conversationId.set(null);
  }

  private append(message: Omit<ChatMessage, 'id'>): number {
    const id = this.nextId++;
    this.messages.update((list) => [...list, { id, ...message }]);
    return id;
  }

  private update(id: number, change: (message: ChatMessage) => ChatMessage): void {
    this.messages.update((list) => list.map((m) => (m.id === id ? change(m) : m)));
  }

  private updateAction(messageId: number, actionId: string, change: (view: ActionView) => ActionView): void {
    this.update(messageId, (m) => ({
      ...m, actions: m.actions?.map((a) => (a.action.action_id === actionId ? change(a) : a)),
    }));
  }
}
