import { TestBed } from '@angular/core/testing';

import { FakeApi, ME_UA, answer, error, json, openSse, sse } from '../../testing/fake-api';
import { ChatStore } from './chat.store';
import { EmployeeStore } from './employee.store';

const CONVERSATION = 'a'.repeat(32);

describe('ChatStore', () => {
  let api: FakeApi;
  let chat: ChatStore;
  let employees: EmployeeStore;

  beforeEach(async () => {
    sessionStorage.clear();
    api = new FakeApi().on('GET /v1/me', () => json(ME_UA));
    employees = TestBed.inject(EmployeeStore);
    chat = TestBed.inject(ChatStore);
    await employees.signIn('UA-001');
    TestBed.tick();
  });

  afterEach(() => api.restore());

  const reply = () => chat.messages().at(-1)!;

  it('shows the final answer of the stream with its sources and continues the conversation', async () => {
    api.on('POST /v1/ask/stream', () => sse([
      ['start', { conversation_id: CONVERSATION }],
      ['progress', { stage: 'model', step: 1 }],
      ['token', { text: 'Let me check' }],
      ['reset', { reason: 'tool_calls' }],
      ['progress', { stage: 'tool', name: 'search_docs', status: 'ok' }],
      ['token', { text: 'You have 24' }],
      ['done', answer()],
    ]));

    await chat.send('How many vacation days do I have?');

    expect(chat.messages().map((m) => [m.role, m.state])).toEqual([['user', 'done'], ['assistant', 'done']]);
    expect(reply().text).toBe('You have **24** days of paid vacation.');
    expect(reply().citations?.map((c) => c.title)).toEqual(['Vacation policy', 'Vacation policy']);
    expect(chat.busy()).toBe(false);

    await chat.send('And next year?');
    const asks = api.seen.filter((r) => r.path === '/v1/ask/stream');
    expect(asks.map((r) => r.body)).toEqual([
      { question: 'How many vacation days do I have?' },
      { question: 'And next year?', conversation_id: CONVERSATION },
    ]);
    expect(asks.every((r) => r.userId === 'UA-001')).toBe(true);
  });

  it('keeps the log of a turn, its timings and the server\'s trace', async () => {
    api.on('POST /v1/ask/stream', () => sse([
      ['start', { conversation_id: CONVERSATION }],
      ['progress', { stage: 'model', step: 1 }],
      ['token', { text: 'Let me' }],
      ['reset', { reason: 'tool_calls' }],
      ['progress', { stage: 'tool', name: 'search_docs', status: 'ok' }],
      ['progress', { stage: 'model', step: 2 }],
      ['token', { text: 'You have' }],
      ['token', { text: ' 24' }],
      ['done', answer()],
    ]));

    await chat.send('How many vacation days do I have?');

    const turn = reply().turn!;
    expect(turn.question).toBe('How many vacation days do I have?');
    expect(turn.log.map((l) => [l.kind, l.text])).toEqual([
      ['request', 'POST /v1/ask/stream (new conversation)'],
      ['request', 'stream started, conversation aaaaaaaa'],
      ['model', 'model call 1 started'],
      ['answer', 'first token on the screen'],
      ['warn', 'reset (tool_calls): the text shown so far is dropped'],
      ['tool', 'tool search_docs: ok'],
      ['model', 'model call 2 started'],
      ['answer', 'done: answer'],
    ]);
    expect(turn.tokenEvents).toBe(3);
    expect(turn.firstTokenMs).toBeGreaterThanOrEqual(0);
    expect(turn.totalMs).toBeGreaterThanOrEqual(turn.firstTokenMs!);
    expect(turn.log.map((l) => l.atMs)).toEqual([...turn.log.map((l) => l.atMs)].sort((a, b) => a - b));
    expect(turn.result?.trace?.model_calls).toBe(2);
    expect(turn.result?.usage.usd).toBe(0.0042);
  });

  it('explains a rate limit with the wait from Retry-After, and logs it', async () => {
    api.on('POST /v1/ask/stream', () => error(429, 'rate_limited', 'Too many requests', { 'Retry-After': '42' }));

    await chat.send('hi');

    expect(reply().state).toBe('error');
    expect(reply().error).toBe('Too many questions in a minute. Try again in 42 s.');
    expect(reply().requestId).toBe('req-err');
    expect(reply().turn?.log.at(-1)).toMatchObject({ kind: 'error', text: 'HTTP 429 rate_limited, Retry-After 42 s' });
    expect(reply().turn?.errorCode).toBe('rate_limited');
    expect(reply().turn?.totalMs).toBeGreaterThanOrEqual(0);
  });

  it('shows an error event of the stream', async () => {
    api.on('POST /v1/ask/stream', () => sse([
      ['start', { conversation_id: CONVERSATION }],
      ['error', { error: { code: 'model_unavailable', message: 'down', request_id: 'req-9' } }],
    ]));

    await chat.send('hi');

    expect(reply()).toMatchObject({ state: 'error', error: 'The assistant is not available right now.',
      requestId: 'req-9' });
  });

  it('stops an answer on request and forgets the conversation the cut turn started', async () => {
    api.on('POST /v1/ask/stream', (request) => openSse([
      ['start', { conversation_id: CONVERSATION }],
      ['token', { text: 'Partly' }],
    ], request.signal!));

    const sending = chat.send('hi');
    await vi.waitFor(() => expect(reply().text).toBe('Partly'));
    chat.stop();
    await sending;

    expect(reply().state).toBe('stopped');
    expect(chat.conversationId()).toBeNull();
    expect(chat.busy()).toBe(false);
  });

  it('starts over when the conversation expired on the server', async () => {
    api.on('POST /v1/ask/stream', () => sse([['done', answer()]]));
    await chat.send('first');
    api.on('POST /v1/ask/stream', () => error(404, 'not_found', 'conversation not found'));

    await chat.send('second');

    expect(reply().error).toContain('This conversation has expired');
    expect(chat.conversationId()).toBeNull();
  });

  it('confirms an action the assistant prepared', async () => {
    const action = {
      action_id: 'act-1', tool: 'submit_claim', args: { claim_type: 'commuter_benefit', amount: 40 },
      status: 'pending', created: '2026-12-14T10:00:00Z', expires_at: '2026-12-15T10:00:00Z',
    };
    api.on('POST /v1/ask/stream', () => sse([['done', answer({ pending_actions: [action] })]]));
    api.on('POST /v1/actions/act-1/confirm', () => json({ ...action, status: 'done', result: { claim_id: 'CL-7' } }));
    await chat.send('Submit my commuter benefit claim for 40');

    await chat.decide(reply().id, 'act-1', 'confirm');

    expect(reply().actions?.[0].action).toMatchObject({ status: 'done', result: { claim_id: 'CL-7' } });
    expect(api.seen.find((r) => r.path === '/v1/actions/act-1/confirm')).toMatchObject({ method: 'POST', userId: 'UA-001' });
  });

  it('closes the conversation on "New conversation", so its summary is kept', async () => {
    api.on('POST /v1/ask/stream', () => sse([['done', answer()]]));
    api.on(`POST /v1/conversations/${CONVERSATION}/end`, () => json({ conversation_id: CONVERSATION, episode: 'x' }));
    await chat.send('hi');

    chat.newConversation();

    expect(chat.messages()).toEqual([]);
    expect(chat.conversationId()).toBeNull();
    expect(api.seen.some((r) => r.path === `/v1/conversations/${CONVERSATION}/end`)).toBe(true);
  });

  it('starts an empty chat for another employee', async () => {
    api.on('POST /v1/ask/stream', () => sse([['done', answer()]]));
    await chat.send('hi');

    employees.signOut();
    TestBed.tick();

    expect(chat.messages()).toEqual([]);
    expect(chat.conversationId()).toBeNull();
  });
});
