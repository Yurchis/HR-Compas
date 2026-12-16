import { TestBed } from '@angular/core/testing';

import { FakeApi, ME_UA, answer, error, json, sse } from '../testing/fake-api';
import { App } from './app';

describe('App', () => {
  let api: FakeApi;

  beforeEach(() => {
    sessionStorage.clear();
    api = new FakeApi();
  });

  afterEach(() => api.restore());

  async function render() {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    return { fixture, page: fixture.nativeElement as HTMLElement };
  }

  async function signIn(page: HTMLElement, id: string, whenStable: () => Promise<unknown>) {
    page.querySelector<HTMLInputElement>('#employee-id')!.value = id;
    page.querySelector<HTMLButtonElement>('form.sign-in button')!.click();
    await vi.waitFor(async () => {
      await whenStable();
      expect(page.querySelector('form.sign-in button')?.textContent ?? '').not.toContain('Checking');
    });
    await whenStable();
  }

  it('asks for the employee ID before the chat', async () => {
    const { page } = await render();

    expect(page.querySelector('#employee-id')).not.toBeNull();
    expect(page.querySelector('app-chat')).toBeNull();
  });

  it('shows an unknown employee ID as an error', async () => {
    api.on('GET /v1/me', () => error(404, 'not_found', 'Unknown user'));
    const { page, fixture } = await render();

    await signIn(page, 'XX-999', () => fixture.whenStable());

    expect(page.querySelector('[role=alert]')?.textContent).toContain('There is no employee with the ID XX-999.');
    expect(page.querySelector('app-chat')).toBeNull();
  });

  it('answers a question of the signed-in employee, with the answer rendered and its sources', async () => {
    api.on('GET /v1/me', () => json(ME_UA));
    api.on('POST /v1/ask/stream', () => sse([['done', answer()]]));
    const { page, fixture } = await render();

    await signIn(page, 'UA-001', () => fixture.whenStable());
    expect(page.textContent).toContain('Olena K.');
    expect(page.textContent).toContain('QA engineer · UA');

    const question = page.querySelector<HTMLTextAreaElement>('textarea')!;
    question.value = 'How many vacation days do I have?';
    question.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
    await vi.waitFor(async () => {
      await fixture.whenStable();
      expect(page.querySelector('.assistant strong')?.textContent).toBe('24');
    });

    expect(page.querySelector('.user')?.textContent).toBe('How many vacation days do I have?');
    expect([...page.querySelectorAll('.sources li')].map((li) => li.textContent)).toEqual(['Vacation policy']);
    expect(question.value).toBe('');

    // the details panel beside the chat: the turn's model, cost, timeline and log
    const panel = page.querySelector('app-details-panel')!;
    const metrics = Object.fromEntries([...panel.querySelectorAll('.turn .metrics dt')]
      .map((dt) => [dt.textContent!.trim(), dt.nextElementSibling!.textContent!.replace(/\s+/g, ' ').trim()]));
    expect(metrics['Model']).toBe('test-model');
    expect(metrics['Cost']).toBe('$0.0042');
    expect(metrics['Tokens']).toBe('7,000 in · 3,000 cached · 60 out');
    expect(metrics['Request']).toBe('req-1');
    expect(metrics['Tools']).toBe('search_docs: ok');
    expect([...panel.querySelectorAll('.timeline .stage')].map((s) => s.textContent)).toEqual(
      ['guard_in', 'llm #1', 'tool:search_docs', 'llm #2']);
    expect(panel.querySelector('.log')?.textContent).toContain('done: answer');
    expect(panel.querySelector('.summary')?.textContent).toContain('$0.0042');
  });

  it('hides the details panel on request and remembers it', async () => {
    localStorage.clear();
    api.on('GET /v1/me', () => json(ME_UA));
    const { page, fixture } = await render();
    await signIn(page, 'UA-001', () => fixture.whenStable());
    expect(page.querySelector('app-details-panel')).not.toBeNull();

    page.querySelector<HTMLButtonElement>('button[aria-pressed]')!.click();
    await fixture.whenStable();

    expect(page.querySelector('app-details-panel')).toBeNull();
    expect(localStorage.getItem('hr-compass.details')).toBe('closed');
  });
});
