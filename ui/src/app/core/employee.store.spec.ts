import { TestBed } from '@angular/core/testing';

import { FakeApi, ME_UA, error, json } from '../../testing/fake-api';
import { EmployeeStore } from './employee.store';

describe('EmployeeStore', () => {
  let api: FakeApi;

  beforeEach(() => {
    sessionStorage.clear();
    api = new FakeApi();
  });

  afterEach(() => api.restore());

  it('accepts a known employee and asks the API as them', async () => {
    api.on('GET /v1/me', () => json(ME_UA));
    const store = TestBed.inject(EmployeeStore);

    expect(await store.signIn('  UA-001 ')).toBe(true);

    expect(store.id()).toBe('UA-001');
    expect(api.seen[0].userId).toBe('UA-001');
    expect(sessionStorage.getItem('hr-compass.employee')).toBe('UA-001');
  });

  it('says so when the employee does not exist', async () => {
    api.on('GET /v1/me', () => error(404, 'not_found', 'Unknown user XX-999.'));
    const store = TestBed.inject(EmployeeStore);

    expect(await store.signIn('XX-999')).toBe(false);

    expect(store.id()).toBeNull();
    expect(store.error()).toBe('There is no employee with the ID XX-999.');
  });

  it('rejects an ID the API would refuse, without calling it', async () => {
    const store = TestBed.inject(EmployeeStore);

    expect(await store.signIn('UA 001; DROP')).toBe(false);

    expect(api.seen).toEqual([]);
    expect(store.error()).toContain('up to 32 letters');
  });

  it('signs the tab back in after a reload', async () => {
    sessionStorage.setItem('hr-compass.employee', 'UA-001');
    api.on('GET /v1/me', () => json(ME_UA));

    const store = TestBed.inject(EmployeeStore);
    await vi.waitFor(() => expect(store.id()).toBe('UA-001'));
  });

  it('forgets the employee on sign-out', async () => {
    api.on('GET /v1/me', () => json(ME_UA));
    const store = TestBed.inject(EmployeeStore);
    await store.signIn('UA-001');

    store.signOut();

    expect(store.id()).toBeNull();
    expect(sessionStorage.getItem('hr-compass.employee')).toBeNull();
  });
});
