import { Injectable, computed, inject, signal } from '@angular/core';

import { ApiClient, type MeOut } from './api';
import { ApiError, describeError } from './api-error';

/** The shape the API accepts in X-User-Id (hr_compass/api/deps.py). */
export const EMPLOYEE_ID = /^[A-Za-z0-9_-]{1,32}$/;

const STORAGE_KEY = 'hr-compass.employee';

/**
 * Who is asking: the employee ID entered on the page, checked with GET /v1/me. Kept for the browser tab
 * (sessionStorage), so a reload does not ask again and a closed tab forgets it.
 */
@Injectable({ providedIn: 'root' })
export class EmployeeStore {
  private readonly api = inject(ApiClient);

  readonly me = signal<MeOut | null>(null);
  readonly loading = signal(false);
  readonly error = signal<string | null>(null);
  readonly id = computed(() => this.me()?.profile.employee_id ?? null);

  constructor() {
    const saved = sessionStorage.getItem(STORAGE_KEY);
    if (saved) void this.signIn(saved);
  }

  async signIn(raw: string): Promise<boolean> {
    const id = raw.trim();
    if (!EMPLOYEE_ID.test(id)) {
      this.error.set('An employee ID is up to 32 letters, digits, "-" or "_", for example UA-001.');
      return false;
    }
    this.loading.set(true);
    this.error.set(null);
    try {
      this.me.set(await this.api.me(id));
      sessionStorage.setItem(STORAGE_KEY, id);
      return true;
    } catch (e) {
      this.me.set(null);
      sessionStorage.removeItem(STORAGE_KEY);
      this.error.set(e instanceof ApiError && e.code === 'not_found' ? `There is no employee with the ID ${id}.`
        : describeError(e));
      return false;
    } finally {
      this.loading.set(false);
    }
  }

  signOut(): void {
    this.me.set(null);
    this.error.set(null);
    sessionStorage.removeItem(STORAGE_KEY);
  }

  /** The day's budget after a turn; a failure keeps what is shown. */
  async refresh(): Promise<void> {
    const id = this.id();
    if (!id) return;
    try {
      const me = await this.api.me(id);
      if (this.id() === id) this.me.set(me);
    } catch {
      // the next turn shows the error, if it persists
    }
  }
}
