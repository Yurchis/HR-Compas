import { Component, computed, inject } from '@angular/core';
import { PercentPipe } from '@angular/common';

import { EmployeeStore } from '../core/employee.store';

/** The employee ID field, and once it is accepted: who is asking and how much of the day's budget is spent. */
@Component({
  selector: 'app-employee-bar',
  imports: [PercentPipe],
  templateUrl: './employee-bar.html',
  styleUrl: './employee-bar.scss',
})
export class EmployeeBar {
  protected readonly store = inject(EmployeeStore);

  protected readonly details = computed(() => {
    const p = this.store.me()?.profile;
    return p ? [p.position, p.country].filter(Boolean).join(' · ') : '';
  });

  protected readonly spent = computed(() => {
    const b = this.store.me()?.budget;
    return b && b.daily_usd > 0 ? Math.min(b.spent_usd / b.daily_usd, 1) : 0;
  });

  protected signIn(event: Event, value: string): void {
    event.preventDefault();
    void this.store.signIn(value);
  }
}
