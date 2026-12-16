import { Component, effect, inject, signal } from '@angular/core';

import { Chat } from './chat/chat';
import { EmployeeStore } from './core/employee.store';
import { DetailsPanel } from './details/details-panel';
import { EmployeeBar } from './employee/employee-bar';

const DETAILS_KEY = 'hr-compass.details';

@Component({
  selector: 'app-root',
  imports: [Chat, DetailsPanel, EmployeeBar],
  host: { '[class.split]': 'employees.id() && details()' },
  template: `
    <div class="chat-side">
      <header>
        <h1>HR Compass</h1>
        <app-employee-bar />
        @if (employees.id()) {
          <button type="button" class="secondary" [attr.aria-pressed]="details()" (click)="toggle()">
            {{ details() ? 'Hide details' : 'Details' }}
          </button>
        }
      </header>
      <main>
        @if (employees.id()) {
          <app-chat />
        } @else {
          <p class="intro">Enter your employee ID to ask HR questions. The answers depend on your country and your
            contract, and only the documents you may read are used.</p>
        }
      </main>
    </div>
    @if (employees.id() && details()) {
      <app-details-panel (closed)="toggle()" />
    }
  `,
  styles: `
    /* the page is exactly the window: only the chat and the panel scroll, inside. Fixed + inset rather than a
       viewport height (100vh / 100dvh), which some browsers and embedded views count past the visible area. */
    :host {
      position: fixed;
      inset: 0;
      display: grid;
      grid-template-columns: minmax(0, 56rem);
      grid-template-rows: minmax(0, 1fr);
      justify-content: center;
      overflow: hidden;
    }
    :host(.split) {
      grid-template-columns: minmax(0, 1fr) minmax(22rem, 30rem);
    }
    @media (max-width: 900px) {
      :host(.split) {
        grid-template-columns: minmax(0, 1fr);
        grid-template-rows: minmax(0, 3fr) minmax(0, 2fr);
      }
      :host(.split) app-details-panel {
        border-left: 0;
        border-top: 1px solid var(--line);
      }
    }
    .chat-side {
      display: flex;
      flex-direction: column;
      min-height: 0;
      padding: 0 1rem;
    }
    :host(.split) .chat-side {
      width: 100%;
      max-width: 56rem;
      justify-self: center;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.75rem 1.5rem;
      padding: 1rem 0;
      border-bottom: 1px solid var(--line);
    }
    h1 {
      margin: 0;
      font-size: 1.25rem;
    }
    app-employee-bar {
      flex: 1;
    }
    main {
      flex: 1;
      display: flex;
      flex-direction: column;
      min-height: 0;
    }
    .intro {
      margin: auto;
      max-width: 30rem;
      text-align: center;
      color: var(--muted);
    }
  `,
})
export class App {
  protected readonly employees = inject(EmployeeStore);
  /** The details panel: open unless the employee closed it (remembered in this browser). */
  protected readonly details = signal(localStorage.getItem(DETAILS_KEY) !== 'closed');

  constructor() {
    effect(() => localStorage.setItem(DETAILS_KEY, this.details() ? 'open' : 'closed'));
  }

  protected toggle(): void {
    this.details.update((open) => !open);
  }
}
