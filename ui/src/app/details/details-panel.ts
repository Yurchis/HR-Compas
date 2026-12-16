import { Component, ElementRef, afterRenderEffect, computed, inject, output, viewChild } from '@angular/core';
import { PercentPipe } from '@angular/common';

import type { AskOut, TurnTrace } from '../core/api';
import { ChatStore, type ChatMessage, type TurnInfo } from '../core/chat.store';
import { EmployeeStore } from '../core/employee.store';
import { count, models, ms, timeline, usd } from './format';

type Usage = NonNullable<AskOut['usage']>;

interface TurnView {
  readonly number: number;
  readonly message: ChatMessage;
  readonly turn: TurnInfo;
}

/**
 * Everything about the current conversation, turn by turn: the model that answered, the cost and the tokens, the
 * timings (the page's own and the server's stages), the tools and the checks, and the stream as it arrived.
 */
@Component({
  selector: 'app-details-panel',
  imports: [PercentPipe],
  templateUrl: './details-panel.html',
  styleUrl: './details-panel.scss',
})
export class DetailsPanel {
  protected readonly chat = inject(ChatStore);
  protected readonly employees = inject(EmployeeStore);
  readonly closed = output<void>();

  protected readonly ms = ms;
  protected readonly usd = usd;
  protected readonly count = count;
  protected readonly timeline = timeline;
  protected readonly models = models;

  protected readonly turns = computed<TurnView[]>(() => this.chat.messages()
    .filter((m): m is ChatMessage & { turn: TurnInfo } => m.role === 'assistant' && !!m.turn)
    .map((message, i) => ({ number: i + 1, message, turn: message.turn })));

  protected readonly totals = computed(() => {
    const results = this.turns().map((t) => t.turn.result).filter((r): r is AskOut => !!r);
    const sum = (pick: (u: Usage) => number | undefined) =>
      results.reduce((acc, r) => acc + (r.usage ? pick(r.usage) ?? 0 : 0), 0);
    return {
      turns: this.turns().length,
      usd: sum((u) => u.usd),
      tokensIn: sum((u) => u.tokens_in),
      tokensCached: sum((u) => u.tokens_cached),
      tokensOut: sum((u) => u.tokens_out),
      ms: this.turns().reduce((acc, t) => acc + (t.turn.totalMs ?? 0), 0),
      cached: results.filter((r) => r.cached).length,
    };
  });

  protected readonly budget = computed(() => this.employees.me()?.budget ?? null);

  private readonly list = viewChild.required<ElementRef<HTMLElement>>('list');

  constructor() {
    // the newest turn in view, as in the chat
    afterRenderEffect(() => {
      this.turns();
      const list = this.list().nativeElement;
      list.scrollTop = list.scrollHeight;
    });
  }

  /** The kinds of personal data masked in the turn, with their counts (never the values: the API has none). */
  protected pii(trace: TurnTrace): string[] {
    return Object.entries(trace.pii ?? {}).filter(([, n]) => n > 0).map(([kind, n]) => `${kind} ×${n}`);
  }

  protected state(view: TurnView): string {
    const r = view.turn.result;
    if (r?.cached) return 'cached';
    if (r?.partial) return 'partial';
    return view.message.state;
  }
}
