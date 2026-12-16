import { Component, ElementRef, afterRenderEffect, inject, viewChild } from '@angular/core';
import { KeyValuePipe } from '@angular/common';

import { ChatStore, type ChatMessage } from '../core/chat.store';
import { type Cited, cite } from './citations';
import { MarkdownPipe } from './markdown.pipe';

/** The longest question the API accepts ([api].max_question_chars). */
export const MAX_QUESTION_CHARS = 2000;

const ACTION_TITLES: Record<string, string> = {
  create_contractor_invoice: 'Contractor invoice',
  submit_claim: 'Claim to HR',
};

@Component({
  selector: 'app-chat',
  imports: [MarkdownPipe, KeyValuePipe],
  templateUrl: './chat.html',
  styleUrl: './chat.scss',
})
export class Chat {
  protected readonly store = inject(ChatStore);
  protected readonly maxChars = MAX_QUESTION_CHARS;
  protected readonly examples = [
    'How many vacation days do I have?',
    'Can I work from home on Fridays?',
    'How do I take a sick day?',
  ];

  private readonly log = viewChild.required<ElementRef<HTMLElement>>('log');
  private readonly input = viewChild.required<ElementRef<HTMLTextAreaElement>>('question');

  constructor() {
    // keep the newest message in view as the answer streams in
    afterRenderEffect(() => {
      this.store.messages();
      const log = this.log().nativeElement;
      log.scrollTop = log.scrollHeight;
    });
  }

  protected submit(event?: Event): void {
    event?.preventDefault();
    const input = this.input().nativeElement;
    if (!input.value.trim() || this.store.busy()) return;
    void this.store.send(input.value);
    input.value = '';
  }

  /** Enter sends, Shift+Enter is a new line. */
  protected onKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) this.submit(event);
  }

  protected ask(example: string): void {
    void this.store.send(example);
  }

  protected newConversation(): void {
    this.store.newConversation();
    this.input().nativeElement.focus();
  }

  protected actionTitle(tool: string): string {
    return ACTION_TITLES[tool] ?? tool;
  }

  /** The answer with numbered references, and its documents in the same order. */
  protected cited(message: ChatMessage): Cited {
    return cite(message.text, message.citations);
  }

  protected label(key: string): string {
    const words = key.replace(/_/g, ' ');
    return words.charAt(0).toUpperCase() + words.slice(1);
  }

  protected value(value: unknown): string {
    return typeof value === 'object' && value !== null ? JSON.stringify(value) : String(value);
  }
}
