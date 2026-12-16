import { Pipe, PipeTransform } from '@angular/core';
import { marked } from 'marked';

/**
 * The assistant writes Markdown (lists, bold, tables). The HTML goes through [innerHTML], which Angular sanitizes:
 * scripts, event handlers and javascript: links of a model's answer never run.
 */
@Pipe({ name: 'markdown' })
export class MarkdownPipe implements PipeTransform {
  transform(text: string | null | undefined): string {
    return text ? (marked.parse(text, { gfm: true, breaks: true, async: false }) as string) : '';
  }
}
