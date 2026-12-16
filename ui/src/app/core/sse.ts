/** One Server-Sent Event: its name (`message` when the server gave none) and its data lines joined by "\n". */
export interface SseMessage {
  readonly event: string;
  readonly data: string;
}

/**
 * Reads a text/event-stream piece by piece, as the network delivers it: a chunk may end inside a line or between
 * the "\r" and "\n" of a line ending. Follows the parsing rules of the HTML standard (comments, `event:`, `data:`,
 * a blank line dispatches); `id:` and `retry:` are ignored, the stream is never resumed.
 */
export class SseParser {
  private buffer = '';
  private event = '';
  private data: string[] = [];

  feed(chunk: string): SseMessage[] {
    this.buffer += chunk;
    const out: SseMessage[] = [];
    for (;;) {
      const end = /\r\n|\r|\n/.exec(this.buffer);
      if (!end) break;
      // a "\r" at the very end may be the first half of "\r\n": wait for the next chunk
      if (end[0] === '\r' && end.index === this.buffer.length - 1) break;
      this.line(this.buffer.slice(0, end.index), out);
      this.buffer = this.buffer.slice(end.index + end[0].length);
    }
    return out;
  }

  private line(line: string, out: SseMessage[]): void {
    if (line === '') {
      if (this.data.length) out.push({ event: this.event || 'message', data: this.data.join('\n') });
      this.event = '';
      this.data = [];
      return;
    }
    if (line.startsWith(':')) return; // a comment: the server's keep-alive ping
    const colon = line.indexOf(':');
    const field = colon < 0 ? line : line.slice(0, colon);
    let value = colon < 0 ? '' : line.slice(colon + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'event') this.event = value;
    else if (field === 'data') this.data.push(value);
  }
}
