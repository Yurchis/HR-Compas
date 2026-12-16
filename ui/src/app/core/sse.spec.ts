import { SseParser } from './sse';

describe('SseParser', () => {
  it('reads events cut anywhere, with any line ending', () => {
    const text = 'event: start\r\ndata: {"a":1}\r\n\r\nevent: token\ndata: {"text":"hi"}\n\n';
    for (let cut = 1; cut < text.length; cut++) {
      const parser = new SseParser();
      const events = [...parser.feed(text.slice(0, cut)), ...parser.feed(text.slice(cut))];
      expect(events, `cut at ${cut}`).toEqual([
        { event: 'start', data: '{"a":1}' },
        { event: 'token', data: '{"text":"hi"}' },
      ]);
    }
  });

  it('joins data lines, skips comments and names an unnamed event "message"', () => {
    const parser = new SseParser();
    expect(parser.feed(': ping\n\ndata: one\ndata: two\n\n')).toEqual([{ event: 'message', data: 'one\ntwo' }]);
  });

  it('dispatches nothing until the blank line', () => {
    const parser = new SseParser();
    expect(parser.feed('event: done\ndata: {}\n')).toEqual([]);
    expect(parser.feed('\n')).toEqual([{ event: 'done', data: '{}' }]);
  });
});
