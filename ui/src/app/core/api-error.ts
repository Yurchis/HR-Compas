import type { ErrorBody } from './api';

/** A failure of the API in its one error shape: {"error": {code, message, request_id}} + Retry-After. */
export class ApiError extends Error {
  constructor(
    readonly code: string,
    message: string,
    readonly status: number,
    readonly requestId: string | null = null,
    readonly retryAfter: number | null = null,
  ) {
    super(message);
    this.name = 'ApiError';
  }

  /** The error of a response that is not ok; a body that is not the API's (a proxy's HTML page) keeps the status. */
  static async fromResponse(res: Response): Promise<ApiError> {
    const header = res.headers.get('Retry-After');
    const retryAfter = header !== null && /^\d+$/.test(header.trim()) ? Number(header) : null;
    const requestId = res.headers.get('X-Request-ID');
    try {
      const body = (await res.json()) as Partial<ErrorBody>;
      if (body.error?.code) {
        return new ApiError(body.error.code, body.error.message, res.status, body.error.request_id || requestId,
          retryAfter);
      }
    } catch {
      // not JSON: fall through to the status
    }
    return new ApiError('http_error', `The server answered ${res.status} ${res.statusText}`.trim(), res.status,
      requestId, retryAfter);
  }

  /** The `error` event of the stream: the status is already 200. */
  static fromBody(body: ErrorBody): ApiError {
    return new ApiError(body.error.code, body.error.message, 200, body.error.request_id || null);
  }
}

function wait(seconds: number): string {
  if (seconds < 90) return `${seconds} s`;
  if (seconds < 90 * 60) return `${Math.ceil(seconds / 60)} min`;
  return `${Math.round(seconds / 3600)} h`;
}

/** A sentence for the employee: what went wrong and when to try again. Never a stack trace. */
export function describeError(error: unknown): string {
  if (!(error instanceof ApiError)) {
    return 'Cannot reach HR Compass. Check your connection and try again.';
  }
  const again = error.retryAfter !== null ? ` Try again in ${wait(error.retryAfter)}.` : '';
  switch (error.code) {
    case 'rate_limited':
      return `Too many questions in a minute.${again}`;
    case 'budget_exceeded':
      return `You have used up today's limit of questions.${again}`;
    case 'busy':
      return `Your previous question is still being answered.${again}`;
    case 'model_unavailable':
      return `The assistant is not available right now.${again}`;
    case 'dependency_unavailable':
      return `HR Compass is not available right now.${again || ' Try again later.'}`;
    case 'timeout':
      return 'The answer took too long. Try again, or ask a shorter question.';
    case 'internal':
      return 'Something went wrong on our side. Try again; if it repeats, report the reference below.';
    default:
      return error.status >= 500 ? `HR Compass is not available right now.${again || ' Try again later.'}`
        : error.message;
  }
}
