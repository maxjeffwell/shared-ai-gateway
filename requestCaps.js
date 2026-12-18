// Size caps for every AI request, whichever app or key it comes from.
//
// Callers choose how much they send and how much they ask back; without caps one
// request can cost as much as hundreds of normal ones. These limits bound a single
// request. Per-user limits live in the apps and the daily spend cap in LiteLLM.

const int = (name, fallback) => {
  const n = parseInt(process.env[name] || '', 10);
  return Number.isFinite(n) && n > 0 ? n : fallback;
};

export const CAPS = {
  maxOutputTokens: int('CAP_MAX_OUTPUT_TOKENS', 2048),
  maxMessages: int('CAP_MAX_MESSAGES', 30),
  maxInputChars: int('CAP_MAX_INPUT_CHARS', 32000), // roughly 8k tokens
  maxQuizCount: int('CAP_MAX_QUIZ_COUNT', 10),
};

// Embedding and rerank take documents, not chat input, and have their own limits.
const EXEMPT_PATHS = new Set(['/api/ai/embed', '/api/ai/rerank']);

/** Total length of every string in a JSON value (bounded depth and breadth). */
export function totalChars(value, depth = 0) {
  if (typeof value === 'string') return value.length;
  if (depth > 6 || value === null || typeof value !== 'object') return 0;
  let sum = 0;
  const items = Array.isArray(value) ? value : Object.values(value);
  for (const item of items) sum += totalChars(item, depth + 1);
  return sum;
}

function clampNumber(holder, key, max) {
  if (!holder || typeof holder !== 'object' || holder[key] === undefined) return;
  const n = Number(holder[key]);
  if (!Number.isFinite(n) || n <= 0) delete holder[key]; // route default applies
  else holder[key] = Math.min(Math.floor(n), max);
}

/**
 * Apply the caps to a request body in place.
 * @returns {{ok: true} | {ok: false, status: number, error: string, message: string}}
 */
export function applyCaps(body, caps = CAPS) {
  if (!body || typeof body !== 'object') return { ok: true };

  for (const holder of [body, body.options]) {
    clampNumber(holder, 'maxTokens', caps.maxOutputTokens);
    clampNumber(holder, 'max_tokens', caps.maxOutputTokens);
  }
  clampNumber(body, 'count', caps.maxQuizCount);

  if (body.temperature !== undefined) {
    const t = Number(body.temperature);
    if (!Number.isFinite(t)) delete body.temperature;
    else body.temperature = Math.min(Math.max(t, 0), 2);
  }

  if (body.messages !== undefined) {
    if (!Array.isArray(body.messages)) {
      return { ok: false, status: 400, error: 'Invalid request', message: 'messages must be an array' };
    }
    if (body.messages.length > caps.maxMessages) {
      return {
        ok: false,
        status: 413,
        error: 'Request too large',
        message: `Too many messages (${body.messages.length}); the limit is ${caps.maxMessages}. Start a new conversation or send fewer earlier messages.`,
      };
    }
  }

  const chars = totalChars(body);
  if (chars > caps.maxInputChars) {
    return {
      ok: false,
      status: 413,
      error: 'Request too large',
      message: `Input is too long (${chars} characters); the limit is ${caps.maxInputChars}.`,
    };
  }
  return { ok: true };
}

/** Express middleware: caps on POST /api/ai/* (except embed and rerank). */
export function capAiRequests(req, res, next) {
  if (req.method !== 'POST' || !req.path.startsWith('/api/ai/') || EXEMPT_PATHS.has(req.path)) {
    return next();
  }
  const verdict = applyCaps(req.body);
  if (!verdict.ok) {
    console.warn(`[caps] ${req.path} refused: ${verdict.message}`);
    return res.status(verdict.status).json({ error: verdict.error, message: verdict.message });
  }
  return next();
}
