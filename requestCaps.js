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

/**
 * Total length of every string in a JSON value. Iterative, with no depth limit:
 * nesting must never hide text from the count (the body size limit bounds the work).
 */
export function totalChars(value) {
  let sum = 0;
  const stack = [value];
  while (stack.length) {
    const item = stack.pop();
    if (typeof item === 'string') sum += item.length;
    else if (Array.isArray(item)) for (const v of item) stack.push(v);
    else if (item && typeof item === 'object') for (const v of Object.values(item)) stack.push(v);
  }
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

export function normalisePath(path) {
  return String(path || '').toLowerCase().replace(/\/{2,}/g, '/').replace(/\/+$/, '');
}

/** Express middleware: caps on POST /api/ai/* (except embed and rerank). */
export function capAiRequests(req, res, next) {
  // Compare the way Express routes: case-insensitive, trailing slashes ignored.
  // Otherwise /API/AI/chat would reach the chat route but skip this check.
  const path = normalisePath(req.path);
  if (req.method !== 'POST' || !path.startsWith('/api/ai/') || EXEMPT_PATHS.has(path)) {
    return next();
  }
  const verdict = applyCaps(req.body);
  if (!verdict.ok) {
    console.warn(`[caps] ${req.path} refused: ${verdict.message}`);
    return res.status(verdict.status).json({ error: verdict.error, message: verdict.message });
  }
  return next();
}
