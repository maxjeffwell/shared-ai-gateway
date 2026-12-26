// Tier 0 text generation: the local qwen2.5 model on the OpenVINO model servers.
//
// Two routes to the same model:
//   litellm - through the LiteLLM proxy, which holds one entry per model-server
//             copy, spreads requests over them, retries on another copy and
//             skips a copy that just failed (2026-12-01).
//   direct  - straight to the ovms-llm Service, which picks a copy at random.
//
// With router 'litellm', the direct route is the fallback when LiteLLM itself is
// the problem: unreachable, key rejected, rate limited, server error, or it does
// not know the model name. It is NOT used after a timeout or after the model
// refused the request: waiting again, or resending a request the model already
// refused, only delays the hosted tiers.
//
// Both attempts share one 30 s budget. The fallback gets what is left of it, and
// is skipped when less than 5 s remain.

const BUDGET_MS = 30000;
const MIN_FALLBACK_MS = 5000;
const FALLBACK_STATUSES = new Set([401, 403, 404, 429]);
// LiteLLM's own 400 for a model missing from its config; the request is fine.
const UNKNOWN_MODEL = 'Invalid model name';

class RouteError extends Error {
  constructor(message, { fallback, reason }) {
    super(message);
    this.fallback = fallback;
    this.reason = reason;
  }
}

function isTimeout(error) {
  return error?.name === 'TimeoutError' || error?.name === 'AbortError';
}

export function createLocalLlm({
  router,
  litellmUrl,
  litellmApiKey,
  litellmModel,
  ovmsUrl,
  ovmsModel,
  fetchImpl = fetch,
  log = console.log,
  onFallback = () => {},
  now = Date.now,
  signalFor = (ms) => AbortSignal.timeout(ms),
}) {
  async function post(via, url, headers, body, limitMs) {
    let response;
    try {
      response = await fetchImpl(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...headers },
        body: JSON.stringify(body),
        signal: signalFor(limitMs),
      });
    } catch (error) {
      if (isTimeout(error)) {
        throw new RouteError(`${via}: timeout after ${limitMs} ms`, { fallback: false, reason: 'timeout' });
      }
      throw new RouteError(`${via}: ${error.message}`, { fallback: true, reason: 'network' });
    }
    if (!response.ok) {
      const text = await response.text();
      const status = response.status;
      const fallback =
        status >= 500 || FALLBACK_STATUSES.has(status) || (status === 400 && text.includes(UNKNOWN_MODEL));
      throw new RouteError(`${via}: error ${status}: ${text.slice(0, 200)}`, { fallback, reason: `http_${status}` });
    }
    const data = await response.json();
    const content = data.choices?.[0]?.message?.content || '';
    log(`[OVMS] ✓ Response received via ${via} (${content.length} chars)`);
    return {
      response: content.trim(),
      model: ovmsModel,
      backend: 'ovms-llm',
      via,
      usage: data.usage || { prompt_tokens: 0, completion_tokens: 0 },
    };
  }

  const viaDirect = (request, limitMs) =>
    post('direct', `${ovmsUrl}/chat/completions`, {}, { model: ovmsModel, ...request }, limitMs);

  // traceparent: W3C trace context, so LiteLLM's spans in Phoenix nest under the gateway's span
  const viaLitellm = (request, metadata, limitMs, traceparent) =>
    post(
      'litellm',
      `${litellmUrl}/v1/chat/completions`,
      { Authorization: `Bearer ${litellmApiKey}`, ...(traceparent ? { traceparent } : {}) },
      { model: litellmModel, ...request, ...(metadata ? { metadata } : {}) },
      limitMs,
    );

  return async function callLocalLlm(messages, options = {}) {
    const { maxTokens = 512, temperature = 0.7, metadata, traceparent } = options;
    const request = { messages, max_tokens: maxTokens, temperature };

    if (router !== 'litellm') {
      log(`[OVMS] Calling ${ovmsModel} via direct`);
      return viaDirect(request, BUDGET_MS);
    }

    log(`[OVMS] Calling ${ovmsModel} via litellm (${litellmModel})`);
    const startedAt = now();
    try {
      return await viaLitellm(request, metadata, BUDGET_MS, traceparent);
    } catch (litellmError) {
      const remaining = BUDGET_MS - (now() - startedAt);
      if (!litellmError.fallback || remaining < MIN_FALLBACK_MS) throw litellmError;
      log(`[OVMS] LiteLLM route failed (${litellmError.message}); falling back to direct`);
      onFallback(litellmError.reason);
      try {
        return await viaDirect(request, remaining);
      } catch (directError) {
        throw new Error(`OVMS LLM failed on both routes (${litellmError.message}; ${directError.message})`);
      }
    }
  };
}
