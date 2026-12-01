// Tier 0 text generation: the local qwen2.5 model on the OpenVINO model servers.
//
// Two routes to the same model:
//   litellm - through the LiteLLM proxy, which holds one entry per model-server
//             copy and picks the one with fewer requests in flight (2026-12-01).
//   direct  - straight to the ovms-llm Service, which picks a copy at random.
//
// With router 'litellm', the direct route is the fallback when LiteLLM itself is
// the problem (unreachable, key rejected, rate limited, server error). It is NOT
// used after a timeout or a rejected request: a second 30 s wait, or resending a
// request the model already refused, only delays the hosted tiers.

const TIMEOUT_MS = 30000;
const FALLBACK_STATUSES = new Set([401, 403, 404, 429]);

class RouteError extends Error {
  constructor(message, { fallback }) {
    super(message);
    this.fallback = fallback;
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
}) {
  async function post(via, url, headers, body) {
    let response;
    try {
      response = await fetchImpl(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...headers },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(TIMEOUT_MS),
      });
    } catch (error) {
      if (isTimeout(error)) throw new RouteError(`${via}: timeout after ${TIMEOUT_MS} ms`, { fallback: false });
      throw new RouteError(`${via}: ${error.message}`, { fallback: true });
    }
    if (!response.ok) {
      const text = await response.text();
      throw new RouteError(`${via}: error ${response.status}: ${text.slice(0, 200)}`, {
        fallback: response.status >= 500 || FALLBACK_STATUSES.has(response.status),
      });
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

  const viaDirect = (request) =>
    post('direct', `${ovmsUrl}/chat/completions`, {}, { model: ovmsModel, ...request });

  const viaLitellm = (request, metadata) =>
    post(
      'litellm',
      `${litellmUrl}/v1/chat/completions`,
      { Authorization: `Bearer ${litellmApiKey}` },
      { model: litellmModel, ...request, ...(metadata ? { metadata } : {}) },
    );

  return async function callLocalLlm(messages, options = {}) {
    const { maxTokens = 512, temperature = 0.7, metadata } = options;
    const request = { messages, max_tokens: maxTokens, temperature };

    if (router !== 'litellm') {
      log(`[OVMS] Calling ${ovmsModel} via direct`);
      return viaDirect(request);
    }

    log(`[OVMS] Calling ${ovmsModel} via litellm (${litellmModel})`);
    try {
      return await viaLitellm(request, metadata);
    } catch (litellmError) {
      if (!litellmError.fallback) throw litellmError;
      log(`[OVMS] LiteLLM route failed (${litellmError.message}); falling back to direct`);
      try {
        return await viaDirect(request);
      } catch (directError) {
        throw new Error(`OVMS LLM failed on both routes (${litellmError.message}; ${directError.message})`);
      }
    }
  };
}
