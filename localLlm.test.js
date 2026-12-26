import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createLocalLlm } from './localLlm.js';

const MESSAGES = [{ role: 'user', content: 'hi' }];

const ok = (content = 'hello') => ({
  ok: true,
  status: 200,
  json: async () => ({ choices: [{ message: { content } }], usage: { prompt_tokens: 3, completion_tokens: 2 } }),
  text: async () => '',
});
const httpError = (status, body = `error body ${status}`) => ({ ok: false, status, json: async () => ({}), text: async () => body });

// Builds the caller with a fetch stand-in that answers from `replies` in order
// (a function reply is called, so it can throw) and records every request.
function setup(replies, overrides = {}) {
  const calls = [];
  const fetchImpl = async (url, init) => {
    calls.push({ url, headers: init.headers, body: JSON.parse(init.body) });
    const reply = replies[calls.length - 1];
    if (typeof reply === 'function') return reply();
    return reply;
  };
  const callLocalLlm = createLocalLlm({
    router: 'litellm',
    litellmUrl: 'http://litellm:4000',
    litellmApiKey: 'k',
    litellmModel: 'local-llama',
    ovmsUrl: 'http://ovms-llm:8000/v3',
    ovmsModel: 'qwen2.5-1.5b-instruct',
    fetchImpl,
    log: () => {},
    ...overrides,
  });
  return { calls, callLocalLlm };
}

test('litellm route sends key and model alias', async () => {
  const { calls, callLocalLlm } = setup([ok('hello ')]);
  const result = await callLocalLlm(MESSAGES, { maxTokens: 7, temperature: 0.2 });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, 'http://litellm:4000/v1/chat/completions');
  assert.equal(calls[0].headers.Authorization, 'Bearer k');
  assert.equal(calls[0].body.model, 'local-llama');
  assert.equal(calls[0].body.max_tokens, 7);
  assert.equal(calls[0].body.temperature, 0.2);
  assert.deepEqual(calls[0].body.messages, MESSAGES);
  assert.deepEqual(result, {
    response: 'hello',
    model: 'qwen2.5-1.5b-instruct',
    backend: 'ovms-llm',
    via: 'litellm',
    usage: { prompt_tokens: 3, completion_tokens: 2 },
  });
});

test('direct route calls only the model server', async () => {
  const { calls, callLocalLlm } = setup([ok()], { router: 'direct' });
  const result = await callLocalLlm(MESSAGES);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, 'http://ovms-llm:8000/v3/chat/completions');
  assert.equal(calls[0].headers.Authorization, undefined);
  assert.equal(calls[0].body.model, 'qwen2.5-1.5b-instruct');
  assert.equal(calls[0].body.max_tokens, 512);
  assert.equal(calls[0].body.temperature, 0.7);
  assert.equal(result.via, 'direct');
});

test('network error falls back to direct', async () => {
  const { calls, callLocalLlm } = setup([() => { throw new TypeError('fetch failed'); }, ok('from direct')]);
  const result = await callLocalLlm(MESSAGES);
  assert.equal(calls.length, 2);
  assert.equal(calls[1].url, 'http://ovms-llm:8000/v3/chat/completions');
  assert.equal(calls[1].body.model, 'qwen2.5-1.5b-instruct');
  assert.equal(result.via, 'direct');
  assert.equal(result.response, 'from direct');
});

test('auth and rate-limit errors fall back', async () => {
  for (const status of [401, 403, 404, 429, 503]) {
    const { calls, callLocalLlm } = setup([httpError(status), ok()]);
    const result = await callLocalLlm(MESSAGES);
    assert.equal(calls.length, 2, `status ${status}`);
    assert.equal(result.via, 'direct', `status ${status}`);
  }
});

test('client errors do not fall back', async () => {
  for (const status of [400, 422]) {
    const { calls, callLocalLlm } = setup([httpError(status), ok()]);
    await assert.rejects(callLocalLlm(MESSAGES), new RegExp(String(status)));
    assert.equal(calls.length, 1, `status ${status}`);
  }
});

test('timeout does not fall back', async () => {
  const { calls, callLocalLlm } = setup([
    () => { throw new DOMException('The operation was aborted due to timeout', 'TimeoutError'); },
    ok(),
  ]);
  await assert.rejects(callLocalLlm(MESSAGES), /timeout/i);
  assert.equal(calls.length, 1);
});

test('both routes failing', async () => {
  const { calls, callLocalLlm } = setup([httpError(503), httpError(500)]);
  await assert.rejects(callLocalLlm(MESSAGES), (error) => {
    assert.match(error.message, /litellm/);
    assert.match(error.message, /direct/);
    return true;
  });
  assert.equal(calls.length, 2);
});

test('empty completion is returned, not thrown', async () => {
  const { callLocalLlm } = setup([ok('')]);
  const result = await callLocalLlm(MESSAGES);
  assert.equal(result.response, '');
  assert.equal(result.via, 'litellm');
});

test('trace metadata goes to litellm only', async () => {
  const metadata = { parent_run_id: 't1', tags: ['firebook', 'gateway'] };
  const viaLitellm = setup([ok()]);
  await viaLitellm.callLocalLlm(MESSAGES, { metadata });
  assert.deepEqual(viaLitellm.calls[0].body.metadata, metadata);

  const fellBack = setup([httpError(503), ok()]);
  await fellBack.callLocalLlm(MESSAGES, { metadata });
  assert.equal('metadata' in fellBack.calls[1].body, false);

  const noMetadata = setup([ok()]);
  await noMetadata.callLocalLlm(MESSAGES);
  assert.equal('metadata' in noMetadata.calls[0].body, false);
});

test('litellm not knowing the model falls back', async () => {
  const body = '{"error":{"message":"/chat/completions: Invalid model name passed in model=local-llama. Call `/v1/models`"}}';
  const { calls, callLocalLlm } = setup([httpError(400, body), ok('from direct')]);
  const result = await callLocalLlm(MESSAGES);
  assert.equal(calls.length, 2);
  assert.equal(result.via, 'direct');
});

// A clock the test moves by hand, and a record of the time limit given to each attempt.
function timed(replies, elapsedBeforeFirstReply) {
  let clock = 1000;
  const limits = [];
  const first = replies[0];
  const stepped = [() => { clock += elapsedBeforeFirstReply; return first; }, ...replies.slice(1)];
  const built = setup(stepped, {
    now: () => clock,
    signalFor: (ms) => { limits.push(ms); return AbortSignal.timeout(60000); },
  });
  return { ...built, limits };
}

test('fallback gets only the time left of the 30 s budget', async () => {
  const { calls, limits, callLocalLlm } = timed([httpError(503), ok()], 12000);
  const result = await callLocalLlm(MESSAGES);
  assert.equal(calls.length, 2);
  assert.deepEqual(limits, [30000, 18000]);
  assert.equal(result.via, 'direct');
});

test('no fallback when under 5 s of the budget is left', async () => {
  const { calls, limits, callLocalLlm } = timed([httpError(503), ok()], 26000);
  await assert.rejects(callLocalLlm(MESSAGES), /litellm: error 503/);
  assert.equal(calls.length, 1);
  assert.deepEqual(limits, [30000]);
});

test('each fallback is reported with its reason', async () => {
  const cases = [
    [httpError(503), 'http_503'],
    [httpError(401), 'http_401'],
    [() => { throw new TypeError('fetch failed'); }, 'network'],
  ];
  for (const [reply, reason] of cases) {
    const reported = [];
    const { callLocalLlm } = setup([reply, ok()], { onFallback: (r) => reported.push(r) });
    await callLocalLlm(MESSAGES);
    assert.deepEqual(reported, [reason]);
  }
  const quiet = [];
  await setup([ok()], { onFallback: (r) => quiet.push(r) }).callLocalLlm(MESSAGES);
  assert.deepEqual(quiet, []);
});

test('traceparent goes to litellm only', async () => {
  const traceparent = '00-3f2b8c1e9a4d4e6f8b7a1c2d3e4f5a6b-00f067aa0ba902b7-01';
  const viaLitellm = setup([ok()]);
  await viaLitellm.callLocalLlm(MESSAGES, { traceparent });
  assert.equal(viaLitellm.calls[0].headers.traceparent, traceparent);

  const fellBack = setup([httpError(503), ok()]);
  await fellBack.callLocalLlm(MESSAGES, { traceparent });
  assert.equal('traceparent' in fellBack.calls[1].headers, false);

  const none = setup([ok()]);
  await none.callLocalLlm(MESSAGES);
  assert.equal('traceparent' in none.calls[0].headers, false);
});
