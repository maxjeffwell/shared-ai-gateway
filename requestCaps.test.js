import { test } from 'node:test';
import assert from 'node:assert/strict';
import { applyCaps, capAiRequests, totalChars } from './requestCaps.js';

const caps = { maxOutputTokens: 2048, maxMessages: 30, maxInputChars: 32000, maxQuizCount: 10 };

test('clamps requested output tokens, including nested options and snake_case', () => {
  const body = { maxTokens: 100000, max_tokens: '50000', options: { maxTokens: 9999 } };
  assert.deepEqual(applyCaps(body, caps), { ok: true });
  assert.equal(body.maxTokens, 2048);
  assert.equal(body.max_tokens, 2048);
  assert.equal(body.options.maxTokens, 2048);
});

test('leaves normal values alone and drops nonsense so the route default applies', () => {
  const body = { maxTokens: 300, temperature: 0.7, count: 3 };
  applyCaps(body, caps);
  assert.deepEqual(body, { maxTokens: 300, temperature: 0.7, count: 3 });
  const odd = { maxTokens: -5, max_tokens: 'abc', temperature: 'hot' };
  applyCaps(odd, caps);
  assert.deepEqual(odd, {});
});

test('clamps temperature to 0..2 and quiz count', () => {
  const body = { temperature: 9, count: 500 };
  applyCaps(body, caps);
  assert.equal(body.temperature, 2);
  assert.equal(body.count, 10);
});

test('refuses too many messages with 413', () => {
  const body = { messages: Array.from({ length: 31 }, () => ({ role: 'user', content: 'hi' })) };
  const v = applyCaps(body, caps);
  assert.equal(v.ok, false);
  assert.equal(v.status, 413);
  assert.match(v.message, /Too many messages \(31\)/);
});

test('refuses oversized input wherever the text is', () => {
  const big = 'x'.repeat(20000);
  assert.equal(applyCaps({ prompt: big, system: big }, caps).status, 413);
  assert.equal(applyCaps({ messages: [{ role: 'user', content: big }, { role: 'user', content: big }] }, caps).status, 413);
  assert.equal(applyCaps({ code: 'x'.repeat(31000) }, caps).ok, true);
});

test('rejects a non-array messages field', () => {
  assert.equal(applyCaps({ messages: 'hello' }, caps).status, 400);
});

test('totalChars counts nested strings at any depth', () => {
  assert.equal(totalChars({ a: 'ab', b: ['cd', { c: 'e' }], n: 5 }), 5);
  let deep = 'x'.repeat(40000); for (let i = 0; i < 50; i += 1) deep = { d: [deep] };
  assert.equal(totalChars(deep), 40000);
  assert.equal(applyCaps({ payload: deep }, caps).status, 413);
});

test('middleware matches paths the way Express routes them', () => {
  const big = { text: 'x'.repeat(40000) };
  const run = (path) => {
    let status = null; let nexted = false;
    const res = { status(c) { status = c; return this; }, json() { return this; } };
    capAiRequests({ method: 'POST', path, body: big }, res, () => { nexted = true; });
    return status ?? (nexted ? 'next' : null);
  };
  for (const p of ['/API/AI/chat', '/api/ai/chat/', '/Api/Ai/Generate//', '/api//ai/chat']) assert.equal(run(p), 413, p);
  for (const p of ['/API/AI/EMBED', '/api/ai/rerank/', '/health']) assert.equal(run(p), 'next', p);
});

test('middleware: skips non-AI paths, embed and rerank; answers 413 otherwise', () => {
  const big = { text: 'x'.repeat(40000) };
  const run = (method, path, body) => {
    let status = null; let nexted = false;
    const res = { status(c) { status = c; return this; }, json() { return this; } };
    capAiRequests({ method, path, body }, res, () => { nexted = true; });
    return { status, nexted };
  };
  assert.deepEqual(run('POST', '/api/ai/embed', big), { status: null, nexted: true });
  assert.deepEqual(run('POST', '/api/ai/rerank', big), { status: null, nexted: true });
  assert.deepEqual(run('GET', '/health', big), { status: null, nexted: true });
  assert.deepEqual(run('POST', '/api/ai/chat', big), { status: 413, nexted: false });
  assert.deepEqual(run('POST', '/api/ai/chat', { messages: [{ role: 'user', content: 'hi' }] }), { status: null, nexted: true });
});
