import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createSemanticCache, scopeTag, principalFor } from './semanticCache.js';

const VEC = [0.1, 0.2, 0.3];
const ANSWER = { response: 'kubectl rollout restart deployment/<name>', model: 'm', backend: 'b' };

// pool stand-in: answers SELECTs from `rows`, records every query.
function setup({ rows = [], scores = [], embedFails = false, selectFails = false, ...opts } = {}) {
  const queries = [];
  const events = [];
  const rerankCalls = [];
  const pool = {
    query: async (sql, params) => {
      queries.push({ sql, params });
      if (/^\s*SELECT id/.test(sql)) {
        if (selectFails) throw new Error('connection refused');
        return { rows };
      }
      return { rows: [] };
    },
  };
  const cache = createSemanticCache({
    pool,
    embed: async () => { if (embedFails) throw new Error('ovms down'); return VEC; },
    rerank: async (q, docs) => { rerankCalls.push({ q, docs }); return scores; },
    observe: (e) => events.push(e),
    log: { warn: () => {} },
    ...opts,
  });
  return { cache, queries, events, rerankCalls };
}
const row = (query_text, similarity, id = 1) => ({ id, query_text, similarity, result_data: ANSWER });
const scope = scopeTag({ endpoint: 'chat', app: 'code-talk', principal: 'internal', system: 'S', settings: { maxTokens: 512 } });

test('scope differs when the system prompt or settings differ', () => {
  const base = { endpoint: 'chat', app: 'a', principal: 'internal', system: 'S', settings: { maxTokens: 512 } };
  assert.notEqual(scopeTag(base), scopeTag({ ...base, system: 'S2' }));
  assert.notEqual(scopeTag(base), scopeTag({ ...base, settings: { maxTokens: 256 } }));
  assert.equal(scopeTag(base), scopeTag({ ...base }));
});

test('paraphrase above both thresholds is a hit, reranked against the cached question', async () => {
  const { cache, events, rerankCalls, queries } = setup({
    rows: [row('How do I restart a Kubernetes deployment?', 0.9)], scores: [0.8],
  });
  const { hit, vector } = await cache.lookup({ question: 'Command to roll out a k8s deployment again?', scope, endpoint: 'chat' });
  assert.equal(hit.response, ANSWER.response);
  assert.equal(hit.rerankScore, 0.8);
  assert.deepEqual(vector, VEC);
  assert.deepEqual(rerankCalls[0].docs, ['How do I restart a Kubernetes deployment?']);
  assert.equal(queries[0].params[1], scope, 'lookup is filtered by scope');
  assert.equal(events.at(-1).result, 'hit');
});

test('near-miss with high embedding similarity is rejected by the reranker', async () => {
  const { cache, events } = setup({ rows: [row('How do I restart a Kubernetes deployment?', 0.94)], scores: [0.05] });
  const { hit, vector } = await cache.lookup({ question: 'How do I delete a Kubernetes deployment?', scope, endpoint: 'chat' });
  assert.equal(hit, null);
  assert.deepEqual(vector, VEC, 'vector is kept so the new answer can be stored');
  assert.deepEqual(events.at(-1), { endpoint: 'chat', result: 'miss', reason: 'reranker' });
});

test('below the embedding threshold the reranker is never called', async () => {
  const { cache, rerankCalls, events } = setup({ rows: [row('banana bread recipe', 0.8)], scores: [0.99] });
  const { hit } = await cache.lookup({ question: 'restart a deployment', scope, endpoint: 'chat' });
  assert.equal(hit, null);
  assert.equal(rerankCalls.length, 0);
  assert.equal(events.at(-1).reason, 'embedding');
});

test('identical question text skips the reranker', async () => {
  const q = 'How do I restart a Kubernetes deployment?';
  const { cache, rerankCalls } = setup({ rows: [row(q, 1)], scores: [] });
  const { hit } = await cache.lookup({ question: q, scope, endpoint: 'generate' });
  assert.equal(hit.rerankScore, 1);
  assert.equal(rerankCalls.length, 0);
});

test('best reranked candidate wins, not the closest embedding', async () => {
  const { cache } = setup({
    rows: [row('closest but different', 0.95, 1), row('true paraphrase', 0.9, 2)],
    scores: [0.2, 0.7],
  });
  const { hit } = await cache.lookup({ question: 'q', scope, endpoint: 'chat' });
  assert.equal(hit.matchedQuestion, 'true paraphrase');
});

test('fail-open: embedding or database errors become a miss, never a throw', async () => {
  for (const opts of [{ embedFails: true }, { selectFails: true }]) {
    const { cache, events } = setup(opts);
    const { hit } = await cache.lookup({ question: 'q', scope, endpoint: 'chat' });
    assert.equal(hit, null);
    assert.equal(events.at(-1).result, 'error');
  }
});

test('empty or over-long questions are skipped without any call', async () => {
  const { cache, queries, events } = setup({ maxChars: 10 });
  for (const question of ['', '   ', 'x'.repeat(11), null]) {
    const { hit, vector } = await cache.lookup({ question, scope, endpoint: 'chat' });
    assert.equal(hit, null);
    assert.equal(vector, null);
  }
  assert.equal(queries.length, 0);
  assert.ok(events.every((e) => e.result === 'skip'));
});

test('store binds every value as a parameter and tags scope, endpoint, app and model', async () => {
  const { cache, queries, events } = setup();
  const evil = "x'; DROP TABLE semantic_cache.cache_entries; --";
  await cache.store({ question: evil, vector: VEC, scope, endpoint: 'chat', app: 'code-talk', answer: { ...ANSWER, response: 'uses $$ quotes $$' } });
  const { sql, params } = queries[0];
  assert.ok(!sql.includes('DROP TABLE') && !sql.includes('$$ quotes'), 'no user text in the SQL');
  assert.equal(params[1], evil);
  assert.equal(JSON.parse(params[3]).response, 'uses $$ quotes $$');
  assert.deepEqual(params[6], [scope, 'endpoint:chat', 'app:code-talk', 'model:e5-large']);
  assert.equal(events.at(-1).result, 'store');
});

test('store ignores missing vectors and empty answers', async () => {
  const { cache, queries } = setup();
  await cache.store({ question: 'q', vector: null, scope, endpoint: 'chat', app: 'a', answer: ANSWER });
  await cache.store({ question: 'q', vector: VEC, scope, endpoint: 'chat', app: 'a', answer: { response: '  ' } });
  assert.equal(queries.length, 0);
});

test('scope separates principals and refuses to build without one', () => {
  const base = { endpoint: 'chat', app: 'a', system: 'S', settings: {} };
  assert.notEqual(scopeTag({ ...base, principal: 'internal' }), scopeTag({ ...base, principal: 'client:firebook' }));
  assert.notEqual(scopeTag({ ...base, principal: 'internal/user:1' }), scopeTag({ ...base, principal: 'internal/user:2' }));
  assert.throws(() => scopeTag(base), /principal is required/);
});

test('principalFor: opt-in apps only, never unauthenticated public callers, per user when known', () => {
  const allowedApps = new Set(['code-talk']);
  assert.equal(principalFor({ app: 'educationelly', allowedApps, onPublicPort: false }), null);
  assert.equal(principalFor({ app: 'code-talk', allowedApps, onPublicPort: true }), null);
  assert.equal(principalFor({ app: 'code-talk', allowedApps, onPublicPort: true, client: 'firebook' }), 'client:firebook');
  assert.equal(principalFor({ app: 'code-talk', allowedApps, onPublicPort: false }), 'internal');
  assert.equal(principalFor({ app: 'code-talk', allowedApps, onPublicPort: false, userId: 'u7' }), 'internal/user:u7');
});
