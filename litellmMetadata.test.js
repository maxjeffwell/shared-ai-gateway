import test from 'node:test';
import assert from 'node:assert/strict';
import { generateRunId, buildLiteLLMMetadata } from './litellmMetadata.js';

test('metadata carries trace, app, user and thread', () => {
  assert.deepEqual(
    buildLiteLLMMetadata({ traceId: 't1', app: 'a', userId: 'u', threadId: 'th' }),
    { parent_run_id: 't1', tags: ['a', 'gateway'], trace_user_id: 'u', thread_id: 'th', app: 'a' },
  );
});

test('metadata omits absent fields', () => {
  const m = buildLiteLLMMetadata({ traceId: 't1', app: 'a' });
  assert.deepEqual(m, { parent_run_id: 't1', tags: ['a', 'gateway'], app: 'a' });
  for (const v of Object.values(m)) assert.ok(v !== undefined && v !== null);
  assert.deepEqual(buildLiteLLMMetadata({ traceId: 't1' }), { parent_run_id: 't1', tags: ['gateway'] });
});

test('no trace id means no metadata', () => {
  assert.equal(buildLiteLLMMetadata({ app: 'a' }), undefined);
});

test('generateRunId returns a UUID', () => {
  assert.match(generateRunId(), /^[0-9a-f-]{36}$/);
  assert.notEqual(generateRunId(), generateRunId());
});
