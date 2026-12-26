import { test } from 'node:test';
import assert from 'node:assert/strict';
import { InMemorySpanExporter } from '@opentelemetry/sdk-trace-base';
import { SpanStatusCode } from '@opentelemetry/api';
import {
  initTracing,
  isTracingConfigured,
  startChatSpan,
  flushTracing,
  shutdownTracing,
  exportFailures,
  MAX_QUEUE_SIZE,
} from './tracing.js';

const RUN_ID = '3f2b8c1e-9a4d-4e6f-8b7a-1c2d3e4f5a6b';

function setup() {
  const exporter = new InMemorySpanExporter();
  assert.equal(initTracing({ endpoint: 'http://unused', apiKey: 'k', project: 'litellm', exporter }), true);
  return exporter;
}

async function finished(exporter) {
  await flushTracing();
  return exporter.getFinishedSpans();
}

test('unconfigured is inert', () => {
  assert.equal(initTracing({}), false);
  assert.equal(isTracingConfigured(), false);
  assert.equal(startChatSpan({ traceId: RUN_ID, app: 'a', input: 'hi' }), null);
});

test('span carries the conversation', async () => {
  const exporter = setup();
  const span = startChatSpan({ traceId: RUN_ID, app: 'bookmarked', userId: 'u1', threadId: 't1', input: 'hello' });
  span.end({ output: 'hi', usage: { prompt_tokens: 3, completion_tokens: 2 }, backend: 'groq', model: 'm' });
  const [s] = await finished(exporter);
  assert.equal(s.name, 'bookmarked-chat');
  assert.equal(s.attributes['openinference.span.kind'], 'AGENT');
  assert.equal(s.attributes['input.value'], 'hello');
  assert.equal(s.attributes['output.value'], 'hi');
  assert.equal(s.attributes['session.id'], 't1');
  assert.equal(s.attributes['user.id'], 'u1');
  assert.deepEqual(s.attributes['tag.tags'], ['bookmarked', 'gateway']);
  assert.equal(s.attributes['llm.token_count.prompt'], 3);
  assert.equal(s.attributes['llm.token_count.completion'], 2);
  const meta = JSON.parse(s.attributes.metadata);
  assert.deepEqual([meta.app, meta.source, meta.backend, meta.model], ['bookmarked', 'shared-ai-gateway', 'groq', 'm']);
  assert.equal(s.resource.attributes['openinference.project.name'], 'litellm');
  assert.equal(s.parentSpanContext, undefined);
});

test("trace id is the gateway's run id", async () => {
  const exporter = setup();
  startChatSpan({ traceId: RUN_ID, app: 'a', input: 'x' }).end({ output: 'y' });
  startChatSpan({ traceId: undefined, app: 'a', input: 'x' }).end({ output: 'y' });
  const [first, second] = await finished(exporter);
  assert.equal(first.spanContext().traceId, RUN_ID.replaceAll('-', ''));
  assert.match(second.spanContext().traceId, /^[0-9a-f]{32}$/);
  assert.notEqual(second.spanContext().traceId, first.spanContext().traceId);
});

test('traceparent matches the span', async () => {
  const exporter = setup();
  const span = startChatSpan({ traceId: RUN_ID, app: 'a', input: 'x' });
  const header = span.traceparent();
  span.end({ output: 'y' });
  const [s] = await finished(exporter);
  assert.equal(header, `00-${s.spanContext().traceId}-${s.spanContext().spanId}-01`);
});

test('fail marks an error', async () => {
  const exporter = setup();
  startChatSpan({ traceId: RUN_ID, app: 'a', input: 'x' }).fail(new Error('backend down'));
  const [s] = await finished(exporter);
  assert.equal(s.status.code, SpanStatusCode.ERROR);
  assert.equal(s.status.message, 'backend down');
  assert.equal(s.events[0].name, 'exception');
});

test('end twice exports once', async () => {
  const exporter = setup();
  const span = startChatSpan({ traceId: RUN_ID, app: 'a', input: 'x' });
  span.end({ output: 'first' });
  span.end({ output: 'second' });
  span.fail(new Error('late'));
  const spans = await finished(exporter);
  assert.equal(spans.length, 1);
  assert.equal(spans[0].attributes['output.value'], 'first');
  assert.equal(spans[0].status.code, SpanStatusCode.OK);
});

test('missing thread and odd inputs', async () => {
  const exporter = setup();
  startChatSpan({ traceId: RUN_ID, app: undefined, userId: 42, threadId: undefined, input: undefined }).end({});
  const [s] = await finished(exporter);
  assert.equal(s.name, 'gateway-chat');
  assert.equal('session.id' in s.attributes, false);
  assert.equal(s.attributes['user.id'], '42');
  assert.equal('input.value' in s.attributes, false);
  assert.deepEqual(s.attributes['tag.tags'], ['gateway']);
});

test('semantic cache hit is marked', async () => {
  const exporter = setup();
  startChatSpan({ traceId: RUN_ID, app: 'a', threadId: 't', input: 'q', cached: 'semantic' }).end({ output: 'a', backend: 'semantic-cache' });
  const [s] = await finished(exporter);
  assert.equal(JSON.parse(s.attributes.metadata).cached, 'semantic');
});

test('long input is clipped', async () => {
  const exporter = setup();
  startChatSpan({ traceId: RUN_ID, app: 'a', input: 'x'.repeat(1024 * 1024) }).end({ output: 'y' });
  const [s] = await finished(exporter);
  assert.ok(Buffer.byteLength(s.attributes['input.value']) <= 262144 + 64);
  assert.match(s.attributes['input.value'], /bytes kept\]$/);
});

test('failing exporter never throws and is counted', async () => {
  let calls = 0;
  let largest = 0;
  const failing = {
    export(spans, done) { calls += 1; largest = Math.max(largest, spans.length); done({ code: 1, error: new Error('phoenix down') }); },
    shutdown: async () => {},
    forceFlush: async () => {},
  };
  initTracing({ endpoint: 'http://unused', apiKey: 'k', project: 'litellm', exporter: failing });
  const before = (await exportFailures.get()).values[0]?.value ?? 0;
  for (let i = 0; i < 5000; i += 1) {
    startChatSpan({ app: 'a', input: 'x' }).end({ output: 'y' });
  }
  await flushTracing();
  const after = (await exportFailures.get()).values[0].value;
  assert.ok(calls > 0);
  assert.equal(after - before, calls);
  assert.ok(largest <= 512);
  assert.equal(MAX_QUEUE_SIZE, 2048);
});

test('shutdown returns even when the exporter hangs', async () => {
  const hanging = { export() {}, shutdown: () => new Promise(() => {}), forceFlush: () => new Promise(() => {}) };
  initTracing({ endpoint: 'http://unused', apiKey: 'k', project: 'litellm', exporter: hanging });
  startChatSpan({ app: 'a', input: 'x' }).end({ output: 'y' });
  const t = Date.now();
  await shutdownTracing(200);
  assert.ok(Date.now() - t < 1000);
});
