import { SpanStatusCode } from '@opentelemetry/api';
import { OTLPTraceExporter } from '@opentelemetry/exporter-trace-otlp-proto';
import { resourceFromAttributes } from '@opentelemetry/resources';
import { BasicTracerProvider, BatchSpanProcessor, RandomIdGenerator } from '@opentelemetry/sdk-trace-base';
import { SemanticConventions as SC, SEMRESATTRS_PROJECT_NAME } from '@arizeai/openinference-semantic-conventions';
import promClient from 'prom-client';

// Phoenix (Arize) tracing for the gateway's own view of a chat request.
//
// One AGENT span per chat request. LiteLLM sends its own spans to Phoenix (callback
// "arize_phoenix"); they nest under this span because the gateway passes this span's
// context to LiteLLM in a `traceparent` header.
//
// Manual spans only, on a provider that is NOT registered globally, and no
// auto-instrumentation: instrumenting the OpenAI client would record every model call
// a second time beside LiteLLM's span.
//
// Never in the way of a request: unconfigured means off, export errors are counted and
// swallowed, the queue is bounded (spans are dropped when Phoenix is down for long).

export const MAX_QUEUE_SIZE = 2048;
const MAX_FIELD_BYTES = 262144; // same cap as the Claude Code export hooks

export const exportFailures = new promClient.Counter({
  name: 'ai_gateway_phoenix_export_failures_total',
  help: 'Export calls to Phoenix that failed (each call carries a batch of spans)',
});

let provider = null;
let tracer = null;
let pendingTraceId = null;

// The gateway already generates a UUID per request (generateRunId) and uses it as the run id.
// Using the same value as the trace id makes the two systems joinable.
const random = new RandomIdGenerator();
const idGenerator = {
  generateTraceId() {
    const id = pendingTraceId;
    pendingTraceId = null;
    return id || random.generateTraceId();
  },
  generateSpanId: () => random.generateSpanId(),
};

function counted(exporter) {
  return {
    export(spans, done) {
      try {
        exporter.export(spans, (result) => {
          if (result.code !== 0) exportFailures.inc();
          done(result);
        });
      } catch (error) {
        exportFailures.inc();
        done({ code: 1, error });
      }
    },
    shutdown: () => exporter.shutdown(),
    forceFlush: () => (exporter.forceFlush ? exporter.forceFlush() : Promise.resolve()),
  };
}

/**
 * Set up tracing. Returns false (and stays inert) without an endpoint and a key.
 * `exporter` replaces the OTLP exporter (tests).
 */
export function initTracing({ endpoint, apiKey, project = 'litellm', exporter } = {}) {
  if (provider) provider.shutdown().catch(() => {});
  provider = null;
  tracer = null;
  if (!endpoint || !apiKey) return false;

  const target = exporter || new OTLPTraceExporter({ url: endpoint, headers: { Authorization: `Bearer ${apiKey}` } });
  provider = new BasicTracerProvider({
    resource: resourceFromAttributes({ [SEMRESATTRS_PROJECT_NAME]: project, 'service.name': 'shared-ai-gateway' }),
    idGenerator,
    spanProcessors: [
      new BatchSpanProcessor(counted(target), {
        maxQueueSize: MAX_QUEUE_SIZE,
        maxExportBatchSize: 256,
        scheduledDelayMillis: 2000,
        exportTimeoutMillis: 5000,
      }),
    ],
  });
  tracer = provider.getTracer('shared-ai-gateway');
  return true;
}

export function isTracingConfigured() {
  return !!tracer;
}

function clip(value) {
  const text = typeof value === 'string' ? value : JSON.stringify(value);
  const bytes = Buffer.byteLength(text);
  if (bytes <= MAX_FIELD_BYTES) return text;
  return `${Buffer.from(text).subarray(0, MAX_FIELD_BYTES).toString('utf8')}\n[truncated: ${MAX_FIELD_BYTES} of ${bytes} bytes kept]`;
}

/**
 * Open the span for one chat request. Returns null when tracing is off.
 * `traceId` is the gateway's run id (a UUID); it becomes the trace id.
 */
export function startChatSpan({ traceId, app, userId, threadId, input, cached } = {}) {
  if (!tracer) return null;
  try {
    const hex = typeof traceId === 'string' ? traceId.replaceAll('-', '').toLowerCase() : '';
    const meta = { app, source: 'shared-ai-gateway', ...(cached && { cached }) };
    const attributes = {
      [SC.OPENINFERENCE_SPAN_KIND]: 'AGENT',
      [SC.TAG_TAGS]: [app, 'gateway'].filter(Boolean),
      [SC.METADATA]: JSON.stringify(meta),
    };
    if (input !== undefined && input !== null) attributes[SC.INPUT_VALUE] = clip(input);
    if (threadId) attributes[SC.SESSION_ID] = String(threadId);
    if (userId !== undefined && userId !== null && userId !== '') attributes[SC.USER_ID] = String(userId);

    pendingTraceId = /^[0-9a-f]{32}$/.test(hex) ? hex : null;
    const span = tracer.startSpan(`${app || 'gateway'}-chat`, { root: true, attributes });
    pendingTraceId = null;

    let open = true;
    const close = (finish) => {
      if (!open) return;
      open = false;
      try {
        finish();
      } catch (error) {
        console.warn(`[Phoenix] span not completed: ${error.message}`);
      }
      span.end();
    };
    return {
      /** W3C trace context for the call to LiteLLM, so its spans nest under this one. */
      traceparent() {
        const ctx = span.spanContext();
        return `00-${ctx.traceId}-${ctx.spanId}-01`;
      },
      end({ output, usage, backend, model } = {}) {
        close(() => {
          if (output !== undefined && output !== null) span.setAttribute(SC.OUTPUT_VALUE, clip(output));
          if (usage?.prompt_tokens !== undefined) span.setAttribute(SC.LLM_TOKEN_COUNT_PROMPT, usage.prompt_tokens);
          if (usage?.completion_tokens !== undefined) span.setAttribute(SC.LLM_TOKEN_COUNT_COMPLETION, usage.completion_tokens);
          span.setAttribute(SC.METADATA, JSON.stringify({ ...meta, ...(backend && { backend }), ...(model && { model }) }));
          span.setStatus({ code: SpanStatusCode.OK });
        });
      },
      fail(error) {
        close(() => {
          span.recordException(error);
          span.setStatus({ code: SpanStatusCode.ERROR, message: error?.message || String(error) });
        });
      },
    };
  } catch (error) {
    pendingTraceId = null;
    console.warn(`[Phoenix] span not started: ${error.message}`);
    return null;
  }
}

/** Send what is queued now. Never throws. */
export async function flushTracing() {
  if (!provider) return;
  try {
    await provider.forceFlush();
  } catch {
    // counted by the exporter wrapper
  }
}

/** Flush and stop, waiting at most `timeoutMs`. Never throws. */
export async function shutdownTracing(timeoutMs = 3000) {
  if (!provider) return;
  const current = provider;
  provider = null;
  tracer = null;
  let timer;
  await Promise.race([
    current.shutdown().catch(() => {}),
    new Promise((resolve) => { timer = setTimeout(resolve, timeoutMs); }),
  ]);
  clearTimeout(timer);
}
