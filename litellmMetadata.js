import { randomUUID } from 'crypto';

// Per-request metadata the gateway hands to LiteLLM, and the id that ties a gateway
// request to its trace.

export function generateRunId() {
  return randomUUID();
}

/**
 * Build the metadata object for a LiteLLM proxy request. LiteLLM passes it to its
 * observability callback. Absent fields are left out; no trace id means no metadata.
 */
export function buildLiteLLMMetadata({ traceId, app, userId, threadId }) {
  if (!traceId) return undefined;

  const metadata = {
    parent_run_id: traceId,
    tags: [app, 'gateway'].filter(Boolean),
  };

  if (userId) metadata.trace_user_id = userId;
  if (threadId) metadata.thread_id = threadId;
  if (app) metadata.app = app;

  return metadata;
}
