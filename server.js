import express from 'express';
import cors from 'cors';
import dotenv from 'dotenv';
import fetch from 'node-fetch';
import dns from 'node:dns/promises';
import net from 'node:net';
import https from 'node:https';
import { createHash, timingSafeEqual } from 'crypto';
import Redis from 'ioredis';
import promClient from 'prom-client';
import Anthropic from '@anthropic-ai/sdk';
import OpenAI from 'openai';
import { initProducer, sendAIEvent, closeKafka, isKafkaConnected } from './kafka/producer.js';
import { createAIEvent, createAIErrorEvent } from './kafka/AIEvent.js';
import {
  generateRunId,
  startTrace,
  endTrace,
  errorTrace,
  trackChatMessage,
  buildLiteLLMMetadata,
  isLunaryConfigured
} from './lunary.js';
import { createLocalLlm } from './localLlm.js';
import { readFileSync } from 'node:fs';
import pg from 'pg';
import { createSemanticCache, scopeTag, principalFor, RERANK_SAME_QUESTION_INSTRUCTION } from './semanticCache.js';
import { capAiRequests } from './requestCaps.js';

dotenv.config();

// =============================================================================
// PROMETHEUS METRICS
// =============================================================================
promClient.collectDefaultMetrics({ prefix: 'gateway_', eventLoopMonitoringPrecision: 100 });

const requestCounter = new promClient.Counter({
  name: 'gateway_requests_total',
  help: 'Total requests by backend and endpoint',
  labelNames: ['backend', 'endpoint', 'status']
});

const requestDuration = new promClient.Histogram({
  name: 'gateway_request_duration_seconds',
  help: 'Request duration by backend',
  labelNames: ['backend', 'endpoint'],
  buckets: [0.1, 0.5, 1, 2, 5, 10, 30, 60]
});

const fallbackCounter = new promClient.Counter({
  name: 'gateway_fallback_total',
  help: 'Fallback events from one tier to another',
  labelNames: ['from_tier', 'to_tier', 'reason']
});

const cacheCounter = new promClient.Counter({
  name: 'gateway_cache_total',
  help: 'Cache hits and misses',
  labelNames: ['result']
});

const backendGauge = new promClient.Gauge({
  name: 'gateway_backend_healthy',
  help: 'Backend health status (1=healthy, 0=unhealthy)',
  labelNames: ['backend']
});

// =============================================================================
// REDIS CACHE CONFIGURATION
// =============================================================================
const REDIS_URL = process.env.REDIS_URL || 'redis://redis:6379';
// Never log credentials: REDIS_URL carries the password (2026-12-15: it was printed on
// every connect and in the startup banner, and pod logs are readable via the POP demo).
const REDIS_URL_SAFE = (() => {
  try {
    const u = new URL(REDIS_URL);
    return `${u.protocol}//${u.username ? `${u.username}@` : ''}${u.host}${u.pathname || ''}`;
  } catch {
    return '<unparseable REDIS_URL>';
  }
})();
const CACHE_ENABLED = process.env.CACHE_ENABLED !== 'false';
const CACHE_TTL = parseInt(process.env.CACHE_TTL || '3600'); // 1 hour default

let redis = null;
if (CACHE_ENABLED) {
  try {
    redis = new Redis(REDIS_URL, {
      maxRetriesPerRequest: 3,
      retryDelayOnFailover: 100,
      lazyConnect: true
    });
    redis.on('error', (err) => console.warn('[Redis] Connection error:', err.message));
    redis.on('connect', () => console.log('[Redis] Connected to', REDIS_URL_SAFE));
  } catch (err) {
    console.warn('[Redis] Failed to initialize:', err.message);
  }
}

// =============================================================================
// KAFKA EVENT PRODUCER
// =============================================================================
if (process.env.KAFKA_ENABLED !== 'false') {
  initProducer().catch(() => {
    console.warn('[Kafka] Producer unavailable, events will not be published');
  });
}

/** Emit an AI event to Kafka (fire-and-forget). */
function emitAIEvent(endpoint, app, result, startTime) {
  sendAIEvent(createAIEvent({ endpoint, app, result, latencyMs: Date.now() - startTime }));
}

/** Emit an error event to Kafka (fire-and-forget). */
function emitAIError(endpoint, app, error, startTime) {
  sendAIEvent(createAIErrorEvent({ endpoint, app, error, latencyMs: Date.now() - startTime }));
}

/**
 * Generate cache key from prompt and options
 */
function getCacheKey(prompt, options = {}) {
  const data = JSON.stringify({ prompt, ...options });
  return 'ai:' + createHash('sha256').update(data).digest('hex').substring(0, 32);
}

/**
 * Get cached response
 */
async function getFromCache(key) {
  if (!redis || !CACHE_ENABLED) return null;
  try {
    const cached = await redis.get(key);
    if (cached) {
      console.log(`[Cache] HIT: ${key.substring(0, 20)}...`);
      cacheCounter.inc({ result: 'hit' });
      return JSON.parse(cached);
    }
    cacheCounter.inc({ result: 'miss' });
  } catch (err) {
    console.warn('[Cache] Get error:', err.message);
  }
  return null;
}

/**
 * Store response in cache
 * Only caches non-empty responses to avoid caching failures
 */
async function setInCache(key, value, ttl = CACHE_TTL) {
  if (!redis || !CACHE_ENABLED) return;

  // Don't cache empty or invalid responses
  if (!value || !value.response || value.response.trim() === '' || value.response.length < 5) {
    console.log(`[Cache] SKIP: Not caching empty/short response`);
    return;
  }

  try {
    await redis.setex(key, ttl, JSON.stringify(value));
    console.log(`[Cache] SET: ${key.substring(0, 20)}... (TTL: ${ttl}s)`);
  } catch (err) {
    console.warn('[Cache] Set error:', err.message);
  }
}

const app = express();
const PORT = process.env.PORT || 8002;

// =============================================================================
// LLM INFERENCE BACKEND CONFIGURATION - Tiered Fallback
// =============================================================================
// Tier 0: OVMS LLM - qwen2.5-1.5b-instruct on the Intel iGPU (free, in-cluster)
// Tier 3: HuggingFace Router - OpenAI-compatible API (free)
// Tier 3b: Groq Cloud (free tier)
// Tier 4: RunPod GPU - RTX 4090 serverless (paid, last resort)
// Tiers 1-2 (Ollama local GPU / VPS CPU llama) removed 2026-10-02.
// =============================================================================

// Tier 3: HuggingFace Inference API (migrated to router.huggingface.co)
const HUGGINGFACE_API_KEY = process.env.HUGGINGFACE_API_KEY;
const HUGGINGFACE_MODEL = process.env.HF_MODEL || 'meta-llama/Llama-3.1-8B-Instruct';
const HF_BASE_URL = 'https://router.huggingface.co/v1';

// Tier 0: OVMS LLM on the Intel iGPU (2026-10-01). OpenAI-compatible /v3 API on the
// same OVMS that serves e5-large embeddings. Free, in-cluster, ~1 s for tags.
const OVMS_LLM_URL = process.env.OVMS_LLM_URL; // e.g. http://ovms-embeddings.ovms:8000/v3
const OVMS_LLM_MODEL = process.env.OVMS_LLM_MODEL || 'qwen2.5-1.5b-instruct';

// Lens Loop Observability - proxy for LLM tracing (optional)
// When enabled, routes requests through Lens Loop for observability
const LENS_LOOP_PROXY = process.env.LENS_LOOP_PROXY; // e.g., http://host.docker.internal:31300
const LENS_LOOP_PROJECT = process.env.LENS_LOOP_PROJECT || 'lens-loop-project';

// Tier 4: RunPod GPU - Llama 3.1 8B on RTX 4090 (cloud, serverless)
const RUNPOD_API_KEY = process.env.RUNPOD_API_KEY;
const RUNPOD_ENDPOINT_ID = process.env.RUNPOD_ENDPOINT_ID;
const RUNPOD_BASE_URL = RUNPOD_ENDPOINT_ID
  ? `https://api.runpod.ai/v2/${RUNPOD_ENDPOINT_ID}`
  : null;
const RUNPOD_MODEL = process.env.RUNPOD_MODEL || 'meta-llama/Llama-3.1-8B-Instruct';

// Backend preference: 'auto' (smart fallback), 'huggingface', 'runpod'
const BACKEND_PREFERENCE = process.env.BACKEND_PREFERENCE || 'auto';

// =============================================================================
// EMBEDDING BACKEND CONFIGURATION - 2-Tier Fallback
// =============================================================================
// Tier 1: EMBEDDING_PRIMARY_URL   (2026-09-30: OVMS on the Intel iGPU, e5-large)
// Tier 2: EMBEDDING_FALLBACK_URL  (same protocol; defaults to the primary)
// EMBEDDING_API selects the wire protocol of BOTH tiers:
//   'openai' -> POST {url}/v3/embeddings {model, input}   (OpenVINO Model Server)
//   'triton' -> POST {url}/v2/models/{model}/infer BYTES  (legacy Triton, retired)
// Both servers answer GET {url}/v2/health/ready, which the health checks use.
// =============================================================================
const EMBEDDING_PRIMARY_URL = process.env.EMBEDDING_PRIMARY_URL; // e.g., http://ovms-embeddings.ovms:8000
const EMBEDDING_FALLBACK_URL = process.env.EMBEDDING_FALLBACK_URL || EMBEDDING_PRIMARY_URL || 'http://triton-embeddings:8000';
const EMBEDDING_MODEL = process.env.EMBEDDING_MODEL || 'bge_embeddings';
const EMBEDDING_API = (process.env.EMBEDDING_API || 'triton').toLowerCase(); // 'openai' | 'triton'
// Human-readable tier labels for /health, /api/backends, response.backend and logs.
// Derived from the protocol so the labels follow the backend; override via env if needed.
const EMBEDDING_PRIMARY_LABEL = process.env.EMBEDDING_PRIMARY_LABEL
  || (EMBEDDING_API === 'openai' ? 'OVMS embeddings (Intel iGPU)' : 'Local GPU Triton');
const EMBEDDING_FALLBACK_LABEL = process.env.EMBEDDING_FALLBACK_LABEL
  || (EMBEDDING_API === 'openai' ? 'OVMS embeddings (fallback)' : 'VPS CPU Triton');

// =============================================================================
// ANTHROPIC (CLAUDE) CONFIGURATION - Premium tier for complex reasoning
// =============================================================================
// Use Claude for tasks requiring deep reasoning, K8s analysis, complex debugging
// When Lens Loop is enabled, routes through LiteLLM proxy for observability
// =============================================================================
const ANTHROPIC_API_KEY = process.env.ANTHROPIC_API_KEY;
const ANTHROPIC_MODEL = process.env.ANTHROPIC_MODEL || 'claude-sonnet-4-20250514';

// LiteLLM proxy URL - provides OpenAI-compatible interface for Claude
// Used with Lens Loop for observability (Lens Loop → LiteLLM → Anthropic)
// External URL via Cloudflare tunnel so Lens Loop (external) can reach it
const LITELLM_URL = process.env.LITELLM_URL || 'https://litellm.el-jefe.me';
// LiteLLM virtual key for this gateway (LiteLLM enforces keys since 2026-10-23; spend is tracked per key)
const LITELLM_API_KEY = process.env.LITELLM_API_KEY || 'not-needed';
// 2026-12-01: route for the local model (Tier 0). 'litellm' = through LiteLLM, which spreads
// requests over the model-server copies and retries on another copy; 'direct' = the ovms-llm Service.
// See localLlm.js for when the litellm route falls back to direct.
const LOCAL_LLM_ROUTER = (process.env.LOCAL_LLM_ROUTER || 'direct').trim().toLowerCase();
const LITELLM_LOCAL_MODEL = process.env.LITELLM_LOCAL_MODEL || 'local-llama';

// Initialize Anthropic client (native SDK - fallback when Lens Loop unavailable)
let anthropicClient = null;
if (ANTHROPIC_API_KEY) {
  anthropicClient = new Anthropic({ apiKey: ANTHROPIC_API_KEY });
}

// OpenAI client for Claude via Lens Loop → LiteLLM (initialized after function defs)
let openaiClientForClaude = null;

// =============================================================================
// GROQ CONFIGURATION - Free tier for education/code apps
// =============================================================================
// Fast inference on Llama models, used for code-talk, educationelly apps
// OpenAI-compatible API
// =============================================================================
const GROQ_API_KEY = process.env.GROQ_API_KEY;
const GROQ_MODEL = process.env.GROQ_MODEL || 'openai/gpt-oss-120b';
const GROQ_API_URL = 'https://api.groq.com/openai/v1';

// Apps that should use Groq instead of other backends
const GROQ_APPS = ['code-talk', 'educationelly', 'educationelly-graphql', 'bookmarks'];

// Initialize Groq client (OpenAI-compatible)
let groqClient = null;
if (GROQ_API_KEY) {
  groqClient = new OpenAI({
    apiKey: GROQ_API_KEY,
    baseURL: GROQ_API_URL
  });
  console.log(`[Groq] Initialized with model: ${GROQ_MODEL}`);
}

// ---------------------------------------------------------------------------
// Semantic answer cache (2026-12-09): pg_semantic_cache table on pg-ha, see
// semanticCache.js. Used by /api/ai/generate and single-turn /api/ai/chat only.
// Off unless SEMANTIC_CACHE_ENABLED=true and the PG* settings are present.
// ---------------------------------------------------------------------------
const SEMANTIC_CACHE_ENABLED = process.env.SEMANTIC_CACHE_ENABLED === 'true' && !!process.env.PGHOST;
const semanticCacheCounter = new promClient.Counter({
  name: 'gateway_semantic_cache_total',
  help: 'Semantic cache lookups and writes by endpoint and result (hit, miss, store, skip, error)',
  labelNames: ['endpoint', 'result', 'reason']
});
const semanticCacheScore = new promClient.Histogram({
  name: 'gateway_semantic_cache_hit_score',
  help: 'Embedding similarity and reranker score of semantic cache hits',
  labelNames: ['stage'],
  buckets: [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1]
});
// Opt-in per app (context.app / body.app): only apps whose answers are not personal.
const SEMANTIC_CACHE_APPS = new Set((process.env.SEMANTIC_CACHE_APPS || '').split(',').map(a => a.trim()).filter(Boolean));
/**
 * Who may share cached answers. Public-port requests: the authenticated client key only
 * (unauthenticated ones are never cached). In-cluster requests: 'internal'. A userId, when the
 * app sends one, narrows it to that user. Entries are never read across principals, so one
 * caller can neither see nor poison another's answers.
 */
function semanticPrincipal(req, app, userId) {
  return principalFor({ app, allowedApps: SEMANTIC_CACHE_APPS, onPublicPort: req.socket.localPort === PUBLIC_PORT,
    client: req.gatewayClient, userId });
}
let semanticCache = null;
if (SEMANTIC_CACHE_ENABLED) {
  const caFile = process.env.PGSSLROOTCERT;
  const pgPool = new pg.Pool({
    max: 3,
    connectionTimeoutMillis: 2000,
    idleTimeoutMillis: 60000,
    statement_timeout: 1500,
    // pg-ha by NAME (pg-ha.home.arpa): node-postgres checks the certificate against the host name.
    ssl: caFile ? { ca: readFileSync(caFile, 'utf8'), servername: process.env.PGHOST } : undefined,
  });
  pgPool.on('error', (err) => console.warn('[SemanticCache] idle client error:', err.message));
  semanticCache = createSemanticCache({
    pool: pgPool,
    embed: async (text) => (await getEmbeddings(text)).embedding,
    rerank: (query, docs) => rerankScores(query, docs, RERANK_SAME_QUESTION_INSTRUCTION, 5000),
    observe: ({ endpoint, result, reason = '', similarity, rerankScore }) => {
      semanticCacheCounter.inc({ endpoint, result, reason });
      if (result === 'hit') {
        semanticCacheScore.observe({ stage: 'embedding' }, similarity);
        semanticCacheScore.observe({ stage: 'reranker' }, rerankScore);
      }
    },
    embedMin: Number(process.env.SEMANTIC_CACHE_EMBED_MIN || 0.87),
    rerankMin: Number(process.env.SEMANTIC_CACHE_RERANK_MIN || 0.6),
    ttlSeconds: Number(process.env.SEMANTIC_CACHE_TTL || 86400),
    model: EMBEDDING_MODEL,
  });
  setInterval(async () => {
    const n = await semanticCache.evictExpired();
    if (n > 0) console.log(`[SemanticCache] evicted ${n} expired entries`);
  }, 3600 * 1000).unref();
  console.log(`[SemanticCache] enabled (host ${process.env.PGHOST}, db ${process.env.PGDATABASE})`);
}

// Health check cache (avoid hammering backends)
const healthCache = {
  ovmsLlm: { status: 'unknown', lastCheck: 0 },
  huggingface: { status: 'unknown', lastCheck: 0 },
  runpod: { status: 'unknown', lastCheck: 0 },
  anthropic: { status: 'unknown', lastCheck: 0 },
  groq: { status: 'unknown', lastCheck: 0 },
  embeddingPrimary: { status: 'unknown', lastCheck: 0 },
  embeddingFallback: { status: 'unknown', lastCheck: 0 }
};
const HEALTH_CACHE_TTL = 30000; // 30 seconds

/**
 * Check if HuggingFace Inference API is configured
 */
function isOvmsLlmConfigured() {
  return !!OVMS_LLM_URL;
}

function isHuggingFaceConfigured() {
  return !!HUGGINGFACE_API_KEY;
}

/**
 * Check if Lens Loop observability proxy is configured
 */
function isLensLoopConfigured() {
  return !!LENS_LOOP_PROXY;
}

// Initialize OpenAI client for Claude via Lens Loop → LiteLLM
// This enables observability by routing through Lens Loop proxy
if (isLensLoopConfigured() && ANTHROPIC_API_KEY) {
  // Route through Lens Loop proxy to LiteLLM
  // URL format: {lens-loop}/openai/{protocol}/{litellm-host}/v1
  const litellmHost = LITELLM_URL.replace(/^https?:\/\//, '');
  const protocol = LITELLM_URL.startsWith('https') ? 'https' : 'http';
  const lensLoopBaseUrl = `${LENS_LOOP_PROXY}/openai/${protocol}/${litellmHost}/v1`;

  openaiClientForClaude = new OpenAI({
    apiKey: LITELLM_API_KEY,
    baseURL: lensLoopBaseUrl,
    defaultHeaders: {
      'X-Loop-Project': LENS_LOOP_PROJECT
    }
  });
  console.log(`[Anthropic] Lens Loop enabled via LiteLLM: ${lensLoopBaseUrl}`);
}

// Initialize Claude client with direct LiteLLM for Lunary observability
// Used when Lens Loop is unavailable - routes directly to LiteLLM → Claude
let claudeClientWithLiteLLM = null;
if (LITELLM_URL && ANTHROPIC_API_KEY) {
  claudeClientWithLiteLLM = new OpenAI({
    apiKey: LITELLM_API_KEY,
    baseURL: `${LITELLM_URL}/v1`
  });
  console.log(`[Anthropic] LiteLLM direct enabled for Lunary: ${LITELLM_URL}/v1`);
}

// Initialize Groq client with Lens Loop for observability
// Routes through Lens Loop → LiteLLM → Groq (same pattern as Claude)
let groqClientWithLensLoop = null;
if (isLensLoopConfigured() && GROQ_API_KEY) {
  // Route through Lens Loop proxy to LiteLLM (which handles Groq)
  const litellmHost = LITELLM_URL.replace(/^https?:\/\//, '');
  const protocol = LITELLM_URL.startsWith('https') ? 'https' : 'http';
  const lensLoopGroqUrl = `${LENS_LOOP_PROXY}/openai/${protocol}/${litellmHost}/v1`;

  groqClientWithLensLoop = new OpenAI({
    apiKey: LITELLM_API_KEY,
    baseURL: lensLoopGroqUrl,
    defaultHeaders: {
      'X-Loop-Project': LENS_LOOP_PROJECT
    }
  });
  console.log(`[Groq] Lens Loop enabled via LiteLLM: ${lensLoopGroqUrl}`);
}

// Initialize Groq client with direct LiteLLM for Lunary observability
// Used when Lens Loop is unavailable - routes directly to LiteLLM → Groq
let groqClientWithLiteLLM = null;
if (LITELLM_URL && GROQ_API_KEY) {
  groqClientWithLiteLLM = new OpenAI({
    apiKey: LITELLM_API_KEY,
    baseURL: `${LITELLM_URL}/v1`
  });
  console.log(`[Groq] LiteLLM direct enabled for Lunary: ${LITELLM_URL}/v1`);
}

/**
 * Check if RunPod is configured
 */
function isRunPodConfigured() {
  return !!(RUNPOD_API_KEY && RUNPOD_ENDPOINT_ID);
}

/**
 * Check if Anthropic (Claude) is configured
 */
function isAnthropicConfigured() {
  return !!ANTHROPIC_API_KEY && !!anthropicClient;
}

/**
 * Check if Groq is configured
 */
function isGroqConfigured() {
  return !!GROQ_API_KEY && !!groqClient;
}

/**
 * Check if an app should use Groq backend
 */
function shouldUseGroq(appName) {
  return isGroqConfigured() && GROQ_APPS.includes(appName);
}

/**
 * Quick health check with caching (avoids hammering backends)
 */
async function checkBackendHealth(backend) {
  const now = Date.now();
  const cache = healthCache[backend];

  // Return cached status if fresh
  if (cache && (now - cache.lastCheck) < HEALTH_CACHE_TTL) {
    return cache.status === 'healthy';
  }

  try {
    let url, timeout = 3000;

    switch (backend) {
      case 'ovmsLlm':
        if (!isOvmsLlmConfigured()) return false;
        url = `${OVMS_LLM_URL}/models`;
        break;
      case 'huggingface':
        if (!isHuggingFaceConfigured()) return false;
        url = `${HF_BASE_URL}/models`;
        break;
      case 'runpod':
        if (!isRunPodConfigured()) return false;
        url = `${RUNPOD_BASE_URL}/health`;
        break;
      case 'anthropic':
        // Anthropic doesn't have a health endpoint, just check if configured
        if (!isAnthropicConfigured()) return false;
        healthCache[backend] = { status: 'healthy', lastCheck: now };
        return true;
      default:
        return false;
    }

    const options = {
      method: 'GET',
      signal: AbortSignal.timeout(timeout)
    };

    if (backend === 'runpod') {
      options.headers = { 'Authorization': `Bearer ${RUNPOD_API_KEY}` };
    }

    if (backend === 'huggingface') {
      options.headers = { 'Authorization': `Bearer ${HUGGINGFACE_API_KEY}` };
    }

    const response = await fetch(url, options);
    const healthy = response.ok;

    healthCache[backend] = { status: healthy ? 'healthy' : 'unhealthy', lastCheck: now };
    return healthy;
  } catch (error) {
    healthCache[backend] = { status: 'unavailable', lastCheck: now };
    return false;
  }
}

const callLocalLlm = createLocalLlm({
  router: LOCAL_LLM_ROUTER,
  litellmUrl: LITELLM_URL,
  litellmApiKey: LITELLM_API_KEY,
  litellmModel: LITELLM_LOCAL_MODEL,
  ovmsUrl: OVMS_LLM_URL,
  ovmsModel: OVMS_LLM_MODEL,
  // Without this a rejected key or a broken LiteLLM config would only show in the logs:
  // every call would still succeed, through the direct route.
  onFallback: (reason) => fallbackCounter.inc({ from_tier: 'ovms-llm-litellm', to_tier: 'ovms-llm-direct', reason }),
});

/**
 * Call the OVMS LLM (OpenVINO, Intel iGPU) - OpenAI-compatible chat completions
 */
async function callOvmsLlm(messages, options = {}) {
  if (!isOvmsLlmConfigured()) {
    throw new Error('OVMS LLM not configured');
  }
  const { maxTokens = 512, temperature = 0.7, lunaryMetadata } = options;
  return callLocalLlm(messages, { maxTokens, temperature, metadata: lunaryMetadata });
}

/**
 * Call HuggingFace Inference API
 * Fast, reliable inference for open-source models
 */
async function callHuggingFace(messages, options = {}) {
  if (!isHuggingFaceConfigured()) {
    throw new Error('HuggingFace not configured');
  }

  const { maxTokens = 1024, temperature = 0.7 } = options;

  console.log(`[HuggingFace] Calling ${HUGGINGFACE_MODEL} via router`);

  const response = await fetch(`${HF_BASE_URL}/chat/completions`, {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${HUGGINGFACE_API_KEY}`,
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({
      model: HUGGINGFACE_MODEL,
      messages,
      max_tokens: maxTokens,
      temperature
    }),
    signal: AbortSignal.timeout(60000)
  });

  if (!response.ok) {
    const error = await response.text();
    throw new Error(`HuggingFace error ${response.status}: ${error}`);
  }

  const data = await response.json();
  const content = data.choices?.[0]?.message?.content || '';

  console.log(`[HuggingFace] ✓ Response received (${content.length} chars)`);

  return {
    response: content.trim(),
    model: HUGGINGFACE_MODEL,
    backend: 'huggingface',
    usage: data.usage || { prompt_tokens: 0, completion_tokens: 0 }
  };
}

/**
 * Call RunPod vLLM serverless endpoint
 * Uses simple prompt format (not OpenAI chat format)
 */
async function callRunPod(messages, options = {}) {
  if (!isRunPodConfigured()) {
    throw new Error('RunPod not configured');
  }

  const {
    maxTokens = 1024,
    temperature = 0.7
  } = options;

  // Convert messages to Llama 3.1 chat template format
  let prompt = '<|begin_of_text|>';
  for (const msg of messages) {
    if (msg.role === 'system') {
      prompt += `<|start_header_id|>system<|end_header_id|>\n\n${msg.content}<|eot_id|>`;
    } else if (msg.role === 'user') {
      prompt += `<|start_header_id|>user<|end_header_id|>\n\n${msg.content}<|eot_id|>`;
    }
  }
  prompt += '<|start_header_id|>assistant<|end_header_id|>\n\n';

  const payload = {
    input: {
      prompt,
      max_tokens: maxTokens,
      temperature,
      stop: ['<|eot_id|>', '<|end_of_text|>']  // Llama 3.1 stop tokens
    }
  };

  console.log(`[RunPod] Calling ${RUNPOD_MODEL} with prompt (${prompt.length} chars)`);

  const response = await fetch(`${RUNPOD_BASE_URL}/runsync`, {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${RUNPOD_API_KEY}`,
      'Content-Type': 'application/json'
    },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(120000) // 2 min timeout
  });

  if (!response.ok) {
    const error = await response.text();
    throw new Error(`RunPod API error ${response.status}: ${error}`);
  }

  const result = await response.json();

  if (result.status === 'FAILED') {
    throw new Error(`RunPod job failed: ${result.error || 'Unknown error'}`);
  }

  // Extract response from vLLM format: output[0].choices[0].tokens[0]
  const content = result.output?.[0]?.choices?.[0]?.tokens?.[0]
    || result.output?.text
    || '';

  // Calculate usage from result
  const usage = result.output?.[0]?.usage || null;

  console.log(`[RunPod] ✓ Response received (${content.length} chars)`);

  return {
    response: content.trim(),
    model: RUNPOD_MODEL,
    backend: 'runpod',
    usage
  };
}

/**
 * Call Anthropic Claude API
 * Best for complex reasoning, K8s analysis, debugging
 * Uses OpenAI SDK via Lens Loop → LiteLLM when enabled for observability
 * Falls back to native Anthropic SDK when Lens Loop unavailable
 */
async function callAnthropic(messages, options = {}) {
  if (!isAnthropicConfigured()) {
    throw new Error('Anthropic not configured');
  }

  const startTime = Date.now();
  const { maxTokens = 1024, temperature = 0.7, lunaryMetadata } = options;

  // Extract system message if present (for native SDK)
  let systemPrompt = '';
  const chatMessages = [];

  for (const msg of messages) {
    if (msg.role === 'system') {
      systemPrompt = msg.content;
    } else {
      chatMessages.push({
        role: msg.role,
        content: msg.content
      });
    }
  }

  console.log(`[Anthropic] Calling ${ANTHROPIC_MODEL} with ${chatMessages.length} messages`);

  // Try Lens Loop → LiteLLM for observability if configured
  if (openaiClientForClaude) {
    try {
      console.log(`[Anthropic] Using Lens Loop → LiteLLM for observability`);

      // OpenAI format includes system message in messages array
      const openaiMessages = systemPrompt
        ? [{ role: 'system', content: systemPrompt }, ...chatMessages]
        : chatMessages;
      const response = await openaiClientForClaude.chat.completions.create({
        model: 'claude-sonnet', // LiteLLM model alias
        messages: openaiMessages,
        max_tokens: maxTokens,
        temperature,
        // Lunary metadata goes in the params: SDK v6 RequestOptions.body REPLACES the whole body (dropped messages -> LiteLLM 400)
        ...(lunaryMetadata && { metadata: lunaryMetadata })
      });

      const content = response.choices[0]?.message?.content || '';
      const usage = {
        prompt_tokens: response.usage?.prompt_tokens,
        completion_tokens: response.usage?.completion_tokens
      };

      const durationMs = Date.now() - startTime;
      console.log(`[Anthropic] ✓ Response via Lens Loop (${content.length} chars) in ${durationMs}ms - traced in project: ${LENS_LOOP_PROJECT}`);

      return {
        response: content.trim(),
        model: ANTHROPIC_MODEL,
        backend: 'anthropic (traced)',
        usage
      };
    } catch (lensLoopError) {
      console.warn(`[Anthropic] Lens Loop error: ${lensLoopError.message}, trying LiteLLM direct...`);
    }
  }

  // Try direct LiteLLM for Lunary observability (when Lens Loop unavailable)
  if (claudeClientWithLiteLLM) {
    try {
      console.log(`[Anthropic] Using LiteLLM direct for Lunary observability`);

      const openaiMessages = systemPrompt
        ? [{ role: 'system', content: systemPrompt }, ...chatMessages]
        : chatMessages;
      const response = await claudeClientWithLiteLLM.chat.completions.create({
        model: 'claude-sonnet', // LiteLLM model alias
        messages: openaiMessages,
        max_tokens: maxTokens,
        temperature,
        // Lunary metadata goes in the params: SDK v6 RequestOptions.body REPLACES the whole body (dropped messages -> LiteLLM 400)
        ...(lunaryMetadata && { metadata: lunaryMetadata })
      });

      const content = response.choices[0]?.message?.content || '';
      const usage = {
        prompt_tokens: response.usage?.prompt_tokens,
        completion_tokens: response.usage?.completion_tokens
      };

      const durationMs = Date.now() - startTime;
      console.log(`[Anthropic] ✓ Response via LiteLLM/Lunary (${content.length} chars) in ${durationMs}ms`);

      return {
        response: content.trim(),
        model: ANTHROPIC_MODEL,
        backend: 'anthropic (lunary)',
        usage
      };
    } catch (litellmError) {
      console.warn(`[Anthropic] LiteLLM error: ${litellmError.message}, falling back to native SDK`);
    }
  }

  // Fallback to native Anthropic SDK (no tracing)
  console.log(`[Anthropic] Using native Anthropic SDK (no tracing)`);

  const response = await anthropicClient.messages.create({
    model: ANTHROPIC_MODEL,
    max_tokens: maxTokens,
    ...(systemPrompt && { system: systemPrompt }),
    messages: chatMessages
  });

  const content = response.content[0]?.text || '';
  const usage = {
    prompt_tokens: response.usage?.input_tokens,
    completion_tokens: response.usage?.output_tokens
  };

  const durationMs = Date.now() - startTime;

  console.log(`[Anthropic] ✓ Response received (${content.length} chars) in ${durationMs}ms`);

  return {
    response: content.trim(),
    model: ANTHROPIC_MODEL,
    backend: 'anthropic',
    usage
  };
}

// Groq spend is capped in LiteLLM (router_settings.provider_budget_config in k8s/litellm.yaml).
// The cap only holds if every Groq call goes through LiteLLM, so the direct Groq path is OFF
// whenever LiteLLM is configured. Set GROQ_DIRECT_FALLBACK=true to allow it again (uncapped).
const GROQ_DIRECT_FALLBACK = process.env.GROQ_DIRECT_FALLBACK === 'true';

// True when callGroq refused because of the daily budget or because LiteLLM was unreachable.
// Callers answer from the free tiers (local model first) instead of failing the request.
function isGroqCapError(err) {
  return err?.code === 'GROQ_BUDGET_EXCEEDED' || err?.code === 'GROQ_PROXY_ERROR';
}

function isBudgetError(err) {
  const status = err?.status ?? err?.response?.status;
  const text = `${err?.message || ''} ${JSON.stringify(err?.error || '')}`;
  return /budget/i.test(text) && (status === 429 || status === 400 || /crossed budget|exceeded budget/i.test(text));
}

/**
 * Call Groq API backend (OpenAI-compatible, paid; daily budget enforced by LiteLLM)
 * Used for code-talk, educationelly, educationelly-graphql apps
 * Routes through Lens Loop for observability when configured
 */
async function callGroq(messages, options = {}) {
  const { maxTokens: requestedMaxTokens = 2048, temperature = 0.7, lunaryMetadata } = options;
  // gpt-oss models spend completion tokens on reasoning first: with the small
  // budgets used for tags (50) they return an EMPTY answer (finish=length).
  // Keep reasoning short and give them a floor of 512 tokens.
  const isReasoningModel = /gpt-oss/.test(GROQ_MODEL);
  const maxTokens = isReasoningModel ? Math.max(requestedMaxTokens, 512) : requestedMaxTokens;
  const reasoningParams = isReasoningModel ? { reasoning_effort: process.env.GROQ_REASONING_EFFORT || 'low' } : {};

  if (!groqClient) {
    throw new Error('Groq client not initialized - missing GROQ_API_KEY');
  }

  console.log(`[Groq] Calling ${GROQ_MODEL} with ${messages.length} messages`);

  const startTime = Date.now();

  // Try Lens Loop → LiteLLM for observability if configured
  if (groqClientWithLensLoop) {
    try {
      console.log(`[Groq] Using Lens Loop → LiteLLM for observability`);
      const response = await groqClientWithLensLoop.chat.completions.create({
        model: 'groq-llama', // LiteLLM model alias for Groq
        messages,
        max_tokens: maxTokens,
        temperature,
        ...reasoningParams,
        // Lunary metadata goes in the params: SDK v6 RequestOptions.body REPLACES the whole body (dropped messages -> LiteLLM 400)
        ...(lunaryMetadata && { metadata: lunaryMetadata })
      });

      const content = response.choices?.[0]?.message?.content || '';
      const usage = response.usage || {};
      const durationMs = Date.now() - startTime;

      console.log(`[Groq] ✓ Response via Lens Loop (${content.length} chars) in ${durationMs}ms - traced in project: ${LENS_LOOP_PROJECT}`);

      return {
        response: content.trim(),
        model: GROQ_MODEL,
        backend: 'groq (traced)',
        usage
      };
    } catch (lensLoopError) {
      console.warn(`[Groq] Lens Loop error: ${lensLoopError.message}, trying LiteLLM direct...`);
    }
  }

  // Try direct LiteLLM for Lunary observability (when Lens Loop unavailable)
  if (groqClientWithLiteLLM) {
    try {
      console.log(`[Groq] Using LiteLLM direct for Lunary observability`);
      const response = await groqClientWithLiteLLM.chat.completions.create({
        model: 'groq-llama', // LiteLLM model alias for Groq
        messages,
        max_tokens: maxTokens,
        temperature,
        ...reasoningParams,
        // Lunary metadata goes in the params: SDK v6 RequestOptions.body REPLACES the whole body (dropped messages -> LiteLLM 400)
        ...(lunaryMetadata && { metadata: lunaryMetadata })
      });

      const content = response.choices?.[0]?.message?.content || '';
      const usage = response.usage || {};
      const durationMs = Date.now() - startTime;

      console.log(`[Groq] ✓ Response via LiteLLM/Lunary (${content.length} chars) in ${durationMs}ms`);

      return {
        response: content.trim(),
        model: GROQ_MODEL,
        backend: 'groq (lunary)',
        usage
      };
    } catch (litellmError) {
      const budgetHit = isBudgetError(litellmError);
      if (budgetHit || !GROQ_DIRECT_FALLBACK) {
        // Never go around LiteLLM here: that is the path the daily budget is enforced on.
        console.warn(`[Groq] ${budgetHit ? 'daily budget reached' : 'LiteLLM error'}: ${String(litellmError.message).slice(0, 200)} (no direct fallback)`);
        const err = new Error(budgetHit ? 'AI provider daily budget reached' : 'AI provider temporarily unavailable');
        err.code = budgetHit ? 'GROQ_BUDGET_EXCEEDED' : 'GROQ_PROXY_ERROR';
        err.status = budgetHit ? 429 : 503;
        throw err;
      }
      console.warn(`[Groq] LiteLLM error: ${litellmError.message}, falling back to direct API (GROQ_DIRECT_FALLBACK=true)`);
    }
  } else if (groqClientWithLensLoop && !GROQ_DIRECT_FALLBACK) {
    const err = new Error('Groq unavailable via LiteLLM (no direct fallback)');
    err.code = 'GROQ_PROXY_ERROR';
    err.status = 503;
    throw err;
  }

  // Direct Groq API: only when LiteLLM is not configured, or explicitly allowed.
  console.log(`[Groq] Using direct Groq API`);

  const response = await groqClient.chat.completions.create({
    model: GROQ_MODEL,
    messages,
    max_tokens: maxTokens,
    temperature,
    ...reasoningParams
  });

  const content = response.choices?.[0]?.message?.content || '';
  const usage = response.usage || {};
  const durationMs = Date.now() - startTime;

  console.log(`[Groq] ✓ Response received (${content.length} chars) in ${durationMs}ms`);

  return {
    response: content.trim(),
    model: GROQ_MODEL,
    backend: 'groq',
    usage
  };
}

/**
 * Instrumented backend call wrapper - tracks metrics
 */
async function instrumentedCall(backendName, callFn, endpoint = 'inference') {
  const end = requestDuration.startTimer({ backend: backendName, endpoint });
  try {
    const result = await callFn();
    // An empty completion is a failure, not a success: let auto mode fall through
    // to the next tier (2026-10-01: RunPod returned '' after 91 s, logged as ✓).
    if (result && typeof result.response === 'string' && !result.response.trim()) {
      throw new Error(`${backendName} returned an empty response`);
    }
    requestCounter.inc({ backend: backendName, endpoint, status: 'success' });
    end();
    return result;
  } catch (error) {
    requestCounter.inc({ backend: backendName, endpoint, status: 'error' });
    end();
    throw error;
  }
}

/**
 * Unified inference function - tiered fallback with Redis caching
 * Priority: OVMS LLM (free, in-cluster) → HuggingFace → Groq → RunPod GPU (paid)
 */
async function inference(prompt, options = {}) {
  const { systemPrompt, maxTokens = 512, temperature = 0.7, forceBackend, skipCache = false } = options;

  const backend = forceBackend || BACKEND_PREFERENCE;

  // Check Redis cache first (skip for temperature > 0.5 since responses should vary)
  if (!skipCache && temperature <= 0.5) {
    const cacheKey = getCacheKey(prompt, { systemPrompt, maxTokens, backend });
    const cached = await getFromCache(cacheKey);
    if (cached) {
      console.log(`[Cache] Using cached response for: ${prompt.substring(0, 40)}...`);
      return { ...cached, fromCache: true };
    }
  }

  // Build messages array (all backends use chat format)
  const messages = [];
  if (systemPrompt) {
    messages.push({ role: 'system', content: systemPrompt });
  }
  messages.push({ role: 'user', content: prompt });

  // Force specific backend
  if (backend === 'huggingface') {
    if (!isHuggingFaceConfigured()) {
      throw new Error('HuggingFace requested but not configured');
    }
    return instrumentedCall('huggingface', () => callHuggingFace(messages, { maxTokens, temperature }));
  }

  if (backend === 'runpod') {
    if (!isRunPodConfigured()) {
      throw new Error('RunPod requested but not configured');
    }
    return instrumentedCall('runpod', () => callRunPod(messages, { maxTokens, temperature }));
  }

  if (backend === 'anthropic' || backend === 'claude') {
    if (!isAnthropicConfigured()) {
      // Anthropic not configured, try Groq as fallback
      if (isGroqConfigured()) {
        console.log('[inference] Anthropic not configured, using Groq fallback');
        return instrumentedCall('groq', () => callGroq(messages, { maxTokens, temperature }));
      }
      throw new Error('Anthropic requested but not configured (Groq fallback also unavailable)');
    }
    // Try Anthropic, fallback to Groq on failure
    try {
      return await instrumentedCall('anthropic', () => callAnthropic(messages, { maxTokens, temperature }));
    } catch (anthropicError) {
      if (isGroqConfigured()) {
        console.warn(`[inference] Anthropic failed: ${anthropicError.message}, falling back to Groq`);
        fallbackCounter.inc({ from_tier: 'anthropic', to_tier: 'groq', reason: 'error' });
        return await instrumentedCall('groq', () => callGroq(messages, { maxTokens, temperature }));
      }
      throw anthropicError;
    }
  }

  // Auto mode: smart tiered fallback with health checks
  // Tier 0: OVMS LLM on the Intel iGPU (in-cluster, free)
  if (isOvmsLlmConfigured()) {
    const ovmsHealthy = await checkBackendHealth('ovmsLlm');
    backendGauge.set({ backend: 'ovms-llm' }, ovmsHealthy ? 1 : 0);
    if (ovmsHealthy) {
      try {
        console.log('[auto] Trying OVMS LLM (Tier 0)...');
        const ovmsResult = await instrumentedCall('ovms-llm', () => callOvmsLlm(messages, { maxTokens, temperature }));
        if (!skipCache && temperature <= 0.5) {
          const cacheKey = getCacheKey(prompt, { systemPrompt, maxTokens, backend });
          await setInCache(cacheKey, ovmsResult);
        }
        return ovmsResult;
      } catch (error) {
        console.warn(`[auto] OVMS LLM failed: ${error.message}`);
        fallbackCounter.inc({ from_tier: 'ovms-llm', to_tier: 'huggingface', reason: 'error' });
        healthCache.ovmsLlm = { status: 'unavailable', lastCheck: Date.now() };
      }
    } else {
      console.log('[auto] OVMS LLM unavailable, skipping Tier 0');
      fallbackCounter.inc({ from_tier: 'ovms-llm', to_tier: 'huggingface', reason: 'unhealthy' });
    }
  }

  // Tier 3: HuggingFace (free cloud inference)
  if (isHuggingFaceConfigured()) {
    const hfHealthy = await checkBackendHealth('huggingface');
    backendGauge.set({ backend: 'huggingface' }, hfHealthy ? 1 : 0);
    if (hfHealthy) {
      try {
        console.log('[auto] Trying HuggingFace (Tier 3)...');
        const hfResult = await instrumentedCall('huggingface', () => callHuggingFace(messages, { maxTokens, temperature }));
        if (!skipCache && temperature <= 0.5) {
          const cacheKey = getCacheKey(prompt, { systemPrompt, maxTokens, backend });
          await setInCache(cacheKey, hfResult);
        }
        return hfResult;
      } catch (error) {
        console.warn(`[auto] HuggingFace failed: ${error.message}`);
        fallbackCounter.inc({ from_tier: 'huggingface', to_tier: 'runpod', reason: 'error' });
        healthCache.huggingface = { status: 'unavailable', lastCheck: Date.now() };
      }
    } else {
      console.log('[auto] HuggingFace unavailable, skipping Tier 3');
      fallbackCounter.inc({ from_tier: 'huggingface', to_tier: 'runpod', reason: 'unhealthy' });
    }
  }

  // Tier 3b: Groq (fast hosted API, already used for chat) before paid RunPod
  if (isGroqConfigured()) {
    try {
      console.log('[auto] Trying Groq (Tier 3b)...');
      const groqResult = await instrumentedCall('groq', () => callGroq(messages, { maxTokens, temperature }));
      if (!skipCache && temperature <= 0.5) {
        const cacheKey = getCacheKey(prompt, { systemPrompt, maxTokens, backend });
        await setInCache(cacheKey, groqResult);
      }
      return groqResult;
    } catch (error) {
      console.warn(`[auto] Groq failed: ${error.message}`);
      fallbackCounter.inc({ from_tier: 'groq', to_tier: 'runpod', reason: 'error' });
    }
  }

  // Tier 4: RunPod GPU (paid cloud fallback)
  if (isRunPodConfigured()) {
    try {
      console.log('[auto] Trying RunPod GPU (Tier 4)...');
      const runpodResult = await instrumentedCall('runpod', () => callRunPod(messages, { maxTokens, temperature }));
      if (!skipCache && temperature <= 0.5) {
        const cacheKey = getCacheKey(prompt, { systemPrompt, maxTokens, backend });
        await setInCache(cacheKey, runpodResult);
      }
      return runpodResult;
    } catch (error) {
      console.warn(`[auto] RunPod failed: ${error.message}`);
      fallbackCounter.inc({ from_tier: 'runpod', to_tier: 'none', reason: 'error' });
    }
  }

  // All backends failed
  throw new Error('All inference backends failed');
}

app.use(cors());
app.use(express.json({ limit: '200kb' }));
// Size caps on every AI request (output tokens, message count, input length).
app.use(capAiRequests);

/**
 * Client authentication for PUBLIC requests.
 *
 * The gateway is published at https://ai-gateway.el-jefe.me (Cloudflare tunnel, and a Traefik
 * ingress on the edge VPS). Most callers are in-cluster services that hit the Service directly
 * and are already fenced by NetworkPolicies; only a few callers (Firebase Cloud Functions,
 * backfill/indexing scripts, the blackbox probe) come in from the internet.
 *
 * Public traffic is separated by LISTENER, not by headers (headers can be forged or stripped):
 * the app also listens on PUBLIC_PORT, and the Service the tunnel and ingress use
 * (shared-ai-gateway-service) targets that port. Every request that arrives on PUBLIC_PORT needs a
 * key; requests on PORT (the in-cluster Service shared-ai-gateway) are unchanged.
 *
 * GATEWAY_AUTH_MODE: off | report | enforce   (default off)
 *   report  - log would-be rejections, let everything through (rollout verification)
 *   enforce - reject public-port requests without a valid key with 401
 * GATEWAY_CLIENT_KEYS: comma-separated name:key pairs, e.g. "firebook:abc,scripts:def"
 * Keys are accepted as `X-API-Key: <key>` or `Authorization: Bearer <key>`.
 * /livez stays open so external uptime probes keep working.
 */
const GATEWAY_AUTH_MODE = (process.env.GATEWAY_AUTH_MODE || 'off').toLowerCase();
const GATEWAY_CLIENT_KEYS = (process.env.GATEWAY_CLIENT_KEYS || '')
  .split(',')
  .map((pair) => pair.trim())
  .filter(Boolean)
  .map((pair) => {
    const idx = pair.indexOf(':');
    return idx > 0
      ? { name: pair.slice(0, idx), key: Buffer.from(pair.slice(idx + 1)) }
      : { name: 'unnamed', key: Buffer.from(pair) };
  })
  .filter((c) => c.key.length >= 24);
const PUBLIC_AUTH_EXEMPT_PATHS = new Set(['/livez']);
const PUBLIC_PORT = parseInt(process.env.PUBLIC_PORT || '8003', 10);

const authDecisions = new promClient.Counter({
  name: 'ai_gateway_public_auth_total',
  help: 'Public (proxied) requests by auth outcome',
  labelNames: ['outcome', 'client'],
});

function matchClientKey(presented) {
  if (!presented) return null;
  const candidate = Buffer.from(presented);
  for (const client of GATEWAY_CLIENT_KEYS) {
    if (client.key.length === candidate.length && timingSafeEqual(client.key, candidate)) {
      return client.name;
    }
  }
  return null;
}

app.use((req, res, next) => {
  if (GATEWAY_AUTH_MODE === 'off') return next();
  const onPublicPort = req.socket.localPort === PUBLIC_PORT;
  if (!onPublicPort || PUBLIC_AUTH_EXEMPT_PATHS.has(req.path)) return next();

  const bearer = (req.headers.authorization || '').match(/^Bearer\s+(.+)$/i);
  const presented = req.headers['x-api-key'] || (bearer && bearer[1]);
  const client = matchClientKey(presented);
  if (client) {
    authDecisions.inc({ outcome: 'accepted', client });
    req.gatewayClient = client;
    return next();
  }

  const source = req.headers['cf-connecting-ip'] || req.headers['x-real-ip'] || req.headers['x-forwarded-for'] || req.ip;
  authDecisions.inc({ outcome: GATEWAY_AUTH_MODE === 'enforce' ? 'rejected' : 'would_reject', client: 'none' });
  console.warn(`[auth] ${GATEWAY_AUTH_MODE === 'enforce' ? 'REJECT' : 'would reject'} ${req.method} ${req.path} from ${source} (${presented ? 'bad key' : 'no key'})`);
  if (GATEWAY_AUTH_MODE === 'enforce') {
    return res.status(401).json({ error: 'API key required for public access' });
  }
  return next();
});

// System prompts for different applications
const SYSTEM_PROMPTS = {
  bookmarks: `You are an AI that generates relevant tags for web bookmarks.
Given a bookmark's title, URL, and description, generate 3-5 concise, lowercase tags.
Output only a JSON array of tags, nothing else. Example: ["javascript", "tutorial", "web-development"]`,

  education: `You are an educational AI assistant that helps create learning content.
Generate clear, concise, and educational responses suitable for students.`,

  code: `You are a code analysis AI that helps developers understand code.
Provide clear technical explanations and insights about code.`,

  flashcard: `You are an AI that generates educational flashcards.
Create question-answer pairs that help students learn effectively.`,

  quiz: `You are an educational quiz generator.
Create clear, fair quiz questions with correct answers.`,

  general: `You are a helpful AI assistant.`,

  // Conversational help for education apps
  educationChat: `You are an educational assistant helping teachers and students with ELL (English Language Learner) education.
You provide helpful, encouraging responses tailored to the user's context.
For teachers: Help with understanding proficiency levels, creating learning materials, and supporting diverse learners.
For students: Provide patient explanations, encourage questions, and adapt to their language level.
Keep responses concise but thorough. Use simple language when appropriate.`,

  // Bookmark description generation
  describe: `You are a helpful assistant that generates concise, informative descriptions for web bookmarks.
Given a URL and title, generate a 1-2 sentence description that captures what the resource is about.
Focus on being accurate and useful. If you're unsure, describe what you can infer from the title and URL.
Output only the description, nothing else.`
};

/**
 * Prometheus metrics endpoint
 */
app.get('/metrics', async (req, res) => {
  res.set('Content-Type', promClient.register.contentType);
  res.end(await promClient.register.metrics());
});

/**
 * Lightweight liveness probe - confirms the process is responsive.
 * Unlike /health, this does NOT call external backends, so it always
 * returns quickly regardless of downstream latency.
 */
app.get('/livez', (req, res) => {
  res.json({ status: 'ok' });
});

/**
 * Health check endpoint - shows 3-tier backend status
 */
app.get('/health', async (req, res) => {
  // Get Redis cache status
  let cacheStatus = { enabled: CACHE_ENABLED, status: 'disabled' };
  if (redis && CACHE_ENABLED) {
    try {
      await redis.ping();
      cacheStatus = { enabled: true, status: 'connected', ttl: CACHE_TTL };
    } catch (err) {
      cacheStatus = { enabled: true, status: 'disconnected', error: err.message };
    }
  }

  const health = {
    status: 'ok',
    gateway: 'healthy',
    preference: BACKEND_PREFERENCE,
    cache: cacheStatus,
    kafka: {
      enabled: process.env.KAFKA_ENABLED !== 'false',
      connected: isKafkaConnected(),
    },
    observability: {
      lensLoop: {
        enabled: isLensLoopConfigured(),
        proxy: LENS_LOOP_PROXY || 'not configured',
        project: LENS_LOOP_PROJECT,
        description: 'LLM request tracing and analytics'
      }
    },
    backends: {
      // Tier 0: OVMS LLM on the Intel iGPU (in-cluster, free) - first in auto routing
      ovmsLlm: {
        tier: 0,
        configured: isOvmsLlmConfigured(),
        model: isOvmsLlmConfigured() ? OVMS_LLM_MODEL : null,
        url: OVMS_LLM_URL || 'not configured',
        status: isOvmsLlmConfigured() ? 'checking...' : 'not_configured',
        description: 'OVMS LLM on the Intel iGPU (in-cluster, free)'
      },
      // Tier 3: HuggingFace Inference API
      huggingface: {
        tier: 3,
        configured: isHuggingFaceConfigured(),
        model: isHuggingFaceConfigured() ? HUGGINGFACE_MODEL : null,
        status: isHuggingFaceConfigured() ? 'checking...' : 'not_configured',
        description: 'HuggingFace Inference API (fast, reliable)'
      },
      // Tier 4: RunPod GPU
      runpod: {
        tier: 4,
        configured: isRunPodConfigured(),
        model: isRunPodConfigured() ? RUNPOD_MODEL : null,
        status: isRunPodConfigured() ? 'checking...' : 'not_configured',
        description: 'RTX 4090 via RunPod Serverless (paid fallback)'
      },
      // External: Groq (free tier for education apps)
      groq: {
        tier: 'external',
        configured: isGroqConfigured(),
        model: isGroqConfigured() ? GROQ_MODEL : null,
        apps: GROQ_APPS,
        status: isGroqConfigured() ? 'checking...' : 'not_configured',
        description: 'Groq Cloud - free tier for code-talk, educationelly, bookmarks apps'
      }
    }
  };

  // Check Tier 0: OVMS LLM (same endpoint the router's health check uses)
  if (isOvmsLlmConfigured()) {
    try {
      const response = await fetch(`${OVMS_LLM_URL}/models`, {
        method: 'GET',
        signal: AbortSignal.timeout(5000)
      });
      health.backends.ovmsLlm.status = response.ok ? 'healthy' : 'unhealthy';
    } catch (error) {
      health.backends.ovmsLlm.status = 'unavailable';
      health.backends.ovmsLlm.error = error.message;
    }
  }


  // Check Tier 3: HuggingFace health
  if (isHuggingFaceConfigured()) {
    try {
      const response = await fetch(`${HF_BASE_URL}/models`, {
        method: 'GET',
        headers: { 'Authorization': `Bearer ${HUGGINGFACE_API_KEY}` },
        signal: AbortSignal.timeout(5000)
      });
      health.backends.huggingface.status = response.ok ? 'healthy' : 'unhealthy';
    } catch (error) {
      health.backends.huggingface.status = 'unavailable';
    }
  }

  // Check Tier 4: RunPod health
  if (isRunPodConfigured()) {
    try {
      const response = await fetch(`${RUNPOD_BASE_URL}/health`, {
        headers: { 'Authorization': `Bearer ${RUNPOD_API_KEY}` },
        signal: AbortSignal.timeout(5000)
      });
      if (response.ok) {
        const data = await response.json();
        health.backends.runpod.status = 'healthy';
        health.backends.runpod.workers = data.workers;
      } else {
        health.backends.runpod.status = 'unhealthy';
      }
    } catch (error) {
      health.backends.runpod.status = 'unavailable';
    }
  }

  // Check Groq health (external API)
  if (isGroqConfigured()) {
    try {
      // Groq uses OpenAI-compatible API - check models endpoint
      const response = await fetch(`${GROQ_API_URL}/models`, {
        method: 'GET',
        headers: { 'Authorization': `Bearer ${GROQ_API_KEY}` },
        signal: AbortSignal.timeout(5000)
      });
      health.backends.groq.status = response.ok ? 'healthy' : 'unhealthy';
    } catch (error) {
      health.backends.groq.status = 'unavailable';
      health.backends.groq.error = error.message;
    }
  }

  // Add embedding backends to health check
  // Tier 1: EMBEDDING_PRIMARY_URL, Tier 2: EMBEDDING_FALLBACK_URL (labels follow EMBEDDING_API)
  health.embedding = {
    localGpu: {
      tier: 1,
      configured: isEmbeddingPrimaryConfigured(),
      model: EMBEDDING_MODEL,
      url: EMBEDDING_PRIMARY_URL || 'not configured',
      status: 'checking...',
      description: `${EMBEDDING_PRIMARY_LABEL} (primary)`
    },
    vpsCpu: {
      tier: 2,
      model: EMBEDDING_MODEL,
      url: EMBEDDING_FALLBACK_URL,
      status: 'checking...',
      description: `${EMBEDDING_FALLBACK_LABEL} (fallback)`
    }
  };

  // Check Tier 1 embedding: primary
  if (isEmbeddingPrimaryConfigured()) {
    try {
      const response = await fetch(`${EMBEDDING_PRIMARY_URL}/v2/health/ready`, {
        method: 'GET',
        signal: AbortSignal.timeout(5000)
      });
      health.embedding.localGpu.status = response.ok ? 'healthy' : 'unhealthy';
    } catch (error) {
      health.embedding.localGpu.status = 'offline';
      health.embedding.localGpu.note = 'primary embedding backend unreachable';
    }
  } else {
    health.embedding.localGpu.status = 'not_configured';
  }

  // Check Tier 2 embedding: fallback
  try {
    const response = await fetch(`${EMBEDDING_FALLBACK_URL}/v2/health/ready`, {
      method: 'GET',
      signal: AbortSignal.timeout(5000)
    });
    health.embedding.vpsCpu.status = response.ok ? 'healthy' : 'unhealthy';
  } catch (error) {
    health.embedding.vpsCpu.status = 'unavailable';
    health.embedding.vpsCpu.error = error.message;
  }

  // Determine active embedding backend (Tier 1: primary, Tier 2: fallback)
  if (health.embedding.localGpu.status === 'healthy') {
    health.activeEmbeddingBackend = 'localGpu';
    health.activeEmbeddingDescription = `Using ${EMBEDDING_PRIMARY_LABEL} (Tier 1)`;
  } else if (health.embedding.vpsCpu.status === 'healthy') {
    health.activeEmbeddingBackend = 'vpsCpu';
    health.activeEmbeddingDescription = `Using ${EMBEDDING_FALLBACK_LABEL} (Tier 2 fallback)`;
  } else {
    health.activeEmbeddingBackend = 'none';
    health.activeEmbeddingDescription = 'No embedding backends available!';
  }

  // Add Anthropic (Claude) status to health check
  health.anthropic = {
    configured: isAnthropicConfigured(),
    model: isAnthropicConfigured() ? ANTHROPIC_MODEL : null,
    status: isAnthropicConfigured() ? 'ready' : 'not_configured',
    description: 'Claude API for complex reasoning (K8s analysis, debugging)'
  };

  // Determine active backend - same order as auto routing in generate/chat:
  // OVMS LLM (0) → HuggingFace (3) → Groq (3b) → RunPod (4)
  const tierOrder = [
    ['ovmsLlm', 'Using OVMS LLM on the Intel iGPU (Tier 0, free)'],
    ['huggingface', 'Using HuggingFace Router (Tier 3, free cloud)'],
    ['groq', 'Using Groq Cloud (Tier 3b, free tier)'],
    ['runpod', 'Using RunPod RTX 4090 (Tier 4, paid)'],
  ];
  const active = tierOrder.find(([name]) => health.backends[name]?.status === 'healthy');
  health.activeBackend = active ? active[0] : 'none';
  health.activeDescription = active ? active[1] : 'No backends available!';

  // Overall status is anchored on the in-cluster OVMS LLM:
  // ok = OVMS serving; degraded = traffic falling back to remote/paid tiers; critical = nothing up
  if (health.backends.ovmsLlm.status === 'healthy') {
    health.status = 'ok';
  } else {
    health.status = active ? 'degraded' : 'critical';
  }

  res.json(health);
});

/**
 * POST /api/ai/generate
 * General-purpose text generation
 *
 * Body:
 * {
 *   "prompt": "Your prompt here",
 *   "app": "bookmarks|education|code|flashcard|quiz|general",
 *   "maxTokens": 512,
 *   "temperature": 0.7,
 *   "backend": "auto|local|runpod" (optional)
 * }
 */
app.post('/api/ai/generate', async (req, res) => {
  const startTime = Date.now();
  try {
    const {
      prompt,
      app = 'general',
      maxTokens = 512,
      temperature = 0.7,
      systemPrompt,
      backend
    } = req.body;

    if (!prompt) {
      return res.status(400).json({ error: 'Prompt is required' });
    }

    const system = systemPrompt || SYSTEM_PROMPTS[app] || SYSTEM_PROMPTS.general;

    console.log(`[${app}] Generating: ${prompt.substring(0, 60)}...`);

    // Semantic cache: skipped when the caller forces a backend or sends cache:false.
    let semantic = null;
    const generatePrincipal = semanticCache && !backend && req.body.cache !== false
      ? semanticPrincipal(req, app, null) : null;
    if (generatePrincipal) {
      const scope = scopeTag({ endpoint: 'generate', app, principal: generatePrincipal, system, settings: { maxTokens, temperature } });
      const { hit, vector } = await semanticCache.lookup({ question: prompt, scope, endpoint: 'generate' });
      if (hit) {
        console.log(`[${app}] ✓ Semantic cache hit (similarity ${hit.similarity.toFixed(3)}, reranker ${hit.rerankScore.toFixed(3)})`);
        emitAIEvent('generate', app, { model: hit.model, backend: 'semantic-cache', fromCache: true }, startTime);
        return res.json({ success: true, app, response: hit.response, model: hit.model, backend: 'semantic-cache', cached: 'semantic' });
      }
      semantic = { scope, vector };
    }

    let result;

    // Route to Groq for specific apps (free tier)
    if (shouldUseGroq(app) && !backend) {
      console.log(`[${app}] Routing to Groq backend`);
      const messages = [];
      if (system) {
        messages.push({ role: 'system', content: system });
      }
      messages.push({ role: 'user', content: prompt });
      try {
        result = await instrumentedCall('groq', () => callGroq(messages, { maxTokens, temperature }));
      } catch (groqError) {
        if (!isGroqCapError(groqError)) throw groqError;
        console.log(`[${app}] Groq not available (${groqError.code}), using the standard inference chain`);
        fallbackCounter.inc({ from_tier: 'groq', to_tier: 'ovms-llm', reason: groqError.code === 'GROQ_BUDGET_EXCEEDED' ? 'budget' : 'proxy_error' });
        result = await inference(prompt, { systemPrompt: system, maxTokens, temperature });
      }
    } else {
      result = await inference(prompt, {
        systemPrompt: system,
        maxTokens,
        temperature,
        forceBackend: backend
      });
    }

    console.log(`[${app}] ✓ Generation complete via ${result.backend} (${result.response.length} chars)`);
    emitAIEvent('generate', app, result, startTime);
    if (semantic) semanticCache.store({ question: prompt, ...semantic, endpoint: 'generate', app, answer: result });

    res.json({
      success: true,
      app,
      response: result.response,
      model: result.model,
      backend: result.backend,
      usage: result.usage
    });

  } catch (error) {
    console.error('Generate error:', error.message);
    emitAIError('generate', req.body?.app, error, startTime);
    res.status(500).json({
      error: 'Generation failed',
      message: error.message
    });
  }
});

// ---------------------------------------------------------------------------
// Bookmark tagging helpers (2026-10-06)
//
// Before: the tag route handed title+URL (+ an often empty description) to
// inference(), which in 'auto' mode always lands on Tier 0 -- the 1.5B
// qwen2.5 int4 model on the iGPU. With a thin title that model guessed
// ("k8studio" -> wordpress, theme, hosting) and the answer was then cached for
// an hour here and forever in the bookmarks app. Groq (120B, allow-listed for
// 'bookmarks') was never reached because the route did not pass the app name.
//
// Now (user decision: local model FIRST, Groq as the FALLBACK):
//   1. enrich thin bookmarks with the page's <title> / meta description (https
//      only, 4 s, 256 KB, private/cluster hosts refused, redirects re-checked);
//   2. ask the iGPU model with a stricter prompt;
//   3. if that fails or the tags are not grounded in the bookmark, escalate to
//      Groq; 4. keyword extraction remains the last resort.
// ---------------------------------------------------------------------------
const TAG_SYSTEM_PROMPT = `You tag web bookmarks for a personal bookmark manager.
Return 6-8 tags as a JSON array of lowercase strings.
Rules:
- a tag is one or two words joined by a hyphen, e.g. "kubernetes", "git-worktree"; never underscores or spaces
- cover, in this order: the product or project name, the technology or language, the topic, what it is used for, the content type (docs, tutorial, article, tool, video, reference)
- every tag must say something different; no near-duplicates such as "docs" and "documentation"
- use only the title, URL and description you are given; never invent what the page is about
- do not output generic tags such as website, web, online, page, link, internet, software, technology
Output only the JSON array.`;

// Every AI answer carries at least TAG_MIN tags (user decision 2026-11-20) and
// at most TAG_MAX. The prompt asks for 6-8 so that TAG_MIN still survive
// normalization.
const TAG_MIN = 5;
const TAG_MAX = 8;

const TAG_STOPLIST = new Set([
  'website', 'websites', 'web', 'site', 'online', 'page', 'pages', 'link', 'links', 'internet',
  'software', 'technology', 'tech', 'computer', 'computers', 'general', 'misc', 'other',
  'resource', 'resources', 'info', 'information', 'stuff', 'homepage', 'home', 'www', 'com', 'org', 'io'
]);

function normalizeTags(raw) {
  const out = [];
  for (let t of raw || []) {
    t = String(t).toLowerCase().trim()
      .replace(/[_\s]+/g, '-')
      .replace(/[^a-z0-9.+#-]/g, '')
      .replace(/-{2,}/g, '-')
      .replace(/^-+|-+$/g, '');
    if (t.length < 2 || t.length > 30 || TAG_STOPLIST.has(t)) continue;
    if (!out.includes(t)) out.push(t);
    if (out.length === TAG_MAX) break;
  }
  return out;
}

// Join tag lists in priority order, without duplicates, up to TAG_MAX.
function mergeTags(...lists) {
  const out = [];
  for (const t of lists.flat()) {
    if (!out.includes(t)) out.push(t);
    if (out.length === TAG_MAX) break;
  }
  return out;
}

// When the models return fewer than TAG_MIN tags, fill the gap with words
// taken from the bookmark itself. A word already present as part of a tag
// ("kubernetes" beside "kubernetes-docs"), or differing from one only by an
// ending ("container" beside "containers"), is skipped.
function topUpTags(tags, ctx) {
  const out = [...tags];
  const parts = new Set(out.flatMap(t => [t, ...t.split(/[-.]/)]));
  const title = [ctx.title, ctx.pageTitle].filter(Boolean).join(' ');
  for (const word of normalizeTags(extractKeywordTags(title, ctx.url, ctx.description))) {
    if (out.length >= TAG_MIN) break;
    if ([...parts].some(p => p.startsWith(word) || word.startsWith(p))) continue;
    out.push(word);
    parts.add(word);
  }
  return out;
}

function tagTokens(text) {
  return new Set(((text || '').toLowerCase().match(/[a-z0-9]{3,}/g)) || []);
}

// A small model's answer counts as poor when fewer than two tags survive
// normalization or none of them shares a token with the bookmark itself.
function tagsLookPoor(tags, ctx) {
  if (tags.length < 2) return true;
  const ground = tagTokens([ctx.title, ctx.pageTitle, ctx.siteName, ctx.url, ctx.description].join(' '));
  return !tags.some(t => t.split(/[-.]/).some(part => part.length >= 3 && ground.has(part)));
}

// Anything that is not plain public unicast: RFC1918, loopback, link-local,
// CGNAT, multicast, reserved/benchmark/documentation ranges, and their IPv6
// counterparts (incl. v4-mapped and NAT64 forms).
function isPrivateIp(ip) {
  if (net.isIPv4(ip)) {
    const [a, b, c] = ip.split('.').map(Number);
    return a === 0 || a === 10 || a === 127 || a >= 224
      || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168)
      || (a === 100 && b >= 64 && b <= 127) || (a === 192 && b === 0 && (c === 0 || c === 2))
      || (a === 198 && (b === 18 || b === 19)) || (a === 198 && b === 51 && c === 100) || (a === 203 && b === 0 && c === 113);
  }
  const v6 = ip.toLowerCase();
  if (v6.startsWith('::ffff:')) return isPrivateIp(v6.slice(7));
  if (v6.startsWith('64:ff9b:')) return true;
  return v6 === '::1' || v6 === '::' || v6.startsWith('fc') || v6.startsWith('fd')
    || v6.startsWith('fe8') || v6.startsWith('fe9') || v6.startsWith('fea') || v6.startsWith('feb')
    || v6.startsWith('fec') || v6.startsWith('fed') || v6.startsWith('fee') || v6.startsWith('fef') || v6.startsWith('ff');
}

// Resolve once, validate every address, and return the one address the fetch
// MUST connect to -- the socket is pinned to it (see pinnedAgent), so a DNS
// answer that changes between check and connect (rebinding) cannot redirect
// the request to an internal host.
async function resolveFetchable(hostname) {
  const h = hostname.toLowerCase();
  if (h === 'localhost' || /\.(local|svc|cluster\.local|home\.arpa|internal|lan)$/.test(h) || !h.includes('.')) return null;
  if (net.isIP(h)) return isPrivateIp(h) ? null : { address: h, family: net.isIPv6(h) ? 6 : 4 };
  try {
    const addrs = await dns.lookup(h, { all: true });
    if (addrs.length === 0 || addrs.some(a => isPrivateIp(a.address))) return null;
    return addrs[0];
  } catch {
    return null;
  }
}

function pinnedAgent(target) {
  return new https.Agent({
    keepAlive: false,
    lookup: (_host, opts, cb) => (opts && opts.all
      ? cb(null, [{ address: target.address, family: target.family }])
      : cb(null, target.address, target.family))
  });
}

// Per-tag parsing with bounded character classes only (no nested quantifiers),
// so hostile HTML cannot make the extraction backtrack.
function extractPageMeta(html) {
  const clean = (s) => decodeEntities(s).replace(/\s+/g, ' ').trim();
  const meta = { title: '', description: '', siteName: '' };
  const t = html.match(/<title[^>]{0,200}>([^<]{1,300})<\/title>/i);
  if (t) meta.title = clean(t[1]).slice(0, 200);
  const tagRe = /<meta\s[^>]{0,1000}>/gi;
  let m;
  while ((m = tagRe.exec(html)) !== null && !(meta.description && meta.siteName)) {
    const tag = m[0];
    const key = (tag.match(/\b(?:name|property)\s{0,5}=\s{0,5}["']([^"']{1,60})["']/i) || [])[1];
    const content = (tag.match(/\bcontent\s{0,5}=\s{0,5}["']([^"']{0,600})["']/i) || [])[1];
    if (!key || !content) continue;
    const k = key.toLowerCase();
    if (!meta.description && (k === 'description' || k === 'og:description' || k === 'twitter:description')) meta.description = clean(content).slice(0, 400);
    if (!meta.siteName && k === 'og:site_name') meta.siteName = clean(content).slice(0, 100);
  }
  return meta;
}

function decodeEntities(s) {
  return s.replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'").replace(/&nbsp;/g, ' ').replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)));
}

// Fetch <title> + meta description of a bookmark page. https only (the
// gateway's egress policy allows 443 everywhere, nothing on 80), 4 s budget,
// first 256 KB, redirects followed by hand so every hop is re-validated.
async function fetchPageMetadata(rawUrl) {
  let u;
  try { u = new URL(rawUrl); } catch { return null; }
  if (u.protocol === 'http:') u.protocol = 'https:';
  if (u.protocol !== 'https:') return null;
  const cacheKey = `pagemeta:v1:${u.href}`;
  const cached = await getFromCache(cacheKey);
  if (cached) return cached;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 4000);
  try {
    let res = null;
    for (let hop = 0; hop < 4; hop++) {
      const target = await resolveFetchable(u.hostname);
      if (!target) return null;
      res = await fetch(u.href, {
        signal: controller.signal,
        redirect: 'manual',
        agent: pinnedAgent(target),
        headers: { 'User-Agent': 'Mozilla/5.0 (compatible; shared-ai-gateway/1.0; +https://el-jefe.me)', Accept: 'text/html' }
      });
      if (res.status >= 300 && res.status < 400 && res.headers.get('location')) {
        u = new URL(res.headers.get('location'), u.href);
        if (u.protocol !== 'https:') return null;
        continue;
      }
      break;
    }
    if (!res || !res.ok || !(res.headers.get('content-type') || '').includes('text/html')) return null;

    const chunks = [];
    let received = 0;
    for await (const chunk of res.body) {
      chunks.push(chunk);
      received += chunk.length;
      if (received >= 262144) { res.body.destroy?.(); break; }
    }
    const meta = extractPageMeta(Buffer.concat(chunks).toString('utf8'));
    if (!meta.title && !meta.description) return null;
    await setInCache(cacheKey, meta, 86400);
    return meta;
  } catch (err) {
    console.log(`[bookmarks] page metadata unavailable for ${u.hostname}: ${err.message}`);
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function buildTagPrompt(ctx) {
  const lines = [`Title: ${ctx.title}`];
  if (ctx.pageTitle && ctx.pageTitle.toLowerCase() !== ctx.title.toLowerCase()) lines.push(`Page title: ${ctx.pageTitle}`);
  lines.push(`URL: ${ctx.url}`);
  if (ctx.siteName) lines.push(`Site: ${ctx.siteName}`);
  if (ctx.description) lines.push(`Description: ${ctx.description}`);
  return `Bookmark:\n${lines.join('\n')}\n\nJSON array of 6-8 tags:`;
}

/**
 * POST /api/ai/tags
 * Generate tags for bookmarks (hybrid approach: keyword extraction + optional AI)
 *
 * Body:
 * {
 *   "title": "Page title",
 *   "url": "https://example.com",
 *   "description": "Optional description",
 *   "useAI": false  // Optional: set to true for AI enhancement (slower)
 * }
 */
app.post('/api/ai/tags', async (req, res) => {
  const startTime = Date.now();
  try {
    const { title, url, description = '', useAI = false } = req.body;

    if (!title || !url) {
      return res.status(400).json({ error: 'Title and URL are required' });
    }

    // Fast keyword extraction (instant response)
    if (!useAI) {
      const tags = extractKeywordTags(title, url, description);
      console.log(`[bookmarks] ✓ Extracted ${tags.length} keyword tags:`, tags);

      return res.json({
        success: true,
        tags,
        title,
        url,
        method: 'keyword-extraction',
        speed: 'instant'
      });
    }

    // AI-enhanced generation (slower, optional)
    console.log(`[bookmarks] Using AI to generate tags for: ${title.substring(0, 50)}...`);

    try {
      // Thin bookmarks (no/short description) get the page's own title and
      // meta description so the model has something real to work from.
      const ctx = { title, url, description: description || '' };
      let enriched = false;
      if (ctx.description.length < 40) {
        const meta = await fetchPageMetadata(url);
        if (meta) {
          enriched = true;
          ctx.pageTitle = meta.title;
          ctx.siteName = meta.siteName;
          ctx.description = [ctx.description, meta.description].filter(Boolean).join(' ');
        }
      }
      const prompt = buildTagPrompt(ctx);
      const messages = [{ role: 'system', content: TAG_SYSTEM_PROMPT }, { role: 'user', content: prompt }];
      // Eight two-word tags as JSON need about 70 tokens; 60 cut the list short.
      const llmOpts = { maxTokens: 120, temperature: 0.2 };

      const cacheKey = getCacheKey(prompt, { task: 'tags', v: 3 });
      const cached = await getFromCache(cacheKey);
      if (cached) {
        console.log(`[bookmarks] ✓ cached tags (${cached.backend}):`, cached.tags);
        return res.json({ ...cached, title, url, fromCache: true });
      }

      let result = null;
      let tags = [];
      // Local tags good enough to keep beside Groq's if Groq is also short.
      let keepLocal = [];
      let escalateReason = null;

      // 1) Local iGPU model first.
      if (isOvmsLlmConfigured() && await checkBackendHealth('ovmsLlm')) {
        try {
          result = await instrumentedCall('ovms-llm', () => callOvmsLlm(messages, llmOpts));
          tags = normalizeTags(parseTags(result.response, title));
          if (tagsLookPoor(tags, ctx)) {
            escalateReason = 'poor-tags';
            console.log(`[bookmarks] OVMS tags not grounded in the bookmark, escalating:`, tags);
          } else if (tags.length < TAG_MIN) {
            escalateReason = 'too-few-tags';
            keepLocal = tags;
            console.log(`[bookmarks] OVMS returned ${tags.length} tags, fewer than ${TAG_MIN}, escalating:`, tags);
          }
        } catch (ovmsError) {
          escalateReason = 'error';
          console.log(`[bookmarks] OVMS tag generation failed: ${ovmsError.message}`);
        }
      } else {
        escalateReason = 'unavailable';
      }

      // 2) Groq is the fallback (user decision 2026-10-06), never the first choice.
      if (escalateReason && isGroqConfigured()) {
        fallbackCounter.inc({ from_tier: 'ovms-llm', to_tier: 'groq', reason: escalateReason });
        try {
          const groqResult = await instrumentedCall('groq', () => callGroq(messages, llmOpts));
          const groqTags = normalizeTags(parseTags(groqResult.response, title));
          if (groqTags.length >= 2) {
            result = groqResult;
            tags = mergeTags(groqTags, keepLocal);
          }
        } catch (groqError) {
          console.log(`[bookmarks] Groq fallback failed: ${groqError.message}`);
        }
      }

      if (!result || tags.length < 2) {
        throw new Error(`no usable AI tags (${escalateReason || 'empty'})`);
      }

      // 3) Still short of TAG_MIN: fill up from the bookmark's own words.
      let toppedUp = 0;
      if (tags.length < TAG_MIN) {
        const fromModels = tags.length;
        tags = topUpTags(tags, ctx);
        toppedUp = tags.length - fromModels;
      }

      console.log(`[bookmarks] ✓ AI generated ${tags.length} tags via ${result.backend}${escalateReason ? ` (fallback: ${escalateReason})` : ''}:`, tags);
      emitAIEvent('tags', 'bookmarks', result, startTime);

      const payload = {
        success: true,
        tags,
        method: 'ai-generation',
        backend: result.backend,
        model: result.model,
        enriched,
        fallback: escalateReason || undefined,
        toppedUp: toppedUp || undefined
      };
      await setInCache(cacheKey, payload);
      return res.json({ ...payload, title, url });
    } catch (aiError) {
      // Fallback to keyword extraction on AI failure
      const tags = extractKeywordTags(title, url, description);
      console.log(`[bookmarks] AI failed, using keyword fallback:`, tags);

      return res.json({
        success: true,
        tags,
        title,
        url,
        method: 'keyword-extraction-fallback',
        warning: aiError.message
      });
    }
  } catch (error) {
    console.error('Tag generation error:', error.message);

    // Fallback to keyword extraction on error
    try {
      const tags = extractKeywordTags(req.body.title, req.body.url, req.body.description || '');
      return res.json({
        success: true,
        tags,
        method: 'keyword-extraction-fallback',
        warning: error.message
      });
    } catch (fallbackError) {
      return res.status(500).json({
        error: 'Tag generation failed',
        message: error.message
      });
    }
  }
});

/**
 * POST /api/ai/explain-code
 * Explain code snippet
 *
 * Body:
 * {
 *   "code": "const x = 5;",
 *   "language": "javascript",
 *   "backend": "auto|local|runpod" (optional)
 * }
 */
app.post('/api/ai/explain-code', async (req, res) => {
  const startTime = Date.now();
  try {
    const { code, language = 'unknown', backend } = req.body;

    if (!code) {
      return res.status(400).json({ error: 'Code is required' });
    }

    console.log(`[code] Explaining ${language} code (${code.length} chars)`);

    const result = await inference(
      `Explain this ${language} code concisely:\n\n\`\`\`${language}\n${code}\n\`\`\``,
      {
        systemPrompt: SYSTEM_PROMPTS.code,
        maxTokens: 600,
        temperature: 0.3,
        forceBackend: backend
      }
    );

    console.log(`[code] ✓ Explanation generated via ${result.backend}`);
    emitAIEvent('explain-code', 'code-talk', result, startTime);

    res.json({
      success: true,
      explanation: result.response,
      language,
      code: code.substring(0, 100) + (code.length > 100 ? '...' : ''),
      model: result.model,
      backend: result.backend
    });

  } catch (error) {
    console.error('Code explanation error:', error.message);
    emitAIError('explain-code', 'code-talk', error, startTime);
    res.status(500).json({
      error: 'Code explanation failed',
      message: error.message
    });
  }
});

/**
 * POST /api/ai/flashcard
 * Generate flashcard from content
 *
 * Body:
 * {
 *   "topic": "JavaScript Closures",
 *   "content": "A closure is a function that has access to variables in its outer scope",
 *   "backend": "auto|local|runpod" (optional)
 * }
 */
app.post('/api/ai/flashcard', async (req, res) => {
  const startTime = Date.now();
  try {
    const { topic, content, backend } = req.body;

    if (!topic || !content) {
      return res.status(400).json({ error: 'Topic and content are required' });
    }

    console.log(`[flashcard] Generating for topic: ${topic}`);

    const result = await inference(
      `Create a flashcard for learning.\n\nTopic: ${topic}\nContent: ${content}\n\nGenerate a clear question and answer. Format:\nQuestion: [your question]\nAnswer: [your answer]`,
      {
        systemPrompt: SYSTEM_PROMPTS.flashcard,
        maxTokens: 300,
        temperature: 0.5,
        forceBackend: backend
      }
    );

    // Parse question and answer from response
    const text = result.response;
    const lines = text.split('\n').map(l => l.trim()).filter(Boolean);

    let question = lines.find(l => l.toLowerCase().startsWith('question:')) || lines[0] || `What is ${topic}?`;
    let answer = lines.find(l => l.toLowerCase().startsWith('answer:')) || lines[1] || content.substring(0, 100);

    question = question.replace(/^Question:\s*/i, '').replace(/^\d+\.\s*/, '');
    answer = answer.replace(/^Answer:\s*/i, '');

    console.log(`[flashcard] ✓ Flashcard generated via ${result.backend}`);
    emitAIEvent('flashcard', 'educationelly', result, startTime);

    res.json({
      success: true,
      topic,
      question,
      answer,
      model: result.model,
      backend: result.backend
    });

  } catch (error) {
    console.error('Flashcard generation error:', error.message);
    emitAIError('flashcard', 'educationelly', error, startTime);
    res.status(500).json({
      error: 'Flashcard generation failed',
      message: error.message
    });
  }
});

/**
 * POST /api/ai/quiz
 * Generate quiz questions
 *
 * Body:
 * {
 *   "topic": "JavaScript Arrays",
 *   "difficulty": "medium",
 *   "count": 3,
 *   "backend": "auto|local|runpod" (optional)
 * }
 */
app.post('/api/ai/quiz', async (req, res) => {
  const startTime = Date.now();
  try {
    const { topic, difficulty = 'medium', count = 3, backend } = req.body;

    if (!topic) {
      return res.status(400).json({ error: 'Topic is required' });
    }

    console.log(`[quiz] Generating ${count} ${difficulty} questions for: ${topic}`);

    const result = await inference(
      `Generate ${count} ${difficulty} difficulty quiz questions about: ${topic}\n\nFormat each question as:\nQ: [question]\nA: [correct answer]`,
      {
        systemPrompt: SYSTEM_PROMPTS.quiz,
        maxTokens: 600,
        temperature: 0.6,
        forceBackend: backend
      }
    );

    const questions = parseQuizQuestions(result.response);

    console.log(`[quiz] ✓ Generated ${questions.length} questions via ${result.backend}`);
    emitAIEvent('quiz', 'educationelly', result, startTime);

    res.json({
      success: true,
      topic,
      difficulty,
      count: questions.length,
      questions,
      model: result.model,
      backend: result.backend
    });

  } catch (error) {
    console.error('Quiz generation error:', error.message);
    emitAIError('quiz', 'educationelly', error, startTime);
    res.status(500).json({
      error: 'Quiz generation failed',
      message: error.message
    });
  }
});

/**
 * Multi-turn chat inference - accepts full messages array
 * Used for conversational endpoints where history matters
 */
async function chatInference(messages, options = {}) {
  const { maxTokens = 512, temperature = 0.7, forceBackend, skipCache = true, lunaryMetadata } = options;

  const backend = forceBackend || BACKEND_PREFERENCE;

  // Force specific backend
  if (backend === 'huggingface') {
    if (!isHuggingFaceConfigured()) {
      throw new Error('HuggingFace requested but not configured');
    }
    return instrumentedCall('huggingface', () => callHuggingFace(messages, { maxTokens, temperature }), 'chat');
  }

  if (backend === 'runpod') {
    if (!isRunPodConfigured()) {
      throw new Error('RunPod requested but not configured');
    }
    return instrumentedCall('runpod', () => callRunPod(messages, { maxTokens, temperature }), 'chat');
  }

  if (backend === 'anthropic' || backend === 'claude') {
    if (!isAnthropicConfigured()) {
      // Anthropic not configured, try Groq as fallback
      if (isGroqConfigured()) {
        console.log('[chat] Anthropic not configured, using Groq fallback');
        return instrumentedCall('groq', () => callGroq(messages, { maxTokens, temperature, lunaryMetadata }), 'chat');
      }
      throw new Error('Anthropic requested but not configured (Groq fallback also unavailable)');
    }
    // Try Anthropic, fallback to Groq on failure
    try {
      return await instrumentedCall('anthropic', () => callAnthropic(messages, { maxTokens, temperature, lunaryMetadata }), 'chat');
    } catch (anthropicError) {
      if (isGroqConfigured()) {
        console.warn(`[chat] Anthropic failed: ${anthropicError.message}, falling back to Groq`);
        fallbackCounter.inc({ from_tier: 'anthropic', to_tier: 'groq', reason: 'error' });
        return await instrumentedCall('groq', () => callGroq(messages, { maxTokens, temperature, lunaryMetadata }), 'chat');
      }
      throw anthropicError;
    }
  }

  // Auto mode: tiered fallback with health checks
  // Tier 0: OVMS LLM on the Intel iGPU (in-cluster, free)
  if (isOvmsLlmConfigured()) {
    const ovmsHealthy = await checkBackendHealth('ovmsLlm');
    backendGauge.set({ backend: 'ovms-llm' }, ovmsHealthy ? 1 : 0);
    if (ovmsHealthy) {
      try {
        console.log('[chat-auto] Trying OVMS LLM (Tier 0)...');
        return await instrumentedCall('ovms-llm', () => callOvmsLlm(messages, { maxTokens, temperature, lunaryMetadata }), 'chat');
      } catch (error) {
        console.warn(`[chat-auto] OVMS LLM failed: ${error.message}`);
        fallbackCounter.inc({ from_tier: 'ovms-llm', to_tier: 'huggingface', reason: 'error' });
        healthCache.ovmsLlm = { status: 'unavailable', lastCheck: Date.now() };
      }
    } else {
      fallbackCounter.inc({ from_tier: 'ovms-llm', to_tier: 'huggingface', reason: 'unhealthy' });
    }
  }

  // Tier 3: HuggingFace (free cloud)
  if (isHuggingFaceConfigured()) {
    const hfHealthy = await checkBackendHealth('huggingface');
    backendGauge.set({ backend: 'huggingface' }, hfHealthy ? 1 : 0);
    if (hfHealthy) {
      try {
        console.log('[chat-auto] Trying HuggingFace (Tier 3)...');
        return await instrumentedCall('huggingface', () => callHuggingFace(messages, { maxTokens, temperature }), 'chat');
      } catch (error) {
        console.warn(`[chat-auto] HuggingFace failed: ${error.message}`);
        fallbackCounter.inc({ from_tier: 'huggingface', to_tier: 'runpod', reason: 'error' });
        healthCache.huggingface = { status: 'unavailable', lastCheck: Date.now() };
      }
    } else {
      fallbackCounter.inc({ from_tier: 'huggingface', to_tier: 'runpod', reason: 'unhealthy' });
    }
  }

  // Tier 3b: Groq before paid RunPod
  if (isGroqConfigured()) {
    try {
      console.log('[chat-auto] Trying Groq (Tier 3b)...');
      return await instrumentedCall('groq', () => callGroq(messages, { maxTokens, temperature, lunaryMetadata }), 'chat');
    } catch (error) {
      console.warn(`[chat-auto] Groq failed: ${error.message}`);
      fallbackCounter.inc({ from_tier: 'groq', to_tier: 'runpod', reason: 'error' });
    }
  }

  // Tier 4: RunPod GPU (paid cloud fallback)
  if (isRunPodConfigured()) {
    try {
      console.log('[chat-auto] Trying RunPod GPU (Tier 4)...');
      return await instrumentedCall('runpod', () => callRunPod(messages, { maxTokens, temperature }), 'chat');
    } catch (error) {
      console.warn(`[chat-auto] RunPod failed: ${error.message}`);
      fallbackCounter.inc({ from_tier: 'runpod', to_tier: 'none', reason: 'error' });
    }
  }

  // All backends failed
  throw new Error('All chat inference backends failed');
}

/**
 * POST /api/ai/chat
 * Multi-turn conversational chat endpoint
 *
 * Body:
 * {
 *   "messages": [
 *     { "role": "user", "content": "Hello" },
 *     { "role": "assistant", "content": "Hi! How can I help?" },
 *     { "role": "user", "content": "Explain ELL proficiency levels" }
 *   ],
 *   "context": {
 *     "app": "educationelly",
 *     "userRole": "teacher",
 *     "gradeLevel": 5,
 *     "ellStatus": "LEP",
 *     "userId": "user-123"
 *   },
 *   "maxTokens": 512,
 *   "temperature": 0.7,
 *   "backend": "auto",
 *   "threadId": "optional-stable-conversation-id"
 * }
 *
 * Lunary observability:
 * - Each request creates a parent "agent" trace in Lunary
 * - LLM calls (via LiteLLM) become child runs of that trace
 * - If threadId is provided, messages are tracked as a Lunary thread/conversation
 * - Apps should generate a stable threadId per conversation and pass it on each request
 */
app.post('/api/ai/chat', async (req, res) => {
  const startTime = Date.now();
  const traceId = generateRunId();
  try {
    const {
      messages = [],
      context = {},
      maxTokens = 512,
      temperature = 0.7,
      backend,
      threadId
    } = req.body;

    if (!messages || messages.length === 0) {
      return res.status(400).json({ error: 'Messages array is required' });
    }

    // Check if messages already contain a system prompt (e.g., from POP dashboard)
    const hasExistingSystemPrompt = messages.some(m => m.role === 'system');

    let fullMessages;

    if (hasExistingSystemPrompt) {
      // Use the system prompt from the caller (e.g., POP's K8s expert prompt)
      // This preserves context-aware prompts built by the frontend
      console.log(`[chat] Using caller-provided system prompt`);
      fullMessages = messages;
    } else {
      // Build system prompt based on context (for apps that don't send their own)
      let systemPrompt = SYSTEM_PROMPTS.educationChat;

      if (context.app === 'intervalai' || context.app === 'spaced-repetition') {
        systemPrompt = `You are a learning assistant for a spaced repetition study app.
Help users understand concepts they're struggling with, provide hints without giving away answers,
and encourage effective learning habits. Be concise and supportive.`;
      } else if (context.app === 'code-talk') {
        systemPrompt = SYSTEM_PROMPTS.code;
      } else if (context.userRole === 'teacher') {
        systemPrompt += `\n\nYou are speaking with a teacher. Focus on pedagogical strategies and professional insights.`;
      } else if (context.userRole === 'student') {
        const gradeLevel = context.gradeLevel || 'unknown';
        systemPrompt += `\n\nYou are speaking with a student (grade level: ${gradeLevel}). Use age-appropriate language and be encouraging.`;
      }

      // Add context info if provided
      if (context.ellStatus) {
        systemPrompt += `\nStudent ELL status: ${context.ellStatus}`;
      }
      if (context.nativeLanguage) {
        systemPrompt += `\nStudent native language: ${context.nativeLanguage}`;
      }

      // Build full messages array with system prompt
      fullMessages = [
        { role: 'system', content: systemPrompt },
        ...messages
      ];
    }

    const app = context.app || 'general';
    const userId = context.userId;
    console.log(`[chat] Processing ${messages.length} messages (context: ${app})`);

    // Semantic cache: single-turn chats only (a reply in a longer chat depends on its history).
    let semantic = null;
    const turns = messages.filter(m => m.role !== 'system');
    const chatPrincipal = semanticCache && !backend && req.body.cache !== false && turns.length === 1
      && turns[0].role === 'user' && typeof turns[0].content === 'string'
      ? semanticPrincipal(req, app, userId) : null;
    if (chatPrincipal) {
      const system = fullMessages.filter(m => m.role === 'system').map(m => m.content).join('\n');
      const scope = scopeTag({ endpoint: 'chat', app, principal: chatPrincipal, system, settings: { maxTokens, temperature } });
      const question = turns[0].content;
      const { hit, vector } = await semanticCache.lookup({ question, scope, endpoint: 'chat' });
      if (hit) {
        console.log(`[chat] ✓ Semantic cache hit (similarity ${hit.similarity.toFixed(3)}, reranker ${hit.rerankScore.toFixed(3)})`);
        emitAIEvent('chat', app, { model: hit.model, backend: 'semantic-cache', fromCache: true }, startTime);
        if (threadId) {
          trackChatMessage({ threadId, role: 'user', content: question, app, userId });
          trackChatMessage({ threadId, role: 'assistant', content: hit.response, app, userId });
        }
        return res.json({ success: true, response: hit.response, model: hit.model, backend: 'semantic-cache', cached: 'semantic' });
      }
      semantic = { scope, vector, question };
    }

    // Build Lunary metadata for LiteLLM to forward to Lunary callback
    const lunaryMetadata = buildLiteLLMMetadata({ traceId, app, userId, threadId });

    // Start parent agent trace in Lunary (LLM run becomes child via parent_run_id)
    const lastUserMessage = [...messages].reverse().find(m => m.role === 'user');
    startTrace({
      traceId,
      app,
      userId,
      input: lastUserMessage?.content || messages[messages.length - 1]?.content,
    });

    // Track the user's message in the thread (if threadId provided)
    if (threadId && lastUserMessage) {
      trackChatMessage({ threadId, role: 'user', content: lastUserMessage.content, app, userId });
    }

    let result;

    // Route to Groq for specific apps (free tier alternative to Claude)
    if (shouldUseGroq(app)) {
      console.log(`[chat] Routing ${app} to Groq backend`);
      try {
        result = await callGroq(fullMessages, { maxTokens, temperature, lunaryMetadata });
      } catch (groqError) {
        if (isGroqCapError(groqError)) {
          // Daily budget reached (or LiteLLM down): answer from the free tiers instead.
          console.log(`[chat] Groq not available (${groqError.code}), using the standard inference chain`);
          fallbackCounter.inc({ from_tier: 'groq', to_tier: 'ovms-llm', reason: groqError.code === 'GROQ_BUDGET_EXCEEDED' ? 'budget' : 'proxy_error' });
          result = await chatInference(fullMessages, { maxTokens, temperature, lunaryMetadata });
        } else if (groqError.message.includes('429') || groqError.message.includes('rate limit')) {
          // Fallback to Anthropic if Groq rate limits (429) or fails
          console.log(`[chat] Groq rate limited, falling back to Anthropic`);
          fallbackCounter.inc({ from_tier: 'groq', to_tier: 'anthropic', reason: 'rate_limit' });
          result = await callAnthropic(fullMessages, { maxTokens, temperature, lunaryMetadata });
        } else {
          throw groqError;
        }
      }
    } else {
      // Use standard inference chain for other apps
      result = await chatInference(fullMessages, {
        maxTokens,
        temperature,
        forceBackend: backend,
        lunaryMetadata
      });
    }

    console.log(`[chat] ✓ Response generated via ${result.backend} (${result.response.length} chars)`);
    emitAIEvent('chat', app, result, startTime);
    if (semantic) {
      semanticCache.store({ question: semantic.question, vector: semantic.vector, scope: semantic.scope, endpoint: 'chat', app, answer: result });
    }

    // End the parent agent trace with the response
    endTrace({
      traceId,
      output: result.response,
      tokensUsage: result.usage ? {
        prompt: result.usage.prompt_tokens,
        completion: result.usage.completion_tokens,
      } : undefined,
    });

    // Track the assistant's response in the thread
    if (threadId) {
      trackChatMessage({ threadId, role: 'assistant', content: result.response, app, userId });
    }

    res.json({
      success: true,
      response: result.response,
      model: result.model,
      backend: result.backend,
      usage: result.usage
    });

  } catch (error) {
    console.error('Chat error:', error.message);
    emitAIError('chat', req.body?.context?.app, error, startTime);
    errorTrace({ traceId, error });
    res.status(500).json({
      error: 'Chat failed',
      message: error.message
    });
  }
});

/**
 * POST /api/ai/describe
 * Generate description for a bookmark URL
 *
 * Body:
 * {
 *   "title": "Page title",
 *   "url": "https://example.com/article",
 *   "existingDescription": "Optional existing description to enhance",
 *   "backend": "auto"
 * }
 */
app.post('/api/ai/describe', async (req, res) => {
  const startTime = Date.now();
  try {
    const { title, url, existingDescription, backend } = req.body;

    if (!title || !url) {
      return res.status(400).json({ error: 'Title and URL are required' });
    }

    console.log(`[describe] Generating description for: ${title.substring(0, 50)}...`);

    // Extract domain and path hints
    let urlHints = '';
    try {
      const urlObj = new URL(url);
      const domain = urlObj.hostname.replace(/^www\./, '');
      const pathParts = urlObj.pathname.split('/').filter(Boolean);
      if (pathParts.length > 0) {
        urlHints = `Domain: ${domain}, Path hints: ${pathParts.slice(0, 3).join('/')}`;
      } else {
        urlHints = `Domain: ${domain}`;
      }
    } catch (e) {
      urlHints = `URL: ${url}`;
    }

    let prompt = `Generate a brief, informative description for this web bookmark:\n\nTitle: ${title}\n${urlHints}`;

    if (existingDescription) {
      prompt += `\n\nExisting description (improve or expand): ${existingDescription}`;
    }

    prompt += '\n\nProvide a 1-2 sentence description:';

    const result = await inference(prompt, {
      systemPrompt: SYSTEM_PROMPTS.describe,
      maxTokens: 150,
      temperature: 0.4,
      forceBackend: backend
    });

    // Clean up the response
    let description = result.response.trim();
    // Remove any leading quotes or formatting
    description = description.replace(/^["']|["']$/g, '').trim();

    console.log(`[describe] ✓ Description generated via ${result.backend}`);
    emitAIEvent('describe', 'bookmarks', result, startTime);

    res.json({
      success: true,
      description,
      title,
      url,
      model: result.model,
      backend: result.backend
    });

  } catch (error) {
    console.error('Description generation error:', error.message);

    // Fallback: generate a simple description from title
    const fallbackDesc = `Resource about ${req.body.title || 'this topic'}.`;

    res.json({
      success: true,
      description: fallbackDesc,
      title: req.body.title,
      url: req.body.url,
      method: 'fallback',
      warning: error.message
    });
  }
});

/**
 * Check if embedding primary backend is configured
 */
function isEmbeddingPrimaryConfigured() {
  return !!EMBEDDING_PRIMARY_URL;
}

/**
 * Check embedding backend health (Triton KServe V2)
 */
async function checkEmbeddingHealth(backend) {
  const now = Date.now();
  const cacheKey = backend === 'primary' ? 'embeddingPrimary' : 'embeddingFallback';
  const cache = healthCache[cacheKey];

  // Return cached status if fresh
  if (cache && (now - cache.lastCheck) < HEALTH_CACHE_TTL) {
    const ttlRemaining = Math.round((HEALTH_CACHE_TTL - (now - cache.lastCheck)) / 1000);
    if (cache.status !== 'healthy') {
      console.log(`[EmbedHealth] ${backend} cached as '${cache.status}' (expires in ${ttlRemaining}s)`);
    }
    return cache.status === 'healthy';
  }

  const url = backend === 'primary' ? EMBEDDING_PRIMARY_URL : EMBEDDING_FALLBACK_URL;
  if (!url) {
    healthCache[cacheKey] = { status: 'not_configured', lastCheck: now };
    return false;
  }

  try {
    const response = await fetch(`${url}/v2/health/ready`, {
      method: 'GET',
      signal: AbortSignal.timeout(5000)
    });

    const healthy = response.ok;
    healthCache[cacheKey] = { status: healthy ? 'healthy' : 'unhealthy', lastCheck: now };
    if (!healthy) {
      console.warn(`[EmbedHealth] ${backend} health check returned ${response.status} at ${url}`);
    }
    return healthy;
  } catch (error) {
    console.warn(`[EmbedHealth] ${backend} health check failed: ${error.message} (${url})`);
    healthCache[cacheKey] = { status: 'unavailable', lastCheck: now };
    return false;
  }
}

// The embedding model has a hard input limit (e5-large: 512 tokens) and the model
// server answers 400 "Input length N longer than allowed M" instead of truncating.
// Texts that fit are never touched. A text that is too long is cut to these sizes
// in turn, so an over-long post or code chunk gets an embedding of its beginning
// rather than failing the whole request.
const EMBEDDING_TRUNCATE_STEPS = [1800, 1200, 800, 400];
// Bounds on that recovery, so one over-long text cannot turn a request into an
// unbounded series of upstream calls: it only runs for small batches, and it
// stops at a deadline. Larger batches get the model server's error back.
const EMBEDDING_RECOVERY_MAX_BATCH = 64;
const EMBEDDING_RECOVERY_DEADLINE_MS = 60000;
// No text this long can fit the model's limit; cut it before the first attempt.
const EMBEDDING_HARD_MAX_CHARS = 8000;
const isInputTooLong = (message) => /longer than allowed/i.test(String(message));

async function postOpenAIEmbedding(url, inputTexts) {
  const response = await fetch(`${url}/v3/embeddings`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: EMBEDDING_MODEL, input: inputTexts }),
    signal: AbortSignal.timeout(30000)
  });
  if (!response.ok) {
    const error = await response.text();
    throw new Error(`Embedding error ${response.status}: ${error}`);
  }
  const data = await response.json();
  const items = Array.isArray(data.data) ? [...data.data].sort((a, b) => (a.index ?? 0) - (b.index ?? 0)) : [];
  if (items.length !== inputTexts.length) {
    throw new Error(`Embedding response had ${items.length} vectors for ${inputTexts.length} inputs`);
  }
  return items.map(i => i.embedding);
}

// One text, shortened step by step only if the model rejects it as too long.
async function embedOneWithTruncation(url, text, deadline) {
  let current = String(text ?? '');
  for (let step = 0; ; step++) {
    if (Date.now() > deadline) throw new Error('Embedding error: gave up shortening over-long inputs (time limit)');
    try {
      return (await postOpenAIEmbedding(url, [current]))[0];
    } catch (error) {
      const limit = EMBEDDING_TRUNCATE_STEPS[step];
      if (!isInputTooLong(error.message) || limit === undefined) throw error;
      console.warn(`[Embedding] input of ${current.length} chars is over the model limit; retrying with the first ${limit}`);
      current = current.slice(0, limit);
    }
  }
}

/**
 * Call an OpenAI-compatible embeddings endpoint (OpenVINO Model Server /v3/embeddings).
 * Same return shape as callTritonEmbedding.
 */
async function callOpenAIEmbedding(url, texts) {
  const inputTexts = (Array.isArray(texts) ? texts : [texts]).map(t => String(t ?? '').slice(0, EMBEDDING_HARD_MAX_CHARS));
  console.log(`[Embedding] Calling OpenAI-compatible embeddings at ${url} (${EMBEDDING_MODEL}) with ${inputTexts.length} text(s)`);
  let vectors;
  try {
    vectors = await postOpenAIEmbedding(url, inputTexts);
  } catch (error) {
    if (!isInputTooLong(error.message) || inputTexts.length > EMBEDDING_RECOVERY_MAX_BATCH) throw error;
    // The server does not say which text was too long: embed them one at a time.
    const deadline = Date.now() + EMBEDDING_RECOVERY_DEADLINE_MS;
    vectors = [];
    for (const text of inputTexts) vectors.push(await embedOneWithTruncation(url, text, deadline));
  }
  const dimensions = vectors[0]?.length || 0;
  if (!Array.isArray(texts)) {
    return { embedding: vectors[0], dimensions };
  }
  return { embeddings: vectors, dimensions };
}

/** Dispatch on EMBEDDING_API. */
function callEmbeddingBackend(url, texts) {
  return EMBEDDING_API === 'openai' ? callOpenAIEmbedding(url, texts) : callTritonEmbedding(url, texts);
}

/**
 * Call Triton embedding server (KServe V2 protocol)
 * Returns embeddings for input text(s)
 */
async function callTritonEmbedding(url, texts) {
  // Ensure texts is an array
  const inputTexts = Array.isArray(texts) ? texts : [texts];

  console.log(`[Embedding] Calling Triton at ${url} with ${inputTexts.length} text(s)`);

  // KServe V2 inference request format for embeddings
  // Shape must be [batch_size, 1] as model expects [-1, 1]
  // Data format: each text wrapped in its own array for the 2D shape
  const response = await fetch(`${url}/v2/models/${EMBEDDING_MODEL}/infer`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      inputs: [
        {
          name: 'text',
          shape: [inputTexts.length, 1],
          datatype: 'BYTES',
          data: inputTexts.map(t => [t])
        }
      ]
    }),
    signal: AbortSignal.timeout(30000)
  });

  if (!response.ok) {
    const error = await response.text();
    throw new Error(`Triton embedding error ${response.status}: ${error}`);
  }

  const data = await response.json();

  // Extract embeddings from Triton response
  const embeddings = data.outputs?.[0]?.data || data.outputs?.[0]?.contents?.fp32_contents || [];

  // If single text, return single embedding
  if (!Array.isArray(texts)) {
    return {
      embedding: embeddings.slice(0, 1024), // bge-base is 768-dim, bge-large is 1024
      dimensions: embeddings.length / inputTexts.length
    };
  }

  // Return batch embeddings
  const embeddingDim = embeddings.length / inputTexts.length;
  const batchEmbeddings = [];
  for (let i = 0; i < inputTexts.length; i++) {
    batchEmbeddings.push(embeddings.slice(i * embeddingDim, (i + 1) * embeddingDim));
  }

  return {
    embeddings: batchEmbeddings,
    dimensions: embeddingDim
  };
}

/**
 * Unified embedding function - 2-tier fallback
 * Priority: primary (EMBEDDING_PRIMARY_URL) → fallback (EMBEDDING_FALLBACK_URL)
 */
async function getEmbeddings(texts, options = {}) {
  const { forceBackend, skipCache = false } = options;
  const inputTexts = Array.isArray(texts) ? texts : [texts];

  // Check cache for single text requests
  if (!skipCache && inputTexts.length === 1) {
    const cacheKey = getCacheKey(inputTexts[0], { type: 'embedding', model: EMBEDDING_MODEL });
    const cached = await getFromCache(cacheKey);
    if (cached) {
      console.log(`[Embedding] Cache HIT for: ${inputTexts[0].substring(0, 40)}...`);
      return { ...cached, fromCache: true };
    }
  }

  // Force specific backend
  if (forceBackend === 'vps' || forceBackend === 'fallback') {
    const result = await instrumentedCall('vps-cpu-embed', () => callEmbeddingBackend(EMBEDDING_FALLBACK_URL, texts), 'embedding');
    return { ...result, backend: EMBEDDING_FALLBACK_LABEL, model: EMBEDDING_MODEL };
  }

  if (forceBackend === 'local-gpu' || forceBackend === 'primary') {
    if (!isEmbeddingPrimaryConfigured()) {
      throw new Error('primary embedding backend not configured');
    }
    const result = await instrumentedCall('local-gpu-embed', () => callEmbeddingBackend(EMBEDDING_PRIMARY_URL, texts), 'embedding');
    return { ...result, backend: EMBEDDING_PRIMARY_LABEL, model: EMBEDDING_MODEL };
  }

  // Auto mode: 2-tier fallback
  // Tier 1: primary
  if (isEmbeddingPrimaryConfigured()) {
    const localGpuHealthy = await checkEmbeddingHealth('primary');
    backendGauge.set({ backend: 'local-gpu-embed' }, localGpuHealthy ? 1 : 0);
    if (localGpuHealthy) {
      try {
        console.log(`[Embedding] Trying ${EMBEDDING_PRIMARY_LABEL} (Tier 1)...`);
        const result = await instrumentedCall('local-gpu-embed', () => callEmbeddingBackend(EMBEDDING_PRIMARY_URL, texts), 'embedding');

        // Cache single text results
        if (!skipCache && inputTexts.length === 1) {
          const cacheKey = getCacheKey(inputTexts[0], { type: 'embedding', model: EMBEDDING_MODEL });
          await setInCache(cacheKey, result, 86400); // 24 hour cache for embeddings
        }

        return { ...result, backend: `${EMBEDDING_PRIMARY_LABEL} (Tier 1)`, model: EMBEDDING_MODEL };
      } catch (error) {
        console.warn(`[Embedding] primary inference failed: ${error.message} — marking unavailable for ${HEALTH_CACHE_TTL / 1000}s`);
        fallbackCounter.inc({ from_tier: 'local-gpu-embed', to_tier: 'vps-cpu-embed', reason: 'error' });
        healthCache.embeddingPrimary = { status: 'unavailable', lastCheck: Date.now() };
      }
    } else {
      console.log(`[Embedding] primary unavailable (cached status: ${healthCache.embeddingPrimary?.status}), skipping Tier 1`);
      fallbackCounter.inc({ from_tier: 'local-gpu-embed', to_tier: 'vps-cpu-embed', reason: 'unhealthy' });
    }
  }

  // Tier 2: fallback
  const vpsHealthy = await checkEmbeddingHealth('fallback');
  backendGauge.set({ backend: 'vps-cpu-embed' }, vpsHealthy ? 1 : 0);
  if (vpsHealthy) {
    try {
      console.log(`[Embedding] Falling back to ${EMBEDDING_FALLBACK_LABEL} (Tier 2)...`);
      const result = await instrumentedCall('vps-cpu-embed', () => callEmbeddingBackend(EMBEDDING_FALLBACK_URL, texts), 'embedding');

      // Cache single text results
      if (!skipCache && inputTexts.length === 1) {
        const cacheKey = getCacheKey(inputTexts[0], { type: 'embedding', model: EMBEDDING_MODEL });
        await setInCache(cacheKey, result, 86400);
      }

      return { ...result, backend: `${EMBEDDING_FALLBACK_LABEL} (Tier 2)`, model: EMBEDDING_MODEL };
    } catch (error) {
      console.warn(`[Embedding] fallback inference failed: ${error.message} — marking unavailable for ${HEALTH_CACHE_TTL / 1000}s`);
      healthCache.embeddingFallback = { status: 'unavailable', lastCheck: Date.now() };
    }
  }

  throw new Error('All embedding backends failed');
}

/**
 * POST /api/ai/embed
 * Generate embeddings for text(s)
 *
 * Body:
 * {
 *   "text": "Single text to embed" OR
 *   "texts": ["Text 1", "Text 2", ...],
 *   "backend": "auto|primary|fallback" (optional)
 * }
 */
app.post('/api/ai/embed', async (req, res) => {
  const startTime = Date.now();
  try {
    const { text, texts, backend } = req.body;

    const input = texts || text;
    if (!input || (Array.isArray(input) && input.length === 0)) {
      return res.status(400).json({ error: 'Text or texts array is required' });
    }

    const isBatch = Array.isArray(input);
    console.log(`[embed] Generating embeddings for ${isBatch ? input.length + ' texts' : 'single text'}`);

    const result = await getEmbeddings(input, { forceBackend: backend });

    console.log(`[embed] ✓ Embeddings generated via ${result.backend} (${result.dimensions} dimensions)`);
    emitAIEvent('embed', 'general', result, startTime);

    res.json({
      success: true,
      ...(isBatch ? { embeddings: result.embeddings } : { embedding: result.embedding }),
      dimensions: result.dimensions,
      model: result.model,
      backend: result.backend,
      fromCache: result.fromCache || false
    });

  } catch (error) {
    console.error('Embedding error:', error.message);
    emitAIError('embed', 'general', error, startTime);
    res.status(500).json({
      error: 'Embedding generation failed',
      message: error.message
    });
  }
});

/**
 * POST /api/ai/rerank
 * Cross-encoder reranking on OpenVINO Model Server (/v3/rerank, Cohere-style),
 * model Qwen3-Reranker-0.6B (seq-cls fp16) on the neonmarmoset Iris Xe.
 * Callers send plain text; Qwen3's query/document templates are applied here.
 *
 * Request:  { "query": "...", "documents": ["...", ...], "top_n"?: n, "instruction"?: "..." }
 * Response: { success, results: [{ index, score }] (best first), model, latencyMs }
 */
const RERANK_URL = process.env.RERANK_URL || EMBEDDING_PRIMARY_URL;
const RERANK_MODEL = process.env.RERANK_MODEL || 'qwen3-reranker-0.6b';
const RERANK_MAX_DOCS = 100;          // OVMS default limit
const RERANK_MAX_CHARS = 2000;        // per query/document; plenty for title + description
const RERANK_DEFAULT_INSTRUCTION = 'Given a web search query, retrieve relevant passages that answer the query';
const QWEN3_RERANK_PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n';
const QWEN3_RERANK_SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n';

function clampText(t) {
  return String(t).slice(0, RERANK_MAX_CHARS);
}

/** Reranker scores for `documents`, in the order given (used by the semantic cache). */
async function rerankScores(query, documents, instruction, timeoutMs = 20000) {
  if (!RERANK_URL) throw new Error('Reranker not configured');
  const response = await fetch(`${RERANK_URL}/v3/rerank`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: RERANK_MODEL,
      query: `${QWEN3_RERANK_PREFIX}<Instruct>: ${clampText(instruction)}\n<Query>: ${clampText(query)}\n`,
      documents: documents.map(d => `<Document>: ${clampText(d ?? '')}${QWEN3_RERANK_SUFFIX}`),
    }),
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!response.ok) throw new Error(`Rerank error ${response.status}`);
  const data = await response.json();
  const scores = new Array(documents.length).fill(0);
  for (const r of data.results || []) scores[r.index] = r.relevance_score;
  return scores;
}

app.post('/api/ai/rerank', async (req, res) => {
  const startTime = Date.now();
  try {
    const { query, documents, top_n: topN, instruction } = req.body || {};
    if (typeof query !== 'string' || !query.trim()) {
      return res.status(400).json({ error: 'query (non-empty string) is required' });
    }
    if (!Array.isArray(documents) || documents.length === 0) {
      return res.status(400).json({ error: 'documents (non-empty array) is required' });
    }
    if (documents.length > RERANK_MAX_DOCS) {
      return res.status(400).json({ error: `at most ${RERANK_MAX_DOCS} documents per request` });
    }
    if (!RERANK_URL) {
      return res.status(503).json({ error: 'Reranker not configured (RERANK_URL / EMBEDDING_PRIMARY_URL)' });
    }

    const instr = typeof instruction === 'string' && instruction.trim()
      ? clampText(instruction.trim())
      : RERANK_DEFAULT_INSTRUCTION;
    const body = {
      model: RERANK_MODEL,
      query: `${QWEN3_RERANK_PREFIX}<Instruct>: ${instr}\n<Query>: ${clampText(query)}\n`,
      documents: documents.map(d => `<Document>: ${clampText(d ?? '')}${QWEN3_RERANK_SUFFIX}`),
    };
    if (Number.isInteger(topN) && topN > 0) body.top_n = Math.min(topN, documents.length);

    const response = await fetch(`${RERANK_URL}/v3/rerank`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(20000),
    });
    if (!response.ok) {
      throw new Error(`Rerank error ${response.status}: ${(await response.text()).slice(0, 300)}`);
    }
    const data = await response.json();
    const results = (data.results || [])
      .map(r => ({ index: r.index, score: r.relevance_score }))
      .sort((a, b) => b.score - a.score);

    const result = { model: RERANK_MODEL, backend: 'ovms', count: results.length };
    emitAIEvent('rerank', 'general', result, startTime);
    console.log(`[rerank] ✓ ${documents.length} docs in ${Date.now() - startTime}ms`);
    res.json({ success: true, results, model: RERANK_MODEL, latencyMs: Date.now() - startTime });
  } catch (error) {
    console.error('Rerank error:', error.message);
    emitAIError('rerank', 'general', error, startTime);
    res.status(502).json({ error: 'Rerank failed', message: error.message });
  }
});

/**
 * GET /
 * API info
 */
app.get('/', (req, res) => {
  res.json({
    name: 'Shared AI Gateway',
    version: '4.0.0',
    description: 'Tiered LLM + 2-Tier Embedding Fallback System with Anthropic Claude + Redis Caching',
    backends: {
      'tier0_ovmsLlm': {
        configured: isOvmsLlmConfigured(),
        model: isOvmsLlmConfigured() ? OVMS_LLM_MODEL : null,
        url: OVMS_LLM_URL || 'not configured',
        description: 'OVMS LLM on the Intel iGPU (in-cluster, free)'
      },
      'tier3_huggingface': {
        configured: isHuggingFaceConfigured(),
        model: isHuggingFaceConfigured() ? HUGGINGFACE_MODEL : null,
        description: 'HuggingFace Inference API (fast, reliable)'
      },
      'tier4_runpod': {
        configured: isRunPodConfigured(),
        model: isRunPodConfigured() ? RUNPOD_MODEL : null,
        description: 'RTX 4090 via RunPod Serverless (paid cloud fallback)'
      },
      'anthropic': {
        configured: isAnthropicConfigured(),
        model: isAnthropicConfigured() ? ANTHROPIC_MODEL : null,
        description: 'Claude API for complex reasoning (request with backend: "anthropic")'
      }
    },
    preference: BACKEND_PREFERENCE,
    embedding: {
      'tier1_localGpu': {
        configured: isEmbeddingPrimaryConfigured(),
        model: EMBEDDING_MODEL,
        url: EMBEDDING_PRIMARY_URL || 'not configured',
        description: `${EMBEDDING_PRIMARY_LABEL} (primary)`
      },
      'tier2_vpsCpu': {
        model: EMBEDDING_MODEL,
        url: EMBEDDING_FALLBACK_URL,
        description: `${EMBEDDING_FALLBACK_LABEL} (fallback)`
      }
    },
    endpoints: {
      'POST /api/ai/generate': 'General text generation',
      'POST /api/ai/tags': 'Generate bookmark tags (keyword or AI)',
      'POST /api/ai/explain-code': 'Explain code snippets',
      'POST /api/ai/flashcard': 'Generate flashcards',
      'POST /api/ai/quiz': 'Generate quiz questions',
      'POST /api/ai/chat': 'Multi-turn conversational chat (with context)',
      'POST /api/ai/describe': 'Generate bookmark descriptions',
      'POST /api/ai/embed': 'Generate text embeddings (single or batch)',
      'POST /api/ai/rerank': 'Rerank documents for a query (Qwen3-Reranker on OVMS, Iris Xe)',
      'GET /health': 'Health check with backend status',
      'GET /metrics': 'Prometheus metrics endpoint'
    },
    usage: {
      backend_param: 'Add "backend": "huggingface|runpod|anthropic|auto" to force a specific backend',
      auto_mode: 'Default "auto" tries backends in order: OVMS LLM → huggingface → groq → runpod',
      anthropic_mode: 'Use "backend": "anthropic" or "claude" for complex reasoning tasks (K8s analysis, debugging)'
    }
  });
});

// Utility: Extract keyword tags from bookmark metadata (instant, no AI)
function extractKeywordTags(title, url, description) {
  const tags = new Set();

  // Common stop words to exclude
  const stopWords = new Set([
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'be', 'been',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should',
    'can', 'could', 'may', 'might', 'must', 'this', 'that', 'these', 'those',
    'what', 'which', 'who', 'when', 'where', 'why', 'how', 'about', 'into',
    'through', 'during', 'before', 'after', 'above', 'below', 'between',
    'under', 'again', 'further', 'then', 'once', 'here', 'there', 'all',
    'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'only',
    'own', 'same', 'so', 'than', 'too', 'very', 'just', 'using', 'learn'
  ]);

  // Extract from URL domain
  try {
    const urlObj = new URL(url);
    const domain = urlObj.hostname.replace(/^www\./, '').split('.')[0];
    if (domain && domain.length > 3 && !stopWords.has(domain.toLowerCase())) {
      tags.add(domain.toLowerCase());
    }
  } catch (e) {
    // Invalid URL, skip
  }

  // Extract from title
  const titleWords = title
    .toLowerCase()
    .replace(/[^\w\s-]/g, ' ')
    .split(/\s+/)
    .filter(word =>
      word.length > 3 &&
      !stopWords.has(word) &&
      !/^\d+$/.test(word)  // Exclude pure numbers
    );

  titleWords.forEach(word => tags.add(word));

  // Extract from description
  if (description) {
    const descWords = description
      .toLowerCase()
      .replace(/[^\w\s-]/g, ' ')
      .split(/\s+/)
      .filter(word =>
        word.length > 4 &&  // Longer words from description
        !stopWords.has(word) &&
        !/^\d+$/.test(word)
      );

    descWords.slice(0, 3).forEach(word => tags.add(word));
  }

  // Convert to array and limit to 5-8 tags
  const tagArray = Array.from(tags).slice(0, 8);

  // Ensure at least 3 tags
  if (tagArray.length < 3 && titleWords.length > 0) {
    // Add shorter title words if needed
    const shortTitleWords = title
      .toLowerCase()
      .replace(/[^\w\s-]/g, ' ')
      .split(/\s+/)
      .filter(word => word.length > 2 && !stopWords.has(word));

    shortTitleWords.forEach(word => {
      if (tagArray.length < 5) {
        tagArray.push(word);
      }
    });
  }

  return [...new Set(tagArray)].slice(0, 8);  // Deduplicate and limit to 8
}

// Utility: Parse tags from AI response
function parseTags(text, fallbackTitle) {
  const tags = [];

  try {
    // Try to find JSON array
    // Small models sometimes bracket each tag separately: [a],[b],[c] or [a]\n[b]
    const bracketGroups = [...text.matchAll(/\[([^\]]+)\]/g)];
    if (bracketGroups.length > 1) {
      text = bracketGroups.map(g => g[1]).join(',');
    }
    const jsonMatch = bracketGroups.length === 1 ? text.match(/\[([^\]]+)\]/) : null;
    if (jsonMatch) {
      try {
        const parsed = JSON.parse(jsonMatch[0]);
        if (Array.isArray(parsed)) return parsed.map(t => String(t).trim().toLowerCase()).filter(Boolean).slice(0, 12);
      } catch {
        // Small models often emit [a, b, c] without quotes: split the inner list instead
        text = jsonMatch[1];
      }
    }

    // Try comma-separated
    const commaSplit = text.split(',').map(t =>
      t.trim().toLowerCase()
        .replace(/['"]/g, '')
        .replace(/^[-•*]\s*/, '')
    );

    if (commaSplit.length > 0) {
      return commaSplit.filter(t => t && t.length > 2).slice(0, 12);
    }

    // Extract words as fallback
    const words = text.match(/\b[a-z]+\b/gi) || [];
    const uniqueWords = [...new Set(words.map(w => w.toLowerCase()))];
    return uniqueWords.filter(w => w.length > 3).slice(0, 12);

  } catch (error) {
    console.warn('Tag parsing fallback:', error.message);
    // Last resort: use title words
    const titleWords = fallbackTitle.match(/\b[a-z]+\b/gi) || [];
    return titleWords.filter(w => w.length > 4).slice(0, 3);
  }
}

// Utility: Parse quiz questions
function parseQuizQuestions(text) {
  const questions = [];
  const lines = text.split('\n').map(l => l.trim()).filter(Boolean);

  let currentQ = null;

  for (const line of lines) {
    if (line.match(/^Q(\d*)[:\.]?\s*/i)) {
      if (currentQ && currentQ.question) {
        questions.push(currentQ);
      }
      currentQ = { question: line.replace(/^Q(\d*)[:\.]?\s*/i, ''), answer: '' };
    } else if (line.match(/^A(\d*)[:\.]?\s*/i) && currentQ) {
      currentQ.answer = line.replace(/^A(\d*)[:\.]?\s*/i, '');
      questions.push(currentQ);
      currentQ = null;
    }
  }

  if (currentQ && currentQ.question) {
    questions.push(currentQ);
  }

  return questions.slice(0, 5);
}

// Start server
// Warmup backends on startup - sends a small inference to prime connections and model caches
async function warmupBackends() {
  const warmupPrompt = [{ role: 'user', content: 'Hi' }];
  const backends = [
    { name: 'ovmsLlm', fn: () => callOvmsLlm(warmupPrompt, { maxTokens: 1 }) },
  ];

  console.log('[Warmup] Warming up LLM backends...');
  for (const { name, fn } of backends) {
    try {
      const start = Date.now();
      await fn();
      console.log(`[Warmup] ${name} ready (${Date.now() - start}ms)`);
    } catch (err) {
      console.log(`[Warmup] ${name} not available: ${err.message}`);
    }
  }
  console.log('[Warmup] Backend warmup complete');
}

// Public listener: same app, but every request here must carry a client key (see auth block).
if (PUBLIC_PORT && PUBLIC_PORT !== Number(PORT)) {
  app.listen(PUBLIC_PORT, () => console.log(`[auth] public listener on :${PUBLIC_PORT} (mode ${GATEWAY_AUTH_MODE}, ${GATEWAY_CLIENT_KEYS.length} client key(s))`));
}

app.listen(PORT, async () => {
  // Try to connect to Redis on startup
  if (redis && CACHE_ENABLED) {
    try {
      await redis.connect();
    } catch (err) {
      // Already connected or will connect lazily
    }
  }

  // Warmup backends after startup (non-blocking)
  warmupBackends().catch(() => {});

  console.log(`
╔══════════════════════════════════════════════════════════╗
║   Shared AI Gateway v4.0 - LLM + Embeddings + Claude     ║
╠══════════════════════════════════════════════════════════╣
║   Port: ${PORT.toString().padEnd(48)}║
║   Mode: ${BACKEND_PREFERENCE.padEnd(49)}║
║   Cache: ${(CACHE_ENABLED ? `Enabled (TTL: ${CACHE_TTL}s)` : 'Disabled').padEnd(48)}║
║   Redis: ${REDIS_URL_SAFE.substring(0, 47).padEnd(47)}║
╠══════════════════════════════════════════════════════════╣
║   OBSERVABILITY (Lens Loop)                              ║
╠══════════════════════════════════════════════════════════╣
║   Tracing: ${(isLensLoopConfigured() ? 'Enabled ✓' : 'Disabled').padEnd(45)}║
${isLensLoopConfigured() ? `║   Proxy: ${LENS_LOOP_PROXY.substring(0, 47).padEnd(47)}║\n║   Project: ${LENS_LOOP_PROJECT.padEnd(45)}║\n` : ''}╠══════════════════════════════════════════════════════════╣
║   LLM BACKENDS (Tiered Fallback)                         ║
╠══════════════════════════════════════════════════════════╣
║   Tier 0: OVMS LLM (Intel iGPU, in-cluster)              ║
║     Configured: ${(isOvmsLlmConfigured() ? 'Yes' : 'No').padEnd(40)}║
${isOvmsLlmConfigured() ? `║     URL: ${OVMS_LLM_URL.substring(0, 47).padEnd(47)}║\n║     Model: ${OVMS_LLM_MODEL.substring(0, 45).padEnd(45)}║\n` : ''}╠══════════════════════════════════════════════════════════╣
║   Tier 3: HuggingFace Router API                         ║
║     Configured: ${(isHuggingFaceConfigured() ? 'Yes' : 'No').padEnd(40)}║
${isHuggingFaceConfigured() ? `║     Model: ${HUGGINGFACE_MODEL.substring(0, 45).padEnd(45)}║\n` : ''}╠══════════════════════════════════════════════════════════╣
║   Tier 4: RunPod GPU (RTX 4090 Serverless)               ║
║     Configured: ${(isRunPodConfigured() ? 'Yes' : 'No').padEnd(40)}║
${isRunPodConfigured() ? `║     Model: ${RUNPOD_MODEL.substring(0, 45).padEnd(45)}║\n` : ''}╠══════════════════════════════════════════════════════════╣
║   ANTHROPIC (Claude - Premium Reasoning)                 ║
╠══════════════════════════════════════════════════════════╣
║   Configured: ${(isAnthropicConfigured() ? 'Yes ✓' : 'No').padEnd(42)}║
${isAnthropicConfigured() ? `║   Model: ${ANTHROPIC_MODEL.padEnd(47)}║\n` : ''}╠══════════════════════════════════════════════════════════╣
║   EMBEDDING BACKENDS (2-Tier Fallback)                   ║
╠══════════════════════════════════════════════════════════╣
║   Tier 1: ${(EMBEDDING_PRIMARY_LABEL + ' (Primary)').padEnd(47)}║
║     Configured: ${(isEmbeddingPrimaryConfigured() ? 'Yes' : 'No').padEnd(40)}║
${isEmbeddingPrimaryConfigured() ? `║     URL: ${EMBEDDING_PRIMARY_URL.substring(0, 47).padEnd(47)}║\n` : ''}║     Model: ${EMBEDDING_MODEL.padEnd(45)}║
╠══════════════════════════════════════════════════════════╣
║   Tier 2: ${(EMBEDDING_FALLBACK_LABEL + ' (Fallback)').padEnd(47)}║
║     URL: ${EMBEDDING_FALLBACK_URL.substring(0, 47).padEnd(47)}║
╚══════════════════════════════════════════════════════════╝
  `);
});

process.on('SIGTERM', async () => {
  console.log('SIGTERM received, shutting down...');
  await closeKafka();
  process.exit(0);
});
