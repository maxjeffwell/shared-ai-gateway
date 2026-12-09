// Semantic answer cache (2026-12-09), backed by pg_semantic_cache's table on pg-ha.
//
// A request is answered from the cache only when BOTH stages agree:
//   1. embedding: the closest cached question in the same scope has cosine similarity
//      >= embedMin (e5-large; measured: paraphrases 0.88-0.97, but one-word changes that
//      alter the answer -- "restart" vs "delete", 5 vs 50 miles -- score 0.92-0.97, so the
//      embedding alone can never decide);
//   2. reranker: Qwen3-reranker, asked whether the cached question is a paraphrase that
//      needs exactly the same answer, scores it >= rerankMin (measured: paraphrases
//      0.26-0.89, those near-misses 0.05-0.47).
// An identical question text skips stage 2.
//
// Scope: a hit must share endpoint, app, PRINCIPAL (authenticated client, or 'internal', plus the
// userId when sent), system prompt and generation settings. Entries are never read across
// principals, so a caller can neither see nor poison another caller's answers, and a personalised
// or live-data system prompt never reuses another prompt's answer.
// Fail-open: every error or timeout becomes a miss; the caller then asks the LLM as before.
// Rows are written with our own parameterised INSERT (query_hash = md5(scope + question)),
// not semantic_cache.cache_query(), whose hash ignores the scope.
import { createHash } from 'node:crypto';

export const RERANK_SAME_QUESTION_INSTRUCTION =
  'Decide whether the Document is a question that asks for exactly the same answer as the Query ' +
  '(a paraphrase). Answer no if any detail that changes the answer differs, such as an action, ' +
  'a number, a person, a version or an audience.';

export function scopeTag({ endpoint, app, principal, system = '', settings = {} }) {
  if (!principal) throw new Error('scopeTag: principal is required');
  const data = JSON.stringify({ endpoint, app, principal, system, settings });
  return 'scope:' + createHash('sha256').update(data).digest('hex').slice(0, 32);
}

/**
 * Who may share cached answers, or null when the request must not use the cache:
 * the app is not opted in, or it came in on the public port without a valid client key.
 */
export function principalFor({ app, allowedApps, onPublicPort, client, userId }) {
  if (!allowedApps.has(app)) return null;
  if (onPublicPort && !client) return null;
  const base = onPublicPort ? `client:${client}` : 'internal';
  return userId ? `${base}/user:${userId}` : base;
}

const vectorLiteral = (v) => '[' + v.map(Number).join(',') + ']';

/**
 * @param {object} deps
 * @param {{query: Function}} deps.pool        pg Pool (or a stand-in in tests)
 * @param {(text: string) => Promise<number[]>} deps.embed
 * @param {(query: string, docs: string[]) => Promise<number[]>} deps.rerank  scores in docs order
 * @param {(event: object) => void} [deps.observe]  metrics hook
 */
export function createSemanticCache({
  pool,
  embed,
  rerank,
  observe = () => {},
  embedMin = 0.87,
  rerankMin = 0.6,
  maxChars = 1500,
  candidates = 3,
  ttlSeconds = 86400,
  model = 'e5-large',
  log = console,
}) {
  async function lookup({ question, scope, endpoint }) {
    if (typeof question !== 'string' || !question.trim() || question.length > maxChars) {
      observe({ endpoint, result: 'skip', reason: 'question' });
      return { hit: null, vector: null };
    }
    let vector = null;
    try {
      vector = await embed(question);
      const { rows } = await pool.query(
        `SELECT id, query_text, result_data,
                1 - (query_embedding <=> $1::vector) AS similarity
           FROM semantic_cache.cache_entries
          WHERE tags @> ARRAY[$2]::text[] AND expires_at > now()
          ORDER BY query_embedding <=> $1::vector
          LIMIT $3`,
        [vectorLiteral(vector), scope, candidates],
      );
      const close = rows.filter((r) => Number(r.similarity) >= embedMin);
      if (close.length === 0) {
        observe({ endpoint, result: 'miss', reason: 'embedding' });
        return { hit: null, vector };
      }
      let best = close.find((r) => r.query_text === question);
      let rerankScore = best ? 1 : null;
      if (!best) {
        const scores = await rerank(question, close.map((r) => r.query_text));
        let bestIdx = -1;
        scores.forEach((s, i) => { if (bestIdx < 0 || s > scores[bestIdx]) bestIdx = i; });
        if (bestIdx < 0 || scores[bestIdx] < rerankMin) {
          observe({ endpoint, result: 'miss', reason: 'reranker' });
          return { hit: null, vector };
        }
        best = close[bestIdx];
        rerankScore = scores[bestIdx];
      }
      pool.query(
        `UPDATE semantic_cache.cache_entries
            SET access_count = access_count + 1, last_accessed_at = now()
          WHERE id = $1`,
        [best.id],
      ).catch((e) => log.warn(`[SemanticCache] access update failed: ${e.message}`));
      observe({ endpoint, result: 'hit', similarity: Number(best.similarity), rerankScore });
      return {
        hit: {
          ...best.result_data,
          matchedQuestion: best.query_text,
          similarity: Number(best.similarity),
          rerankScore,
        },
        vector,
      };
    } catch (e) {
      log.warn(`[SemanticCache] lookup failed (${endpoint}): ${e.message}`);
      observe({ endpoint, result: 'error', reason: 'lookup' });
      return { hit: null, vector };
    }
  }

  async function store({ question, vector, scope, endpoint, app, answer }) {
    if (!vector || typeof answer?.response !== 'string' || !answer.response.trim()) return;
    try {
      const resultData = JSON.stringify({
        response: answer.response,
        model: answer.model ?? null,
        backend: answer.backend ?? null,
      });
      await pool.query(
        `INSERT INTO semantic_cache.cache_entries
           (query_hash, query_text, query_embedding, result_data, result_size_bytes,
            ttl_seconds, expires_at, tags)
         VALUES (md5($1 || E'\\n' || $2), $2, $3::vector, $4::jsonb, $5::int, $6::int,
                 now() + make_interval(secs => $6::int), $7::text[])
         ON CONFLICT (query_hash) DO UPDATE
           SET result_data = EXCLUDED.result_data, expires_at = EXCLUDED.expires_at,
               last_accessed_at = now()`,
        [scope, question, vectorLiteral(vector), resultData, Buffer.byteLength(resultData),
          ttlSeconds, [scope, `endpoint:${endpoint}`, `app:${app}`, `model:${model}`]],
      );
      observe({ endpoint, result: 'store' });
    } catch (e) {
      log.warn(`[SemanticCache] store failed (${endpoint}): ${e.message}`);
      observe({ endpoint, result: 'error', reason: 'store' });
    }
  }

  async function evictExpired() {
    try {
      const { rows } = await pool.query('SELECT semantic_cache.evict_expired() AS n');
      return Number(rows[0]?.n ?? 0);
    } catch (e) {
      log.warn(`[SemanticCache] evict_expired failed: ${e.message}`);
      return 0;
    }
  }

  return { lookup, store, evictExpired };
}
