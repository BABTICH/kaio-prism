import { useEffect, useState } from 'react';
import {
  ChevronDown,
  ArrowRight,
  Shield,
  ShieldCheck,
  Layers,
  AlertTriangle,
  Waves,
  Ban,
  MessageSquare,
  Zap,
  Bot,
  Database,
  Globe,
  Cpu,
  Server,
  Menu,
  X,
  Activity,
  Terminal,
  ExternalLink,
  Check,
  Circle,
} from 'lucide-react';
import medosaShot from './assets/medosa-app.png';
import kaiokenShot from './assets/kaioken-app.png';
import './App.css';

const REPO_URL = 'https://github.com/BABTICH/kaio-prism';
const LIVE_URL = 'https://kaio-prism.vercel.app/';

function Github({ size = 16, ...props }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="currentColor"
      aria-hidden="true"
      {...props}
    >
      <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.531 1.032 1.531 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.02 10.02 0 0 0 22 12.017C22 6.484 17.522 2 12 2z" />
    </svg>
  );
}

function PrismMark() {
  return (
    <svg className="prism-svg" viewBox="0 0 360 430" role="img" aria-label="Kaio Prism">
      <defs>
        <linearGradient id="prismTop" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#eef1ff" stopOpacity="0.96" />
          <stop offset="55%" stopColor="#9b8cff" stopOpacity="0.72" />
          <stop offset="100%" stopColor="#5ac8fa" stopOpacity="0.48" />
        </linearGradient>
        <linearGradient id="prismLeft" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#9b8cff" stopOpacity="0.36" />
          <stop offset="100%" stopColor="#0b0b12" stopOpacity="0.18" />
        </linearGradient>
        <linearGradient id="prismRight" x1="1" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#5ac8fa" stopOpacity="0.34" />
          <stop offset="100%" stopColor="#0b0b12" stopOpacity="0.14" />
        </linearGradient>
        <linearGradient id="prismEdge" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#ffffff" stopOpacity="0.9" />
          <stop offset="100%" stopColor="#5ac8fa" stopOpacity="0.25" />
        </linearGradient>
        <linearGradient id="prismShine" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#ffffff" stopOpacity="0" />
          <stop offset="45%" stopColor="#ffffff" stopOpacity="0.22" />
          <stop offset="100%" stopColor="#5ac8fa" stopOpacity="0" />
        </linearGradient>
      </defs>

      <ellipse cx="180" cy="402" rx="120" ry="15" fill="rgba(0, 0, 0, 0.52)" />
      <g className="prism-svg__body">
        <polygon points="30,135 180,45 180,285 30,375" fill="url(#prismLeft)" />
        <polygon points="180,45 330,135 330,375 180,285" fill="url(#prismRight)" />
        <polygon points="180,45 330,135 30,135" fill="url(#prismTop)" />
        <polygon className="prism-svg__shine" points="180,45 330,135 330,375 180,285" fill="url(#prismShine)" />
        <polyline
          points="180,45 30,135 30,375 180,285 330,375 330,135 180,45"
          fill="none"
          stroke="url(#prismEdge)"
          strokeWidth="1.6"
          strokeLinejoin="round"
        />
        <line x1="180" y1="45" x2="180" y2="285" stroke="rgba(255, 255, 255, 0.48)" strokeWidth="1.1" />
        <line x1="30" y1="135" x2="180" y2="285" stroke="rgba(255, 255, 255, 0.20)" strokeWidth="1" />
        <line x1="330" y1="135" x2="180" y2="285" stroke="rgba(255, 255, 255, 0.20)" strokeWidth="1" />
        <circle cx="180" cy="45" r="3" fill="#ffffff" opacity="0.9" />
      </g>
    </svg>
  );
}

function PrismLogo({ size = 20, className = 'nav-logo', ...props }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 512 512"
      fill="currentColor"
      className={className}
      aria-hidden="true"
      {...props}
    >
      <path d="M256,16,16,352,256,496,496,352Zm-20,96.82V437.35L73.73,340Z" />
    </svg>
  );
}

/* ─── Scroll hook ────────────────────────────────────────── */
function useFadeUp() {
  useEffect(() => {
    const els = document.querySelectorAll('.fade-up');
    const io = new IntersectionObserver(
      entries => entries.forEach(e => {
        if (e.isIntersecting) { e.target.classList.add('visible'); io.unobserve(e.target); }
      }),
      { threshold: 0.1 }
    );
    els.forEach(el => io.observe(el));
    return () => io.disconnect();
  }, []);
}

/* ─── Data ──────────────────────────────────────────────── */
const WHY_CARDS = [
  {
    icon: AlertTriangle,
    color: 'var(--red)',
    subtle: 'var(--red-subtle)',
    border: 'var(--red-border)',
    title: 'Exact term failures',
    body: 'Dense search returns similar chunks but misses exact terminology, drug names, codes, and proper nouns - the words that matter most in a clinical answer.'
  },
  {
    icon: Waves,
    color: 'var(--cyan)',
    subtle: 'var(--cyan-subtle)',
    border: 'var(--cyan-border)',
    title: 'Conceptual misses',
    body: 'Keyword-only search fails at concept-level questions. Two passages can describe the same mechanism without sharing a single term.'
  },
  {
    icon: Ban,
    color: 'var(--accent)',
    subtle: 'var(--accent-light)',
    border: 'var(--accent-border)',
    title: 'Unverified generation',
    body: 'Without a gate and an independent verifier, every retrieved chunk - however irrelevant - can become a confident, uncited, unsupported sentence.'
  }
];

const PIPELINES = [
  {
    key: 'a',
    label: 'Pipeline A',
    title: 'Ingestion',
    runs: 'Once per document',
    icon: Layers,
    color: 'var(--cyan)',
    subtle: 'var(--cyan-subtle)',
    border: 'var(--cyan-border)',
    stages: [
      'Accept Markdown, PDF, or plain text',
      'Extract text and hash it for duplicate detection',
      'Parse headings into a level-aware section tree',
      'Merge sections under 400 words; cap parents at 700',
      'Window children at 150 words with 25 words of overlap',
      'Embed children at 1024 dimensions, 40 per batch',
      'Write parents and children in one transaction',
      'Flip the document to ready only after commit',
    ],
  },
  {
    key: 'b',
    label: 'Pipeline B',
    title: 'Answering',
    runs: 'Every question',
    icon: Bot,
    color: 'var(--accent)',
    subtle: 'var(--accent-light)',
    border: 'var(--accent-border)',
    stages: [
      'Turn gate: skip greetings and messages under 12 characters',
      'Embed the question with the query instruction',
      'Retrieve 60 vector and 60 lexical candidates',
      'Fuse both ranked lists with RRF, k = 60',
      'Rerank with a scale-aware cross-encoder',
      'Gate: floor 0.20 / 3.0, rescue 0.10 / 2.0',
      'Generate under the [cN] citation contract',
      'Verify every claim with a separate model',
      'Repair once, then answer or abstain',
      'Write one answer trace per request',
    ],
  },
];

const LAYERS = [
  {
    num: '01',
    icon: Layers,
    color: 'var(--cyan)',
    subtle: 'var(--cyan-subtle)',
    border: 'var(--cyan-border)',
    title: 'Structure-aware ingestion',
    subtitle: 'Parents for context, children for search',
    body: 'Headings build a level-aware section tree. Parents stay coherent at 400 to 700 words; children are 150-word windows with 25 words of overlap. Text is hashed so a duplicate re-upload copies chunks instead of re-embedding them. Parents and children are written in one transaction, and the document flips to ready only after the commit.',
    tags: ['400-700 word parents', '150 / 25 child windows', '1024-dim vectors', 'Atomic write']
  },
  {
    num: '02',
    icon: Database,
    color: 'var(--cyan)',
    subtle: 'var(--cyan-subtle)',
    border: 'var(--cyan-border)',
    title: 'Dual retrieval + RRF',
    subtitle: 'Two arms, one ranked list',
    body: 'Vector search and full-text search run over the same ready chunks, each returning 60 candidates. Reciprocal Rank Fusion merges them by rank, not by raw score, with a constant of 60. Filters apply before ranking, so a narrow scope does not lose its best evidence to a post-filter.',
    tags: ['pgvector HNSW', 'french_unaccent FTS', 'RRF k=60', 'Filters before rank']
  },
  {
    num: '03',
    icon: Zap,
    color: 'var(--accent)',
    subtle: 'var(--accent-light)',
    border: 'var(--accent-border)',
    title: 'Cross-encoder rerank',
    subtitle: 'The ordering pass',
    body: 'A cross-encoder reads the question and the passage together and rescores up to 40 candidates, truncated to 1,200 characters. A dedicated model returns scores on 0 to 1; the chat fallback returns 0 to 10. The scale label travels with every score, so a 0.20 floor is never applied to a 0-10 result.',
    tags: ['0-1 / 0-10 scale', '40 candidates', '1,200-char cap', 'Fusion fallback']
  },
  {
    num: '04',
    icon: Shield,
    color: 'var(--green)',
    subtle: 'var(--green-subtle)',
    border: 'var(--green-border)',
    title: 'Abstain gate',
    subtitle: 'Evidence or refusal',
    body: 'Keep every candidate above the main floor, or rescue exactly one above the rescue floor. If nothing survives, the generator is never called. The gate slug is returned with the refusal, so an empty corpus and a broken pipeline are not the same signal.',
    tags: ['Main floor 0.20 / 3.0', 'Rescue 0.10 / 2.0', 'No call on miss', 'Gate slugs']
  },
  {
    num: '05',
    icon: ShieldCheck,
    color: 'var(--green)',
    subtle: 'var(--green-subtle)',
    border: 'var(--green-border)',
    title: 'Cited generation + verification',
    subtitle: 'A second model checks the first',
    body: 'Passages are labelled c1 to cN before generation, and every factual sentence must cite one. A separate non-reasoning verifier returns supported, unsupported, or uncited for each claim. Pass requires at least one claim and zero failures. One repair pass may remove bad claims; if anything still fails, the whole answer is dropped.',
    tags: ['[cN] contract', 'Non-reasoning verifier', 'Pass requires 1+ claim', 'Repair once']
  }
];

const PIPELINE = [
  { icon: MessageSquare, label: 'Turn gate', sub: 'Skip greetings, short input' },
  { icon: Cpu, label: 'Embed', sub: '1024-dim query' },
  { icon: Database, label: 'Dual retrieval', sub: '60 vector + 60 FTS' },
  { icon: Layers, label: 'RRF', sub: 'k=60, rank fusion' },
  { icon: Zap, label: 'Rerank', sub: '0-1 / 0-10, scale-aware' },
  { icon: Shield, label: 'Abstain gate', sub: 'Floor or refuse' },
  { icon: Bot, label: 'Cited generation', sub: '[cN] contract' },
  { icon: ShieldCheck, label: 'Verify + repair', sub: 'Supported or abstain' },
];

const CONTRACT_ROWS = [
  { when: 'No passages retrieved', typical: 'Answers from general knowledge', ours: 'Refuses' },
  { when: 'Passages below the floor', typical: 'Answers anyway', ours: 'Refuses' },
  { when: 'Answer has no citation', typical: 'Shows an unsourced answer', ours: 'Refuses' },
  { when: 'Verifier times out', typical: 'Assumes the answer is fine', ours: 'Refuses' },
  { when: 'Verifier returns empty JSON', typical: 'Treats it as approval', ours: 'Refuses' },
  { when: 'Repair still fails', typical: 'Returns the original answer', ours: 'Refuses' },
];

const MEASURED = [
  { value: '100%', label: 'Recall@5', detail: '40 golden questions' },
  { value: '1.000', label: 'MRR', detail: 'Correct document at rank 1' },
  { value: '100%', label: 'Answer rate', detail: 'Answerable questions' },
  { value: '9.0s', label: 'Median latency', detail: 'End to end' },
  { value: '0 / 76', label: 'Verifier failures', detail: 'Across live requests' },
];

const OUTCOMES = [
  { key: 'grounded', title: 'Grounded', body: 'Passed verification on the first attempt. Answer plus sources.' },
  { key: 'repaired', title: 'Repaired', body: 'Failed once, then passed after exactly one repair pass.' },
  { key: 'abstained', title: 'Abstained', body: 'No answer. A gate slug explains where the pipeline refused.' },
];

const DEEP_DIVE = [
  {
    id: 'data',
    label: 'Data model',
    title: 'Four rows carry the whole system',
    summary: 'A document, its parent sections, its child windows, and one trace per request. Every other feature is a view over these four.',
    blocks: [
      {
        title: 'Document',
        body: 'The uploaded file and its ingestion state.',
        bullets: [
          'id, title, filename, object key, module and semester',
          'status: processing, ready, or failed',
          'content_hash for duplicate detection',
          'page count and chunk count for the studio',
        ],
      },
      {
        title: 'Parent chunk',
        body: 'A coherent section. This is what the model reads and what a citation points at.',
        bullets: [
          'target range of 400 to 700 words after merging',
          'section_path such as Cardiologie > Ventricule gauche',
          'verbatim text, never a generated summary',
          'one parent can hold many child windows',
        ],
      },
      {
        title: 'Child chunk',
        body: 'A small window inside one parent. This is the unit that is embedded and searched.',
        bullets: [
          'about 150 words with 25 words of overlap',
          '1024-dimension embedding and a generated search_vector',
          'parent_chunk_id keeps the link to the full section',
          'windows never cross a section boundary',
        ],
      },
      {
        title: 'Answer trace',
        body: 'One row per request, whether it answered or refused.',
        bullets: [
          'outcome: answered, refused, or error',
          'gate slug, top score, and cited chunk ids',
          'latency and timestamp for triage',
          'the only way to answer "why did it refuse?" later',
        ],
      },
    ],
  },
  {
    id: 'ingestion',
    label: 'Ingestion',
    title: 'Pipeline A: from file to searchable index',
    summary: 'Ingestion runs once per document. It is atomic, duplicate-aware, and structure-aware.',
    blocks: [
      {
        title: 'Accept and extract',
        body: 'Format is detected from the filename before any embedding budget is spent.',
        bullets: [
          'Markdown, PDF, and plain text only',
          'uploads above 50 MB are rejected',
          'Markdown headings are preserved because they are structure',
          'PDF and text are normalised to plain text',
        ],
      },
      {
        title: 'Duplicate detection',
        body: 'The extracted text is hashed with SHA-256. A second upload of the same content is close to free.',
        bullets: [
          'same hash copies the existing chunks',
          'no second embedding call for identical text',
          'embedding is the slowest and most expensive ingestion step',
        ],
      },
      {
        title: 'Outline and merge',
        body: 'Headings become a level-aware tree, then sections are merged into usable parents.',
        bullets: [
          'a level-2 heading after another level-2 heading is a sibling, not a child',
          'sections under 400 words merge with neighbours',
          'merged chunks take the common ancestor as their section path',
          'hard parent ceiling is 700 words',
        ],
      },
      {
        title: 'Window and embed',
        body: 'Parents are split into overlapping children, then every child is vectorised.',
        bullets: [
          '150-word child windows with 25 words of overlap',
          '200-word child ceiling and no cross-section windows',
          '1024-dimension vectors, checked on every response',
          '40 children per batch, 3 retries, 400 ms backoff, 30 s timeout',
        ],
      },
      {
        title: 'Atomic write',
        body: 'Parents and children land in one transaction. The document becomes searchable only after that transaction commits.',
        bullets: [
          'no half-indexed document can return partial evidence',
          're-ingestion replaces all previous chunks',
          'appending would leave two competing versions of the same passage',
        ],
      },
    ],
  },
  {
    id: 'retrieval',
    label: 'Retrieval & RRF',
    title: 'Two arms, fused by rank',
    summary: 'One arm finds meaning. The other finds exact tokens. RRF merges them without comparing raw scores.',
    blocks: [
      {
        title: 'Vector arm',
        body: 'Cosine distance over pgvector HNSW. It matches concepts and paraphrase.',
        bullets: [
          '60 nearest chunks are taken',
          'strong on "heart attack" versus "myocardial infarction"',
          'weak on exact codes, identifiers, and rare strings',
        ],
      },
      {
        title: 'Lexical arm',
        body: 'PostgreSQL full text with a French, accent-insensitive configuration.',
        bullets: [
          '60 strongest chunks are taken',
          'strong on CN-8842-KL, drug names, and exact terms',
          'weak on paraphrase by design',
          'french_unaccent makes ventricule and Ventricule equivalent',
        ],
      },
      {
        title: 'Scope and degraded mode',
        body: 'Both arms search the same filtered set of ready chunks.',
        bullets: [
          'status must be ready',
          'filters apply before ranking, not after',
          'post-filtering the top 60 can leave almost nothing in a narrow scope',
          'if the lexical arm fails, retrieval runs vector-only and says so',
        ],
      },
      {
        title: 'RRF formula',
        body: 'Fuse by rank, never by raw score. A chunk missing from one arm contributes zero from that arm.',
        code: 'score = 1 / (60 + rank_vector) + 1 / (60 + rank_lexical)',
        bullets: [
          'rank 1 in both arms: 0.03279',
          'rank 1 in one arm: 0.01639',
          'rank 30 in both arms: 0.02222',
        ],
      },
      {
        title: 'Why 60',
        body: 'The constant flattens the influence of very high ranks, so agreement between arms beats dominance by one.',
        bullets: [
          'moving from rank 1 to rank 2 changes the contribution only slightly',
          'the number 60 appears twice with different meanings',
          'fusion constant 60 is unrelated to 60 candidates per arm',
        ],
      },
    ],
  },
  {
    id: 'rerank',
    label: 'Rerank & gate',
    title: 'Ordering, then evidence or refusal',
    summary: 'Fusion gives a candidate set. A cross-encoder gives the order. The gate decides whether the order is strong enough to answer.',
    blocks: [
      {
        title: 'Cross-encoder',
        body: 'It reads the question and the passage together and returns one relevance number.',
        bullets: [
          'sees actual entailment, not just embedding proximity',
          'up to 40 candidates are rescored',
          'each passage is truncated to 1,200 characters',
          'if the reranker fails, fusion order is kept instead of dropping evidence',
        ],
      },
      {
        title: 'Two score scales',
        body: 'The dedicated and chat paths score on incompatible ranges. The scale label travels with every score.',
        table: {
          head: ['Path', 'Main floor', 'Rescue floor'],
          rows: [
            ['0-1 cross-encoder', '0.20', '0.10'],
            ['0-10 chat judge', '3.0', '2.0'],
          ],
        },
      },
      {
        title: 'Measured calibration',
        body: 'Real scores with cohere/rerank-5-fast justify the 0.20 floor.',
        bullets: [
          'correct passage: 0.79',
          'near-duplicate decoy: 0.34',
          'unrelated noise: 0.0019',
          '0.20 sits safely between the decoy and the noise',
        ],
      },
      {
        title: 'Gate decision order',
        body: 'The gate turns scores into an evidence-or-refusal decision.',
        bullets: [
          'no candidates at all: abstain',
          'any candidate above the main floor: keep all that pass',
          'nothing passed, but the best clears the rescue floor: keep exactly one',
          'ten weak passages do not add up to one strong passage',
        ],
      },
      {
        title: 'Gate keys',
        body: 'Every refusal carries a machine-readable gate slug.',
        table: {
          head: ['Gate', 'Meaning'],
          rows: [
            ['rerank', 'passed normally'],
            ['rerank_fallback', 'passed via degraded ordering'],
            ['below_threshold', 'refused, nothing relevant'],
            ['no_candidates', 'refused, nothing retrieved'],
            ['embedding_error', 'refused, could not embed'],
            ['vault_filtered', 'nothing accessible to this user'],
          ],
        },
      },
    ],
  },
  {
    id: 'verify',
    label: 'Generation & verify',
    title: 'Cite every sentence, then check every claim',
    summary: 'The generator writes under a citation contract. A separate, non-reasoning model checks the result claim by claim.',
    blocks: [
      {
        title: 'Citation contract',
        body: 'The generator receives numbered passages and must use them as its only source of facts.',
        bullets: [
          'cite with [cN] markers inline',
          'every factual sentence needs at least one marker',
          'never state what the passages do not support',
          'say plainly when the material does not answer',
          'output is capped at 1,500 tokens',
        ],
      },
      {
        title: 'Stable labels',
        body: 'c1 to cN are assigned before generation and preserved through verification.',
        bullets: [
          'a citation in the text maps to exactly one source',
          'the client never re-derives source order',
          'renumbering cannot silently move a citation to another passage',
        ],
      },
      {
        title: 'Independent verifier',
        body: 'A second, different model checks the first. Independence is a safety property.',
        bullets: [
          'splits the answer into atomic factual claims',
          'returns supported, unsupported, or uncited',
          'temperature 0.0, 30 s timeout, 8,000 token cap',
          'one retry only on malformed output, never on a timeout',
          'about 2.3 s and about 70 completion tokens in measurement',
        ],
      },
      {
        title: 'Pass rule',
        body: 'An answer passes only when every claim is supported.',
        code: 'pass = claims exist AND unsupported = 0 AND uncited = 0',
        bullets: [
          'zero claims fails',
          'malformed JSON fails',
          'empty verification is never approval',
          'a broken checker counts as a failed check',
        ],
      },
      {
        title: 'Why non-reasoning',
        body: 'A reasoning verifier was measured at 3,000 to 6,000 hidden tokens, 9 to 35 s, and frequent truncation for a task that needs about 70 tokens.',
      },
    ],
  },
  {
    id: 'failures',
    label: 'Failures & config',
    title: 'Every failure has a designed response',
    summary: 'The operational heart of the system: what breaks, how it is detected, and what the user sees.',
    blocks: [
      {
        title: 'Failure modes',
        body: 'The default response is refusal. Reranking is the one tolerated degradation.',
        table: {
          head: ['Failure', 'Response'],
          rows: [
            ['Embedding service down', 'refuse'],
            ['No passages retrieved', 'refuse'],
            ['Passages below the floor', 'refuse'],
            ['Answer has no citation', 'repair, then refuse'],
            ['Claim overreaches passage', 'repair, then refuse'],
            ['Verifier times out', 'refuse'],
            ['Verifier returns junk', 'one retry, then refuse'],
            ['Verifier returns empty', 'refuse'],
            ['Reranker down', 'degraded ordering'],
            ['Database down', 'refuse'],
          ],
        },
      },
      {
        title: 'The deliberate asymmetry',
        body: 'A reranker failure is tolerated because verification still protects correctness. A verifier failure is fatal because there is no layer below it. Removing a safety net is not the same as degrading quality.',
      },
      {
        title: 'Configuration',
        body: 'The constants that define the pipeline.',
        table: {
          head: ['Setting', 'Value'],
          rows: [
            ['RRF constant', '60'],
            ['Candidates per arm', '60'],
            ['Final candidates', '30'],
            ['Rerank candidates', '40'],
            ['Rerank truncation', '1,200 chars'],
            ['Main floor 0-1 / 0-10', '0.20 / 3.0'],
            ['Rescue floor 0-1 / 0-10', '0.10 / 2.0'],
            ['Parent range', '400 to 700 words'],
            ['Child window', '150 words, 25 overlap'],
            ['Embedding batch', '40'],
            ['Embedding retries', '3'],
          ],
        },
      },
      {
        title: 'Abstention caveat',
        body: 'In the live evaluation, 16 non-empty adversarial answers looked like fabrications. Reading them showed 14 correct refusals in prose, 1 trap question that the corpus did answer, and 1 genuinely wrong answer. The lesson: classify prose refusals in the pipeline, not in the client.',
      },
    ],
  },
];

const STACK = [
  { icon: Database, name: 'PostgreSQL + pgvector', role: 'Hybrid Search' },
  { icon: Globe, name: 'OpenRouter', role: 'Model Gateway' },
  { icon: Cpu, name: 'DeepSeek V4.1 Flash', role: 'Generator' },
  { icon: ShieldCheck, name: 'GPT-4.1 Mini', role: 'Independent Verifier' },
  { icon: Server, name: 'Rust + Axum', role: 'Reference Backend' },
];

const ROADMAP = [
  { done: true, text: 'Structure-aware parent-child ingestion' },
  { done: true, text: 'Hybrid retrieval with RRF' },
  { done: true, text: 'Cross-encoder reranking with scale tracking' },
  { done: true, text: 'Abstain gate before generation' },
  { done: true, text: 'Cited generation with independent claim verification' },
  { done: true, text: 'Repair once, then fail closed' },
  { done: true, text: 'Per-request answer traces' },
  { done: false, text: 'Queue-backed ingestion with retries and a stale-job reaper' },
  { done: false, text: 'Streaming answer endpoint' },
];

const PRODUCTION_PROJECTS = [
  {
    name: 'Medosa',
    url: 'https://medosa.app',
    repo: null,
    shot: medosaShot,
    shotAlt: 'Medosa homepage: Master Medicine. Propel Your Future.',
    lang: 'fr',
    mono: false,
    description: 'The all-in-one study platform for Moroccan medical students preparing the residency exam. Structured programs, AI tutoring, simulation exams, and Kaio Prism behind grounded course search and cited answers.',
    tagline: 'Master Medicine. Propel Your Future.',
    tags: ['Medical Education', 'Residency Prep', 'Grounded Q&A', 'French Corpus'],
    brandColor: '#7c3aed',
    brandBg: 'rgba(124, 58, 237, 0.08)',
    brandBorder: 'rgba(124, 58, 237, 0.22)',
    accentGlow: 'rgba(139, 92, 246, 0.15)',
    icon: Activity,
    cardClass: 'medosa',
  },
  {
    name: 'Kaioken',
    url: 'https://kaioken.vercel.app/',
    repo: 'https://github.com/BABTICH/kaioken',
    shot: kaiokenShot,
    shotAlt: 'Kaioken homepage: your agent should not be able to guess.',
    lang: 'go',
    mono: true,
    description: 'A terminal AI coding agent and knowledge engine. Deterministic AST indexing turns a repository into cited wikis, knowledge cards, and skills. Kaio Prism supplies the retrieval and grounding layer behind its answers.',
    tagline: 'Your agent should not be able to guess.',
    tags: ['Terminal Agent', 'AST Indexing', 'Cited Wikis', 'Go Binary'],
    brandColor: '#f97316',
    brandBg: 'rgba(249, 115, 22, 0.08)',
    brandBorder: 'rgba(249, 115, 22, 0.22)',
    accentGlow: 'rgba(239, 68, 68, 0.12)',
    icon: Terminal,
    cardClass: 'kaioken',
  }
];

/* ─── Nav ────────────────────────────────────────────────── */
function Nav() {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <>
      <nav className={`nav${isOpen ? ' mobile-active' : ''}`} role="navigation" aria-label="Main navigation">
        <div className="nav-inner">
          <a href="#hero" className="nav-brand">
            <PrismLogo size={22} className="nav-logo" />
            <span className="nav-name">KAIO PRISM</span>
            <span className="nav-tag">RAG</span>
          </a>

          <div className="nav-links">
            <a href="#why" className="nav-link">Why</a>
            <a href="#architecture" className="nav-link">Architecture</a>
            <a href="#deep-dive" className="nav-link">Deep dive</a>
            <a href="#pipeline" className="nav-link">Pipeline</a>
            <a href="#powered-by" className="nav-link">Projects</a>
            <a href="#stack" className="nav-link">Stack</a>
            <a
              href={REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="nav-gh"
              id="nav-github-btn"
            >
              <Github size={15} />
              GitHub
            </a>
          </div>

          <button
            className="mobile-toggle"
            onClick={() => setIsOpen(!isOpen)}
            aria-label={isOpen ? 'Close menu' : 'Open menu'}
            aria-expanded={isOpen}
          >
            {isOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
      </nav>

      {/* Standalone mobile menu drawer fixed to viewport */}
      <div className={`mobile-menu-drawer${isOpen ? ' open' : ''}`} aria-hidden={!isOpen}>
        <a href="#why" className="mobile-menu-link" onClick={() => setIsOpen(false)}>Why</a>
        <a href="#architecture" className="mobile-menu-link" onClick={() => setIsOpen(false)}>Architecture</a>
        <a href="#deep-dive" className="mobile-menu-link" onClick={() => setIsOpen(false)}>Deep dive</a>
        <a href="#pipeline" className="mobile-menu-link" onClick={() => setIsOpen(false)}>Pipeline</a>
        <a href="#powered-by" className="mobile-menu-link" onClick={() => setIsOpen(false)}>Projects</a>
        <a href="#stack" className="mobile-menu-link" onClick={() => setIsOpen(false)}>Stack</a>
        <a
          href={REPO_URL}
          target="_blank"
          rel="noopener noreferrer"
          className="btn-primary mobile-menu-gh"
          onClick={() => setIsOpen(false)}
        >
          <Github size={16} />
          View on GitHub
        </a>
      </div>
    </>
  );
}

/* ─── Hero ───────────────────────────────────────────────── */
function HeroSection() {
  return (
    <section className="hero" id="hero" aria-labelledby="hero-heading">
      <div className="hero-bg" aria-hidden="true">
        <img
          className="hero-bg-photo"
          src="/kaio-prism-hero.jpg"
          alt=""
          decoding="async"
          fetchPriority="high"
        />
      </div>

      <div className="hero-veil" aria-hidden="true" />

      <div className="hero-inner container">
        <div className="hero-copy">
          <p className="hero-eyebrow fade-up">Fail-closed RAG architecture</p>
          <h1 className="hero-title fade-up" id="hero-heading">KAIO PRISM</h1>
          <p className="hero-sub fade-up">
            Precision Retrieval with Intelligent Source Matching
          </p>
          <p className="hero-desc fade-up">
            Structure-aware ingestion, dual retrieval with RRF, a calibrated
            abstain gate, and claim-by-claim verification by a separate model.
            When the evidence is weak, the pipeline refuses.
          </p>
          <div className="hero-actions fade-up">
            <a href="#architecture" className="btn-primary" id="hero-explore-btn">
              Explore architecture
              <ArrowRight size={16} />
            </a>
            <a
              href={REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="btn-ghost"
              id="hero-github-btn"
            >
              <Github size={16} />
              View on GitHub
            </a>
          </div>
          <div className="hero-proof fade-up">
            <span className="hero-proof-label">Measured on 60 questions</span>
            <span><strong>100%</strong> Recall@5</span>
            <span><strong>1.000</strong> MRR</span>
            <span><strong>0 / 76</strong> verifier failures</span>
          </div>
        </div>

        <div className="hero-visual fade-up" aria-hidden="true">
          <img
            className="hero-visual-mark"
            src="/PRISM%20rag-logo.png"
            alt=""
            decoding="async"
          />
          <PrismMark />
          <div className="hero-visual-frame">
            <span className="hero-visual-dot" />
            fail-closed pipeline
          </div>
        </div>
      </div>

      <a href="#why" className="hero-scroll" aria-label="Scroll down">
        <ChevronDown size={18} strokeWidth={1.5} />
      </a>
    </section>
  );
}

/* ─── Stats strip ────────────────────────────────────────── */
function StatsStrip() {
  return (
    <div className="stats-strip">
      <div className="container">
        <div className="stats">
          {MEASURED.map(metric => (
            <div className="stat" key={metric.label}>
              <span className="stat-value">{metric.value}</span>
              <span className="stat-label">{metric.label}</span>
              <span className="stat-detail">{metric.detail}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ─── Why ────────────────────────────────────────────────── */
function WhySection() {
  return (
    <section className="section" id="why" aria-labelledby="why-heading">
      <div className="container">
        <header className="section-head fade-up">
          <h4>The problem</h4>
          <h2 id="why-heading">Why most RAG pipelines fail</h2>
          <p className="section-sub">
            Most pipelines fail not because the model is weak, but because the
            retrieval layer is imprecise and nothing checks the answer afterwards.
            Kaio Prism addresses all three failure modes.
          </p>
        </header>

        <div className="grid-3">
          {WHY_CARDS.map((card, i) => {
            const Icon = card.icon;
            return (
              <article
                key={card.title}
                className="card fade-up"
                style={{ transitionDelay: `${i * 0.1}s` }}
              >
                <div
                  className="card-icon-wrap"
                  style={{
                    background: card.subtle,
                    border: `1px solid ${card.border}`,
                    color: card.color
                  }}
                >
                  <Icon size={18} strokeWidth={1.75} />
                </div>
                <h3>{card.title}</h3>
                <p>{card.body}</p>
              </article>
            );
          })}
        </div>
      </div>
    </section>
  );
}

/* ─── Architecture ───────────────────────────────────────── */
function ArchSection() {
  return (
    <section className="section section-sep" id="architecture" aria-labelledby="arch-heading">
      <div className="container">
        <header className="section-head fade-up">
          <h4>Architecture</h4>
          <h2 id="arch-heading">Two pipelines, one contract</h2>
          <p className="section-sub">
            Pipeline A builds the index. Pipeline B answers from it. Every stage
            either produces evidence or refuses, and the same contract governs
            both paths.
          </p>
        </header>

        <div className="pipeline-split">
          {PIPELINES.map((pipeline, index) => {
            const Icon = pipeline.icon;
            return (
              <article
                key={pipeline.key}
                className="pipe-card fade-up"
                style={{
                  '--pipe-color': pipeline.color,
                  '--pipe-bg': pipeline.subtle,
                  '--pipe-border': pipeline.border,
                  transitionDelay: `${index * 0.1}s`,
                }}
              >
                <div className="pipe-head">
                  <div className="pipe-icon">
                    <Icon size={18} strokeWidth={1.75} />
                  </div>
                  <div className="pipe-title">
                    <span>{pipeline.label}</span>
                    <h3>{pipeline.title}</h3>
                  </div>
                  <span className="pipe-runs">{pipeline.runs}</span>
                </div>
                <ol className="pipe-stages">
                  {pipeline.stages.map((stage, stageIndex) => (
                    <li key={stage}>
                      <span className="pipe-step">{String(stageIndex + 1).padStart(2, '0')}</span>
                      <p>{stage}</p>
                    </li>
                  ))}
                </ol>
              </article>
            );
          })}
        </div>

        <div className="arch-list">
          {LAYERS.map((layer, i) => {
            const Icon = layer.icon;
            return (
              <article
                key={layer.num}
                className="arch-row fade-up"
                style={{ transitionDelay: `${i * 0.1}s`, '--layer-accent': layer.color }}
              >
                <div className="arch-left">
                  <div
                    className="arch-icon"
                    style={{
                      background: layer.subtle,
                      border: `1px solid ${layer.border}`,
                      color: layer.color
                    }}
                  >
                    <Icon size={20} strokeWidth={1.75} />
                  </div>
                  <span className="arch-num" style={{ color: layer.color }}>{layer.num}</span>
                </div>
                <div className="arch-body">
                  <h3>{layer.title}</h3>
                  <p className="arch-subtitle">{layer.subtitle}</p>
                  <p>{layer.body}</p>
                  <div className="arch-tags">
                    {layer.tags.map(t => (
                      <span
                        key={t}
                        className="tag"
                        style={{ borderColor: layer.border, color: layer.color }}
                      >
                        {t}
                      </span>
                    ))}
                  </div>
                </div>
              </article>
            );
          })}
        </div>

        <div className="contract-panel fade-up">
          <div className="contract-head">
            <h3>The fail-closed contract</h3>
            <p>
              Every row is a deliberate refusal. Returning nothing is better than
              returning something unverified.
            </p>
          </div>
          <div className="contract-table" role="table" aria-label="Fail-closed behavior comparison">
            <div className="contract-row contract-row--head" role="row">
              <span role="columnheader">Situation</span>
              <span role="columnheader">Typical RAG</span>
              <span role="columnheader">Kaio Prism</span>
            </div>
            {CONTRACT_ROWS.map(row => (
              <div className="contract-row" role="row" key={row.when}>
                <span role="cell">{row.when}</span>
                <span role="cell" className="contract-typical">{row.typical}</span>
                <span role="cell" className="contract-ours">{row.ours}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="measured fade-up">
          <div className="measured-head">
            <h3>Measured behaviour</h3>
            <p>Live evaluation on a 10-document corpus with 60 questions.</p>
          </div>
          <div className="measured-grid">
            {MEASURED.map(metric => (
              <div className="measured-card" key={metric.label}>
                <span className="measured-value">{metric.value}</span>
                <span className="measured-label">{metric.label}</span>
                <span className="measured-detail">{metric.detail}</span>
              </div>
            ))}
          </div>
          <p className="measured-note">
            The verifier is a separate non-reasoning model. A broken verifier
            counts as a failed check, never as approval. A reranker failure is
            tolerated; a verifier failure is fatal.
          </p>
          <a
            className="arch-source"
            href={`${REPO_URL}/blob/main/rag-system-export/RAG_SYSTEM_ARCHITECTURE.md`}
            target="_blank"
            rel="noopener noreferrer"
          >
            Read the full architecture document
            <ArrowRight size={14} />
          </a>
        </div>
      </div>
    </section>
  );
}

/* ─── Deep dive ──────────────────────────────────────────── */
function DeepDiveSection() {
  const [active, setActive] = useState(0);
  const topic = DEEP_DIVE[active];

  return (
    <section className="section section-sep" id="deep-dive" aria-labelledby="deep-dive-heading">
      <div className="container">
        <header className="section-head fade-up">
          <h4>Deep dive</h4>
          <h2 id="deep-dive-heading">Inside the pipeline</h2>
          <p className="section-sub">
            The data model, the constants, the calibration, and the refusal paths
            from the reference architecture document.
          </p>
        </header>

        <div className="deepdive fade-up">
          <div className="deepdive-tabs" role="tablist" aria-label="Architecture topics">
            {DEEP_DIVE.map((item, index) => (
              <button
                key={item.id}
                type="button"
                role="tab"
                id={`dd-tab-${item.id}`}
                aria-selected={active === index}
                aria-controls={`dd-panel-${item.id}`}
                className={`dd-tab${active === index ? ' active' : ''}`}
                onClick={() => setActive(index)}
              >
                <span>{String(index + 1).padStart(2, '0')}</span>
                {item.label}
              </button>
            ))}
          </div>

          <div
            className="deepdive-panel"
            role="tabpanel"
            id={`dd-panel-${topic.id}`}
            aria-labelledby={`dd-tab-${topic.id}`}
          >
            <div className="dd-head">
              <h3>{topic.title}</h3>
              <p>{topic.summary}</p>
            </div>

            <div className="dd-grid">
              {topic.blocks.map(block => (
                <div className="dd-block" key={block.title}>
                  <h4>{block.title}</h4>
                  {block.body && <p>{block.body}</p>}
                  {block.bullets && (
                    <ul>
                      {block.bullets.map(item => (
                        <li key={item}>{item}</li>
                      ))}
                    </ul>
                  )}
                  {block.code && (
                    <pre><code>{block.code}</code></pre>
                  )}
                  {block.table && (
                    <div
                      className="dd-table"
                      style={{ '--dd-cols': block.table.head.length }}
                    >
                      <div className="dd-table-row dd-table-head">
                        {block.table.head.map(cell => <span key={cell}>{cell}</span>)}
                      </div>
                      {block.table.rows.map(row => (
                        <div className="dd-table-row" key={row.join('|')}>
                          {row.map(cell => <span key={cell}>{cell}</span>)}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

/* ─── Pipeline ───────────────────────────────────────────── */
function PipelineSection() {
  return (
    <section className="section" id="pipeline" aria-labelledby="pipeline-heading">
      <div className="container">
        <header className="section-head fade-up">
          <h4>Request lifecycle</h4>
          <h2 id="pipeline-heading">Query to verified answer</h2>
          <p className="section-sub">
            Ten stages, four independent safety layers, and a refusal path at
            every one of them. Each refusal carries a machine-readable gate slug.
          </p>
        </header>

        <div className="pipeline fade-up">
          {PIPELINE.map((step, i) => {
            const Icon = step.icon;
            return (
              <div key={step.label} className="pipeline-step">
                <div className="pipeline-node">
                  <Icon size={20} strokeWidth={1.5} />
                </div>
                <span className="pipeline-label">{step.label}</span>
                <span className="pipeline-sub">{step.sub}</span>
                {i < PIPELINE.length - 1 && (
                  <div className="pipeline-connector" aria-hidden="true">
                    <ArrowRight size={14} strokeWidth={1.5} />
                  </div>
                )}
              </div>
            );
          })}
        </div>

        <div className="callout fade-up">
          <div className="callout-icon">
            <Ban size={16} strokeWidth={1.75} color="var(--red)" />
          </div>
          <div>
            <p className="callout-title">When the gate or the verifier refuses</p>
            <p>
              If nothing passes the relevance floor, generation is never called.
              If claims fail verification after one repair pass, the answer is
              dropped. Both return <code>answer: null</code> with the gate that
              refused.
            </p>
          </div>
        </div>

        <div className="outcomes fade-up">
          {OUTCOMES.map(outcome => (
            <div className={`outcome outcome--${outcome.key}`} key={outcome.key}>
              <span className="outcome-dot" />
              <h4>{outcome.title}</h4>
              <p>{outcome.body}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

/* ─── Powered By / Deployments ───────────────────────────── */
function PoweredBySection() {
  return (
    <section className="section section-sep" id="powered-by" aria-labelledby="powered-by-heading">
      <div className="container">
        <header className="section-head fade-up">
          <h4>Production deployments</h4>
          <h2 id="powered-by-heading">Powered by Kaio Prism</h2>
          <p className="section-sub">
            Real products using Kaio Prism for precise retrieval and grounded
            generation. Screenshots are captured from the live sites.
          </p>
        </header>

        <div className="showcase-grid">
          {PRODUCTION_PROJECTS.map((project, index) => {
            const Icon = project.icon;
            return (
              <article
                key={project.name}
                className={`showcase-card showcase-card--${project.cardClass} fade-up`}
                style={{
                  '--card-color': project.brandColor,
                  '--card-bg': project.brandBg,
                  '--card-border': project.brandBorder,
                  '--card-glow': project.accentGlow,
                  transitionDelay: `${index * 0.1}s`,
                }}
              >
                <div className="sc-inner">
                  <div className="sc-header">
                    <div className="sc-logo">
                      <div
                        className="sc-logo-icon"
                        style={{
                          background: project.brandBg,
                          border: `1px solid ${project.brandBorder}`,
                          color: project.brandColor,
                        }}
                      >
                        <Icon size={20} strokeWidth={project.mono ? 1.75 : 2} />
                      </div>
                      <div>
                        <span className={`sc-name${project.mono ? ' sc-name--mono' : ''}`}>
                          {project.name}
                        </span>
                        <span className={`sc-lang${project.lang === 'go' ? ' sc-lang--go' : ''}`}>
                          {project.lang}
                        </span>
                      </div>
                    </div>
                    <div className="sc-actions">
                      {project.repo && (
                        <a
                          href={project.repo}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="sc-repo-btn"
                          style={{ borderColor: project.brandBorder, color: project.brandColor }}
                          id={`showcase-${project.cardClass}-repo`}
                        >
                          <Github size={12} />
                          Repo
                        </a>
                      )}
                      <a
                        href={project.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className={`sc-visit-btn sc-visit-btn--${project.cardClass}`}
                        id={`showcase-${project.cardClass}-link`}
                      >
                        Visit <ExternalLink size={12} strokeWidth={2} />
                      </a>
                    </div>
                  </div>

                  <a
                    href={project.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="sc-shot"
                    aria-label={`Open ${project.name}`}
                  >
                    <img src={project.shot} alt={project.shotAlt} loading="lazy" />
                  </a>

                  <p className="sc-desc">{project.description}</p>

                  <div className="sc-footer">
                    {project.tags.map(t => (
                      <span
                        key={t}
                        className={`sc-tag${project.lang === 'go' ? ' sc-tag--kaioken' : ''}`}
                        style={{ borderColor: project.brandBorder, color: project.brandColor }}
                      >
                        {t}
                      </span>
                    ))}
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      </div>
    </section>
  );
}

/* ─── Stack ──────────────────────────────────────────────── */
function StackSection() {
  return (
    <section className="section section-sep" id="stack" aria-labelledby="stack-heading">
      <div className="container">
        <header className="section-head fade-up">
          <h4>Technology</h4>
          <h2 id="stack-heading">Reference stack</h2>
          <p className="section-sub">
            The retrieval contract is stack-agnostic. This is the reference
            deployment: PostgreSQL for both arms, OpenRouter for models, and a
            Rust/Axum service around the pipeline.
          </p>
        </header>

        <div className="stack-grid">
          {STACK.map((item, i) => {
            const Icon = item.icon;
            return (
              <div
                key={item.name}
                className="stack-card fade-up"
                style={{ transitionDelay: `${i * 0.07}s` }}
              >
                <div className="stack-icon">
                  <Icon size={22} strokeWidth={1.5} />
                </div>
                <span className="stack-name">{item.name}</span>
                <span className="stack-role">{item.role}</span>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}

/* ─── Roadmap ────────────────────────────────────────────── */
function RoadmapSection() {
  return (
    <section className="section" id="roadmap" aria-labelledby="roadmap-heading">
      <div className="container container-narrow">
        <header className="section-head fade-up">
          <h4>Roadmap</h4>
          <h2 id="roadmap-heading">What ships today</h2>
        </header>
        <ul className="roadmap fade-up" role="list">
          {ROADMAP.map(item => (
            <li key={item.text} className={`roadmap-item${item.done ? ' done' : ''}`}>
              <span className="roadmap-icon" aria-hidden="true">
                {item.done
                  ? <Check size={13} strokeWidth={2.5} />
                  : <Circle size={13} strokeWidth={1.5} />
                }
              </span>
              <span>{item.text}</span>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}

/* ─── CTA ────────────────────────────────────────────────── */
function CTASection() {
  return (
    <section className="section section-sep cta" id="get-started" aria-labelledby="cta-heading">
      <div className="container container-narrow">
        <h2 className="fade-up" id="cta-heading">
          Start building precise RAG
        </h2>
        <p className="cta-desc fade-up">
          Clone the repository, point it at PostgreSQL with pgvector, set your
          OpenRouter key, and run the ingestion and search pipelines locally.
        </p>
        <div className="cta-code fade-up">
          <code>git clone https://github.com/BABTICH/kaio-prism.git</code>
        </div>
        <div className="hero-actions fade-up" style={{ justifyContent: 'center' }}>
          <a
            href={REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="btn-primary"
            id="cta-github-btn"
          >
            <Github size={16} />
            Clone on GitHub
          </a>
          <a
            href={LIVE_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="btn-ghost"
            id="cta-live-btn"
          >
            <ExternalLink size={16} />
            Open live deployment
          </a>
        </div>
        <p className="cta-note fade-up">
          Live at <a href={LIVE_URL} target="_blank" rel="noopener noreferrer">kaio-prism.vercel.app</a>
        </p>
      </div>
    </section>
  );
}

/* ─── Footer ─────────────────────────────────────────────── */
function Footer() {
  return (
    <footer className="footer" role="contentinfo">
      <div className="container footer-inner">
        <div className="footer-brand">
          <PrismLogo size={18} className="footer-logo" />
          <span>KAIO PRISM</span>
        </div>
        <p className="footer-copy">
          Built by{' '}
          <a href="https://github.com/BABTICH" target="_blank" rel="noopener noreferrer">
            @BABTICH
          </a>
          {' '}· MIT License ·{' '}
          <a href={REPO_URL} target="_blank" rel="noopener noreferrer">
            kaio-prism
          </a>
        </p>
      </div>
    </footer>
  );
}

/* ─── App ────────────────────────────────────────────────── */
export default function App() {
  useFadeUp();
  return (
    <>
      <Nav />
      <main>
        <HeroSection />
        <StatsStrip />
        <WhySection />
        <ArchSection />
        <DeepDiveSection />
        <PipelineSection />
        <PoweredBySection />
        <StackSection />
        <RoadmapSection />
        <CTASection />
      </main>
      <Footer />
    </>
  );
}
