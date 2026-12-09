import { useEffect, useState } from 'react';
import {
  ChevronDown,
  ArrowRight,
  Search,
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
import Prism from './components/Prism/Prism';
import medosaShot from './assets/medosa-app.png';
import kaiokenShot from './assets/kaioken-app.png';
import './App.css';

const REPO_URL = 'https://github.com/BABTICH/kaio-rag';
const LIVE_URL = 'https://prism-rag-kaio.vercel.app/';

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

const LAYERS = [
  {
    num: '01',
    icon: Layers,
    color: 'var(--cyan)',
    subtle: 'var(--cyan-subtle)',
    border: 'var(--cyan-border)',
    title: 'Structure-aware ingestion',
    subtitle: 'Parents for context, children for search',
    body: 'Markdown headings, paragraphs, tables, and code fences build a real section tree. Parents keep the full passage the model reads; children are small overlapping windows that get embedded. Every chunk carries its section path, so a citation points somewhere a reader can find.',
    tags: ['PDF / MD / TXT', 'Parent-Child Chunks', 'Section Paths', 'SHA-256 Dedup']
  },
  {
    num: '02',
    icon: Search,
    color: 'var(--cyan)',
    subtle: 'var(--cyan-subtle)',
    border: 'var(--cyan-border)',
    title: 'Hybrid retrieval',
    subtitle: 'pgvector HNSW + PostgreSQL full text, fused with RRF',
    body: 'Vector search and a language-aware lexical index run over the same corpus. Reciprocal Rank Fusion merges both ranked lists without score normalization, so exact terms and conceptual matches both survive.',
    tags: ['pgvector', 'french_unaccent', 'RRF k=60', 'Scope Filters']
  },
  {
    num: '03',
    icon: Zap,
    color: 'var(--accent)',
    subtle: 'var(--accent-light)',
    border: 'var(--accent-border)',
    title: 'Cross-encoder rerank',
    subtitle: 'A second, slower opinion on every candidate',
    body: 'A dedicated reranker rescores candidates against the question, with a chat-based judge as the fallback. Every score carries an explicit scale, 0 to 1 or 0 to 10, so a threshold is never applied to the wrong range.',
    tags: ['Cohere Rerank', 'LLM Judge', 'Scale Aware', 'Fusion Fallback']
  },
  {
    num: '04',
    icon: Shield,
    color: 'var(--green)',
    subtle: 'var(--green-subtle)',
    border: 'var(--green-border)',
    title: 'Abstain gate',
    subtitle: 'Fail closed before generation',
    body: 'If the best candidate falls below the relevance floor, the pipeline returns a structured abstention and never calls the generator. A missing answer is reported as missing, not filled in from general knowledge.',
    tags: ['Relevance Floor', 'Fail Closed', 'No Generation on Miss', 'Traceable Gate']
  },
  {
    num: '05',
    icon: ShieldCheck,
    color: 'var(--green)',
    subtle: 'var(--green-subtle)',
    border: 'var(--green-border)',
    title: 'Cited generation + verification',
    subtitle: 'Every claim checked against the passage it cites',
    body: 'The generator must end every factual sentence with a [cN] marker. A separate non-reasoning verifier splits the answer into atomic claims and checks each one against its cited passage. One repair pass may remove unsupported claims; if anything still fails, the whole answer is dropped.',
    tags: ['[cN] Citations', 'Independent Verifier', 'Repair Once', 'Abstain on Failure']
  }
];

const PIPELINE = [
  { icon: MessageSquare, label: 'User Query', sub: 'Scoped or global' },
  { icon: Zap, label: 'Hybrid Retrieval', sub: 'Vector + FTS → RRF' },
  { icon: Search, label: 'Rerank', sub: 'Score every candidate' },
  { icon: Shield, label: 'Abstain Gate', sub: 'Floor or refuse' },
  { icon: Bot, label: 'Cited Generation', sub: '[cN] on every claim' },
  { icon: ShieldCheck, label: 'Verify + Repair', sub: 'Unsupported → abstain' },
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
    description: 'The all-in-one study platform for Moroccan medical students preparing the residency exam. Structured programs, AI tutoring, simulation exams, and PRISM RAG behind grounded course search and cited answers.',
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
    description: 'A terminal AI coding agent and knowledge engine. Deterministic AST indexing turns a repository into cited wikis, knowledge cards, and skills. PRISM RAG supplies the retrieval and grounding layer behind its answers.',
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
            <span className="nav-name">PRISM</span>
            <span className="nav-tag">RAG</span>
          </a>

          <div className="nav-links">
            <a href="#why" className="nav-link">Why</a>
            <a href="#architecture" className="nav-link">Architecture</a>
            <a href="#pipeline" className="nav-link">Pipeline</a>
            <a href="#powered-by" className="nav-link">Projects</a>
            <a href="#stack" className="nav-link">Stack</a>
            <a
              href={LIVE_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="nav-live"
              id="nav-live-btn"
            >
              <ExternalLink size={14} />
              Live
            </a>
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
        <a href="#pipeline" className="mobile-menu-link" onClick={() => setIsOpen(false)}>Pipeline</a>
        <a href="#powered-by" className="mobile-menu-link" onClick={() => setIsOpen(false)}>Projects</a>
        <a href="#stack" className="mobile-menu-link" onClick={() => setIsOpen(false)}>Stack</a>
        <a
          href={LIVE_URL}
          target="_blank"
          rel="noopener noreferrer"
          className="mobile-menu-link"
          onClick={() => setIsOpen(false)}
        >
          Live deployment
        </a>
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
      <div className="hero-canvas" aria-hidden="true">
        <Prism
          animationType="3drotate"
          timeScale={0.6}
          height={3.6}
          baseWidth={5.6}
          scale={2}
          hueShift={0}
          colorFrequency={0.85}
          noise={0}
          glow={1}
          bloom={1.6}
          suspendWhenOffscreen={true}
          transparent={true}
        />
      </div>

      <div className="hero-veil" aria-hidden="true" />

      <div className="hero-body">
        <p className="hero-eyebrow fade-up">Fail-closed RAG architecture</p>
        <h1 className="hero-title fade-up" id="hero-heading">PRISM RAG</h1>
        <p className="hero-sub fade-up">
          Precision Retrieval with Intelligent Source Matching
        </p>
        <p className="hero-desc fade-up">
          Structure-aware ingestion, hybrid retrieval, an abstain gate, and an
          independent claim verifier. Built for domains where a wrong answer is
          worse than no answer.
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
          <a
            href={LIVE_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="btn-ghost"
            id="hero-live-btn"
          >
            <ExternalLink size={16} />
            Live deployment
          </a>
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
          <div className="stat">
            <span className="stat-value">2</span>
            <span className="stat-label">Retrieval arms fused</span>
          </div>
          <div className="stat">
            <span className="stat-value">5</span>
            <span className="stat-label">Pipeline layers</span>
          </div>
          <div className="stat">
            <span className="stat-value">1</span>
            <span className="stat-label">Independent verifier</span>
          </div>
          <div className="stat">
            <span className="stat-value">0</span>
            <span className="stat-label">Unchecked claims shipped</span>
          </div>
          <div className="stat">
            <span className="stat-value">MIT</span>
            <span className="stat-label">Open source license</span>
          </div>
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
            PRISM addresses all three failure modes.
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
          <h2 id="arch-heading">Five layers, one fail-closed pipeline</h2>
          <p className="section-sub">
            Each layer removes a distinct way an answer can go wrong. Retrieval is
            fused, reranked, gated, cited, and independently verified before any
            text reaches the caller.
          </p>
        </header>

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
          <h4>End-to-end flow</h4>
          <h2 id="pipeline-heading">Query to verified answer</h2>
          <p className="section-sub">
            Every stage has a refusal path. The pipeline is allowed to say "not in
            the corpus" at two different points, and both are recorded.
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
              If no chunk passes the relevance floor, PRISM returns an abstention
              before generation. If generated claims fail verification after one
              repair pass, the answer is dropped. Both cases return{' '}
              <code>answer: null</code> with the gate that refused.
            </p>
          </div>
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
          <h2 id="powered-by-heading">Powered by PRISM RAG</h2>
          <p className="section-sub">
            Real products using PRISM RAG for precise retrieval and grounded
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
          <code>git clone https://github.com/BABTICH/kaio-rag.git</code>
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
          Live at <a href={LIVE_URL} target="_blank" rel="noopener noreferrer">prism-rag-kaio.vercel.app</a>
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
          <span>PRISM RAG</span>
        </div>
        <p className="footer-copy">
          Built by{' '}
          <a href="https://github.com/babtix" target="_blank" rel="noopener noreferrer">
            @babtix
          </a>
          {' '}· MIT License ·{' '}
          <a href={REPO_URL} target="_blank" rel="noopener noreferrer">
            kaio-rag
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
