import { useEffect, useState } from 'react';
import {
  ChevronDown,
  ArrowRight,
  Search,
  Shield,
  Layers,
  AlertTriangle,
  Waves,
  Ban,
  MessageSquare,
  Zap,
  CheckCircle2,
  FileText,
  Bot,
  Database,
  Globe,
  Cpu,
  Server,
  HardDrive,
  Check,
  Circle,
  Menu,
  X,
  Activity,
  Terminal,
  ExternalLink,
} from 'lucide-react';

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

function PrismLogo({ size = 20, className = "nav-logo", ...props }) {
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
import Prism from './components/Prism/Prism';
import './App.css';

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
    body: 'Semantic search returns similar chunks but misses exact terminology, technical codes, and proper nouns - the words that matter most.'
  },
  {
    icon: Waves,
    color: 'var(--cyan)',
    subtle: 'var(--cyan-subtle)',
    border: 'var(--cyan-border)',
    title: 'Conceptual misses',
    body: 'Keyword-only search fails at concept-level queries. Two documents can describe the same idea without sharing a single term.'
  },
  {
    icon: Ban,
    color: 'var(--accent)',
    subtle: 'var(--accent-light)',
    border: 'var(--accent-border)',
    title: 'No relevance gate',
    body: 'Without a corrective layer, every retrieved chunk - however irrelevant - is passed blindly to the model, producing hallucinated answers.'
  }
];

const LAYERS = [
  {
    num: '01',
    icon: Search,
    color: 'var(--cyan)',
    subtle: 'var(--cyan-subtle)',
    border: 'var(--cyan-border)',
    title: 'Hybrid Retrieval',
    subtitle: 'BM25 + Vector search, fused with RRF',
    body: 'Dense semantic search and sparse keyword matching run in parallel. Reciprocal Rank Fusion merges the ranked lists - capturing exact terms and conceptual meaning simultaneously.',
    tags: ['BM25', 'Vector Search', 'RRF Fusion', 'MongoDB Atlas']
  },
  {
    num: '02',
    icon: Shield,
    color: 'var(--green)',
    subtle: 'var(--green-subtle)',
    border: 'var(--green-border)',
    title: 'Corrective RAG',
    subtitle: 'Relevance gate before generation',
    body: 'A grader scores every retrieved chunk. Chunks below the confidence threshold are discarded. If none pass, PRISM returns a structured "source not found" - never a hallucinated answer.',
    tags: ['Relevance Grader', 'Confidence Scoring', 'Query Expansion', 'Fallback']
  },
  {
    num: '03',
    icon: Layers,
    color: 'var(--accent)',
    subtle: 'var(--accent-light)',
    border: 'var(--accent-border)',
    title: 'Parent-Child Chunking',
    subtitle: 'Decouple retrieval from generation context',
    body: 'Small child chunks are indexed for precision retrieval. When one matches, the full parent section is fetched and passed to the LLM - rich context, not isolated fragments.',
    tags: ['Child Chunks', 'Parent Sections', 'Full Context', 'Embeddings']
  }
];

const PIPELINE = [
  { icon: MessageSquare, label: 'User Query', sub: 'Rewrite / expand' },
  { icon: Zap, label: 'Hybrid Retrieval', sub: 'BM25 + Vector → RRF' },
  { icon: CheckCircle2, label: 'Corrective Gate', sub: 'Score each chunk' },
  { icon: FileText, label: 'Parent Fetch', sub: 'Full section context' },
  { icon: Bot, label: 'LLM Generation', sub: 'Grounded answer' },
];

const STACK = [
  { icon: Database, name: 'MongoDB Atlas', role: 'Hybrid Search' },
  { icon: Globe, name: 'OpenRouter', role: 'Embedding Model' },
  { icon: Cpu, name: 'NVIDIA Nemotron 3', role: 'Language Model' },
  { icon: Server, name: 'FastAPI', role: 'Backend API' },
  { icon: HardDrive, name: 'Redis', role: 'Cache Layer' },
];

const ROADMAP = [
  { done: true, text: 'Hybrid retrieval with RRF' },
  { done: true, text: 'Corrective relevance grader' },
  { done: true, text: 'Parent-child chunking' },
  { done: false, text: 'Agentic loop for multi-step queries' },
  { done: false, text: 'RAG-Fusion (multi-query variant)' },
  { done: false, text: 'Evaluation benchmarks - RAGAS integration' },
];

const PRODUCTION_PROJECTS = [
  {
    name: 'MedCore',
    url: 'http://medcore-three.vercel.app/',
    category: 'Medical Education & Residency Prep',
    description: 'Online platform for Moroccan medical students preparing residency exams. Built with AI-integrated tutoring, structured programs, and simulation exams. Uses PRISM RAG to power zero-hallucination medical literature search and grounded Q&A.',
    icon: Activity,
    // MedCore brand: violet/purple gradient, light background, modern sans-serif
    brandColor: '#7c3aed',
    brandBg: 'rgba(124, 58, 237, 0.08)',
    brandBorder: 'rgba(124, 58, 237, 0.22)',
    accentGlow: 'rgba(139, 92, 246, 0.15)',
    tags: ['Medical AI', 'Zero Hallucinations', 'Residency Prep', 'Exam Simulation']
  },
  {
    name: 'kaioken',
    url: 'https://kaioken.vercel.app/',
    category: 'Terminal AI Coding Assistant & Knowledge Engine',
    description: 'One Go binary, two faces: a chat agent that edits your repo behind diff approval, and a knowledge engine that turns any codebase into deep wikis, knowledge cards and skills. Uses PRISM RAG as the retrieval backbone.',
    icon: Terminal,
    // Kaioken brand: deep black bg, orange-to-red flame gradient, monospace
    brandColor: '#f97316',
    brandBg: 'rgba(249, 115, 22, 0.08)',
    brandBorder: 'rgba(249, 115, 22, 0.22)',
    accentGlow: 'rgba(239, 68, 68, 0.12)',
    tags: ['CLI Tool', 'Codebase Wikis', 'Knowledge Engine', 'Go Binary']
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
            <a
              href="https://github.com/babtix/PRISM_RAG"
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
        <a
          href="https://github.com/babtix/PRISM_RAG"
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
          scale={2.6}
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
        <p className="hero-eyebrow fade-up">Production-grade RAG architecture</p>
        <h1 className="hero-title fade-up" id="hero-heading">PRISM RAG</h1>
        <p className="hero-sub fade-up">
          Precision Retrieval with Intelligent Source Matching
        </p>
        <p className="hero-desc fade-up">
          A unified pipeline combining Hybrid Retrieval, Corrective RAG, and
          Parent-Child Chunking - built for domains where accuracy is non-negotiable.
        </p>
        <div className="hero-actions fade-up">
          <a href="#architecture" className="btn-primary" id="hero-explore-btn">
            Explore architecture
            <ArrowRight size={16} />
          </a>
          <a
            href="https://github.com/babtix/PRISM_RAG"
            target="_blank"
            rel="noopener noreferrer"
            className="btn-ghost"
            id="hero-github-btn"
          >
            <Github size={16} />
            View on GitHub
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
            <span className="stat-value">2×</span>
            <span className="stat-label">Retrieval modes fused</span>
          </div>
          <div className="stat">
            <span className="stat-value">3</span>
            <span className="stat-label">Pipeline layers</span>
          </div>
          <div className="stat">
            <span className="stat-value">0</span>
            <span className="stat-label">Hallucinations on miss</span>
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
            Most pipelines fail not because the model is weak - but because the
            retrieval layer is imprecise. PRISM addresses all three failure modes.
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
          <h2 id="arch-heading">Three layers, one pipeline</h2>
          <p className="section-sub">
            Each layer solves a distinct failure mode. Together they retrieve
            precisely, validate honestly, and generate with full context.
          </p>
        </header>

        <div className="arch-list">
          {LAYERS.map((layer, i) => {
            const Icon = layer.icon;
            return (
              <article
                key={layer.num}
                className="arch-row fade-up"
                style={{ transitionDelay: `${i * 0.12}s`, '--layer-accent': layer.color }}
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
          <h2 id="pipeline-heading">Query to answer</h2>
          <p className="section-sub">
            Every step is intentional - from raw input to a grounded, honest response.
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
            <p className="callout-title">When the corrective gate fails</p>
            <p>
              If no chunks pass the relevance threshold, PRISM returns a structured{' '}
              <code>source_not_found</code> response - never a hallucinated answer.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}

/* ─── Powered By / Deployments ───────────────────────────── */
function PoweredBySection() {
  const [m, k] = PRODUCTION_PROJECTS;
  return (
    <section className="section section-sep" id="powered-by" aria-labelledby="powered-by-heading">
      <div className="container">
        <header className="section-head fade-up">
          <h4>Production deployments</h4>
          <h2 id="powered-by-heading">Powered by PRISM RAG</h2>
          <p className="section-sub">
            Real-world applications relying on PRISM RAG for high-precision retrieval and hallucination-free generation.
          </p>
        </header>

        <div className="showcase-grid">

          {/* MedCore card - violet/purple brand identity */}
          <article
            className="showcase-card showcase-card--medcore fade-up"
            style={{
              '--card-color': m.brandColor,
              '--card-bg': m.brandBg,
              '--card-border': m.brandBorder,
              '--card-glow': m.accentGlow,
            }}
          >
            <div className="sc-inner">
              <div className="sc-header">
                <div className="sc-logo sc-logo--medcore">
                  <div className="sc-logo-icon" style={{ background: m.brandBg, border: `1px solid ${m.brandBorder}`, color: m.brandColor }}>
                    <Activity size={20} strokeWidth={2} />
                  </div>
                  <div>
                    <span className="sc-name">{m.name}</span>
                    <span className="sc-lang">fr</span>
                  </div>
                </div>
                <a href={m.url} target="_blank" rel="noopener noreferrer" className="sc-visit-btn sc-visit-btn--medcore" id="showcase-medcore-link">
                  Visit <ExternalLink size={12} strokeWidth={2} />
                </a>
              </div>

              <div className="sc-hero sc-hero--medcore">
                <div className="sc-hero-orb" />
                <p className="sc-tagline">
                  <span style={{ color: m.brandColor }}>Maîtrisez la Médecine.</span><br />
                  Propulsez votre Avenir.
                </p>
              </div>

              <p className="sc-desc">{m.description}</p>

              <div className="sc-footer">
                {m.tags.map(t => (
                  <span key={t} className="sc-tag sc-tag--medcore" style={{ borderColor: m.brandBorder, color: m.brandColor }}>
                    {t}
                  </span>
                ))}
              </div>
            </div>
          </article>

          {/* Kaioken card - terminal/flame brand identity */}
          <article
            className="showcase-card showcase-card--kaioken fade-up"
            style={{
              '--card-color': k.brandColor,
              '--card-bg': k.brandBg,
              '--card-border': k.brandBorder,
              '--card-glow': k.accentGlow,
              transitionDelay: '0.1s'
            }}
          >
            <div className="sc-inner">
              <div className="sc-header">
                <div className="sc-logo">
                  <div className="sc-logo-icon sc-logo-icon--kaioken" style={{ background: k.brandBg, border: `1px solid ${k.brandBorder}` }}>
                    <Terminal size={20} strokeWidth={1.75} style={{ color: k.brandColor }} />
                  </div>
                  <div>
                    <span className="sc-name sc-name--mono">{k.name}</span>
                    <span className="sc-lang sc-lang--go">go</span>
                  </div>
                </div>
                <a href={k.url} target="_blank" rel="noopener noreferrer" className="sc-visit-btn sc-visit-btn--kaioken" id="showcase-kaioken-link">
                  Visit <ExternalLink size={12} strokeWidth={2} />
                </a>
              </div>

              <div className="sc-hero sc-hero--kaioken">
                <div className="sc-terminal-dots">
                  <span /><span /><span />
                </div>
                <p className="sc-terminal-line">
                  <span className="sc-prompt">$</span> kaioken scan ./repo
                </p>
                <p className="sc-terminal-line sc-terminal-out" style={{ color: k.brandColor }}>
                  indexing 1,247 files — building knowledge graph...
                </p>
                <p className="sc-terminal-line sc-terminal-out" style={{ color: '#ef4444' }}>
                  PRISM RAG retrieval ready
                </p>
              </div>

              <p className="sc-desc">{k.description}</p>

              <div className="sc-footer">
                {k.tags.map(t => (
                  <span key={t} className="sc-tag sc-tag--kaioken" style={{ borderColor: k.brandBorder, color: k.brandColor }}>
                    {t}
                  </span>
                ))}
              </div>
            </div>
          </article>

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
            Stack-agnostic at the retrieval layer. Any vector database,
            embedding model, or LLM can be swapped in.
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
          <h2 id="roadmap-heading">What's next</h2>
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
          Clone the repo, set your environment variables, and have a
          production-grade retrieval pipeline running in minutes.
        </p>
        <div className="cta-code fade-up">
          <code>git clone https://github.com/babtix/PRISM_RAG.git</code>
        </div>
        <div className="hero-actions fade-up" style={{ justifyContent: 'center' }}>
          <a
            href="https://github.com/babtix/PRISM_RAG"
            target="_blank"
            rel="noopener noreferrer"
            className="btn-primary"
            id="cta-github-btn"
          >
            <Github size={16} />
            Clone on GitHub
          </a>
        </div>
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
          {' '}· MIT License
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
