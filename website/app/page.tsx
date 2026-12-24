import Image from "next/image"
import Link from "next/link"
import { ArrowRight, ArrowUpRight, Ban, Copy, EyeOff, FileClock, Magnet, Shuffle, type LucideIcon } from "lucide-react"

import { CommandSimulation } from "@/components/command-simulation"
import { CopyCommand } from "@/components/copy-command"
import { HeroDither } from "@/components/dither-background"
import { FindingCard } from "@/components/finding-card"
import { REPO } from "@/components/site/github-mark"
import { SiteHeader } from "@/components/site/header"
import { ShrinkStats } from "@/components/shrink-stats"
import { SplitCube } from "@/components/split-cube"
import { UsageTabs } from "@/components/usage-tabs"

const FINDINGS: { icon: LucideIcon; title: string; body: string; goes: "Fix list" | "Advice" }[] = [
  {
    icon: Ban,
    title: "Broken vectors",
    body: "NaN, infinite, all-zero or oddly sized vectors that can never be found, or that match everything. Listed for re-embedding.",
    goes: "Fix list",
  },
  {
    icon: Copy,
    title: "Duplicates",
    body: "Exact and near copies that fill your top results with the same text. Extra copies of identical text go on the delete list; near copies stay advice.",
    goes: "Fix list",
  },
  {
    icon: Magnet,
    title: "Hubs",
    body: "Chunks that show up for unrelated questions and push the right answers out of the top 10.",
    goes: "Advice",
  },
  {
    icon: EyeOff,
    title: "Unreachable chunks",
    body: "Chunks their own questions can't find, with the likely cause: a hub, a duplicate, boilerplate or length.",
    goes: "Advice",
  },
  {
    icon: FileClock,
    title: "Stale and orphaned",
    body: "Chunks whose source file changed or was deleted, matched against a manifest of your documents.",
    goes: "Fix list",
  },
  {
    icon: Shuffle,
    title: "A second model",
    body: "A block of vectors that looks like it came from a different embedding model than the rest.",
    goes: "Advice",
  },
]

const WHY = [
  {
    title: "Indexes decay quietly",
    body: "Re-indexing leaves copies behind, deleted documents leave orphans, and a model upgrade leaves two kinds of vectors side by side. Nothing throws an error.",
  },
  {
    title: "Retrieval caps the answer",
    body: "If the right chunk never reaches the top results, the model can't use it, however good the prompt is.",
  },
  {
    title: "Nobody looks inside",
    body: "Dashboards show latency and cost. They don't show which chunks can no longer be found, or which ones crowd out the rest.",
  },
]

const SOURCES = ["Chroma", "Qdrant", "pgvector", "Pinecone", ".npy + Parquet / JSONL"]
const RUNS_IN = ["Terminal", "Claude Code", "Claude Desktop", "Cursor", "GitHub Actions"]

const DEMO = [
  { what: "Exact copies", found: "40 of 40" },
  { what: "Near-duplicates", found: "29 of 30" },
  { what: "Broken vectors", found: "8 of 8" },
  { what: "Second-model chunks", found: "300 of 300" },
  { what: "Orphaned, stale and missing sources", found: "50 of 50" },
]

const OUTPUTS = [
  { file: "report.html", body: "One offline page: a status card per check, every finding with its evidence and a short text preview, and the Shrink chart." },
  { file: "report.json", body: "The same content, versioned, for CI and your own tools. Use --no-text for a copy without chunk text." },
  { file: "fixes/", body: "delete_ids.txt and reembed_ids.txt with high-confidence ids only, plus compression settings for your database." },
]

const RULES = [
  {
    title: "Read-only",
    body: "Adapters only read. pgvector runs in read-only transactions. Fixes are files you review and apply yourself.",
  },
  {
    title: "Estimate first",
    body: "Time, disk, memory, downloads and Pinecone read units are shown before anything runs. Pinecone never passes your budget cap.",
  },
  {
    title: "Secrets stay in your environment",
    body: "API keys and connection strings come only from environment variables. They never reach flags, logs, reports or snapshots.",
  },
  {
    title: "Evidence, not alarms",
    body: "Every finding carries its evidence and a confidence level. SmolVec would rather miss a problem than raise a false one.",
  },
]

const FAQ = [
  {
    q: "Does SmolVec change my database?",
    a: "No. It only reads: it copies your index into a local snapshot and checks the copy. pgvector reads run in read-only transactions. Fixes come out as files, and you decide what to apply.",
  },
  {
    q: "Does my data leave my machine?",
    a: "Not unless you allow it. Everything runs locally. Remote models such as Gemini are used only when your config sets [questions] allow_remote = true; no assistant can turn that on for you.",
  },
  {
    q: "Do I need a GPU?",
    a: "No. SmolVec is built for an ordinary laptop CPU. The text checks use small local models, and --embedder none runs the vector-only checks with no model at all.",
  },
  {
    q: "What does it cost on Pinecone?",
    a: "Pinecone reads cost read units. SmolVec estimates them before reading, asks first, samples by default, and never goes past [pinecone] max_read_units.",
  },
  {
    q: "Which databases does it read?",
    a: "Chroma, Qdrant, pgvector, Pinecone serverless vector indexes, and plain files: a .npy matrix with optional Parquet or JSONL records. Pinecone document indexes are planned.",
  },
  {
    q: "How big an index can it check?",
    a: "Large indexes can be checked on a random sample (within mode). Every number that depends on the sample is labelled as an estimate in the report.",
  },
]

function SectionHeading({ eyebrow, title, children }: { eyebrow: string; title: React.ReactNode; children?: React.ReactNode }) {
  return (
    <div className="max-w-2xl">
      <p className="text-[12px] font-medium tracking-[0.08em] text-ember uppercase">{eyebrow}</p>
      <h2 className="mt-3 text-[32px] leading-[1.15] font-semibold tracking-[-0.02em] text-balance text-white sm:text-[40px]">
        {title}
      </h2>
      {children && <p className="mt-4 text-[17px] leading-relaxed text-pretty text-white/60">{children}</p>}
    </div>
  )
}

const panel = "rounded-2xl bg-surface/90 shadow-[0_0_0_1px_rgba(255,255,255,0.08)] backdrop-blur-[2px]"

export default function Home() {
  return (
    <main className="min-h-dvh text-white">
      <SiteHeader overlay />

      {/* Hero */}
      <div className="relative isolate">
      <HeroDither />
      <section className="mx-auto grid max-w-6xl items-center gap-6 px-6 pt-28 pb-10 lg:min-h-[760px] lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:pt-24 lg:pb-0">
        <div>
          <p className="inline-flex items-center gap-2 rounded-full bg-white/[0.06] px-3 py-1 text-[13px] text-white/70 shadow-[0_0_0_1px_rgba(255,255,255,0.1)]">
            <span aria-hidden className="size-1.5 rounded-full bg-ember" />
            v0.1.1 · open source · Apache-2.0
          </p>
          <h1 className="mt-6 text-[48px] leading-[1.02] font-semibold tracking-[-0.03em] text-balance sm:text-[68px]">
            Make every vector <span className="font-instrument font-normal text-ember italic">count.</span>
          </h1>
          <p className="mt-3 font-instrument text-[26px] text-white/70 italic sm:text-[30px]">The art of lean retrieval.</p>
          <p className="mt-6 max-w-[52ch] text-[17px] leading-relaxed text-pretty text-white/65">
            SmolVec checks the vector index behind your RAG app. It finds the broken, duplicate, stale
            and unreachable chunks, and shows how far the index can shrink without changing your
            results. Read-only, on your own machine.
          </p>
          <div className="mt-8 max-w-md">
            <CopyCommand command="pip install smolvec" />
          </div>
          <div className="mt-5 flex flex-wrap items-center gap-3">
            <Link
              href="/docs"
              className="inline-flex items-center gap-1.5 rounded-full bg-ember px-5 py-2.5 text-[15px] font-medium text-canvas transition-[filter,scale] duration-150 hover:brightness-110 active:scale-[0.97]"
            >
              Read the docs <ArrowRight className="size-4" aria-hidden />
            </Link>
            <a
              href="#how"
              className="inline-flex items-center rounded-full px-5 py-2.5 text-[15px] font-medium text-white shadow-[0_0_0_1px_rgba(255,255,255,0.16)] transition-colors hover:bg-white/[0.06]"
            >
              See how it works
            </a>
          </div>
          <p className="mt-5 text-[13.5px] text-white/45">
            Or run <code className="font-mono text-white/70">smolvec demo</code>: a full report on a sample index in about a minute.
          </p>
        </div>
        <SplitCube className="h-[400px] sm:h-[500px] lg:h-[640px]" />
      </section>
      </div>

      {/* Works with */}
      <section className="mx-auto max-w-6xl px-6 py-10">
        <div className={`${panel} grid gap-6 px-6 py-6 sm:grid-cols-2`}>
          {[
            { label: "Reads from", items: SOURCES },
            { label: "Runs in", items: RUNS_IN },
          ].map((row) => (
            <div key={row.label}>
              <p className="text-[12px] font-medium tracking-[0.08em] text-white/40 uppercase">{row.label}</p>
              <ul className="mt-3 flex flex-wrap gap-2">
                {row.items.map((it) => (
                  <li key={it} className="rounded-full bg-white/[0.05] px-3 py-1 text-[14px] text-white/80 shadow-[0_0_0_1px_rgba(255,255,255,0.07)]">
                    {it}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </section>

      {/* Why */}
      <section className="mx-auto max-w-6xl px-6 py-20 sm:py-24">
        <SectionHeading eyebrow="Why it matters" title="Your answers are only as good as what retrieval finds" />
        <ol className="mt-12 grid gap-4 md:grid-cols-3">
          {WHY.map((w, k) => (
            <li key={w.title} className={`${panel} p-6`}>
              <span className="font-mono text-[13px] text-ember tabular-nums">0{k + 1}</span>
              <h3 className="mt-3 text-[18px] font-semibold tracking-[-0.01em]">{w.title}</h3>
              <p className="mt-2 text-[15px] leading-relaxed text-white/55">{w.body}</p>
            </li>
          ))}
        </ol>
      </section>

      {/* How it works */}
      <section id="how" className="mx-auto max-w-6xl scroll-mt-8 px-6 py-20 sm:py-24">
        <SectionHeading eyebrow="How it works" title="Four steps, and your index is never touched">
          Your index is the cube. SmolVec copies it, checks the copy, works out how small it can get,
          and hands you the fixes as files.
        </SectionHeading>
        <div className="mt-12">
          <CommandSimulation />
        </div>
      </section>

      {/* What it finds */}
      <section id="finds" className="mx-auto max-w-6xl scroll-mt-8 px-6 py-20 sm:py-24">
        <SectionHeading eyebrow="What it finds" title="Problems that build up after the index is filled">
          Teams load chunks into Pinecone, Qdrant, Chroma or pgvector and rarely look inside again.
          Each finding comes with its evidence; only high-confidence ones reach the fix lists.
        </SectionHeading>
        <div className="mt-12 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {FINDINGS.map((f, k) => (
            <FindingCard key={f.title} index={k + 1} {...f} />
          ))}
        </div>
      </section>

      {/* Shrink */}
      <section id="shrink" className="mx-auto max-w-6xl scroll-mt-8 px-6 py-20 sm:py-24">
        <SectionHeading
          eyebrow="Shrink"
          title={
            <>
              Smaller index, <span className="font-instrument font-normal italic">same answers</span>
            </>
          }
        >
          SmolVec tries float16, int8, binary and fewer dimensions, and recommends the cheapest
          setting that still returns your current top-10 results. Measured on SciFact with
          nomic-embed-text: int8 kept every top-10 result at a quarter of the memory, while cutting
          dimensions lost results fast.
        </SectionHeading>
        <div className="mt-12">
          <ShrinkStats />
        </div>
        <p className="mt-4 text-[13px] text-white/40">
          BEIR SciFact, 5,183 abstracts. Memory, dimension and binary cards: nomic-embed-text, 768
          dimensions, real test queries; memory counts vectors only. Prefix card: e5-small-v2, whose
          prefixes SmolVec applies automatically. Drag across a card to see each setting.
        </p>
      </section>

      {/* Demo and outputs */}
      <section className="mx-auto max-w-6xl px-6 py-20 sm:py-24">
        <div className="grid items-start gap-12 lg:grid-cols-[1fr_1.1fr]">
          <SectionHeading eyebrow="Try it" title="A demo with problems planted on purpose">
            <code className="font-mono text-[15px] text-white/80">smolvec demo</code> downloads a
            10 MB index of 5,183 scientific abstracts with known problems hidden in it, checks it
            and opens the report. This is what it found.
          </SectionHeading>
          <dl className={`${panel} divide-y divide-white/10 overflow-clip`}>
            {DEMO.map((d) => (
              <div key={d.what} className="flex items-baseline justify-between gap-6 px-6 py-4">
                <dt className="text-[15px] text-white/65">{d.what}</dt>
                <dd className="font-mono text-[15px] text-white tabular-nums">{d.found}</dd>
              </div>
            ))}
            <p className="px-6 py-4 text-[13px] leading-relaxed text-white/40">
              The one missed near-duplicate is expected: the duplicate check samples its queries
              and says so in the report.
            </p>
          </dl>
        </div>
        <div className="mt-16 grid gap-4 md:grid-cols-3">
          {OUTPUTS.map((o) => (
            <div key={o.file} className={`${panel} p-6`}>
              <p className="font-mono text-[15px] text-ember">{o.file}</p>
              <p className="mt-2 text-[15px] leading-relaxed text-white/55">{o.body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Use */}
      <section id="use" className="mx-auto max-w-6xl scroll-mt-8 px-6 py-20 sm:py-24">
        <SectionHeading eyebrow="Use it your way" title="From the terminal, your assistant or CI" />
        <div className="mt-12">
          <UsageTabs />
        </div>
      </section>

      {/* Rules */}
      <section className="mx-auto max-w-6xl px-6 py-20 sm:py-24">
        <SectionHeading eyebrow="Ground rules" title="Built to be safe to point at production" />
        <div className="mt-12 grid gap-4 sm:grid-cols-2">
          {RULES.map((r) => (
            <div key={r.title} className={`${panel} p-6`}>
              <h3 className="text-[17px] font-semibold tracking-[-0.01em]">{r.title}</h3>
              <p className="mt-2 text-[15px] leading-relaxed text-white/55">{r.body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* FAQ */}
      <section className="mx-auto max-w-6xl px-6 py-20 sm:py-24">
        <div className="grid gap-10 lg:grid-cols-[1fr_1.4fr]">
          <SectionHeading eyebrow="Questions" title="Before you point it at your index" />
          <div className={`${panel} divide-y divide-white/[0.08]`}>
            {FAQ.map((f) => (
              <details key={f.q} className="group px-6 py-5">
                <summary className="flex cursor-pointer list-none items-center justify-between gap-6 text-[16px] font-medium text-white [&::-webkit-details-marker]:hidden">
                  {f.q}
                  <span aria-hidden className="text-[20px] leading-none text-white/40 transition-transform duration-200 group-open:rotate-45">
                    +
                  </span>
                </summary>
                <p className="mt-3 text-[15px] leading-relaxed text-white/60">{f.a}</p>
              </details>
            ))}
          </div>
        </div>
      </section>

      {/* Closing, with the maker */}
      <section className="mx-auto max-w-6xl px-6 py-20 sm:py-28">
        <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_300px]">
          <div className={`${panel} flex flex-col items-center justify-center px-6 py-14 text-center sm:px-12`}>
            <h2 className="text-[36px] leading-[1.1] font-semibold tracking-[-0.025em] text-balance sm:text-[48px]">
              Make every vector <span className="font-instrument font-normal text-ember italic">count.</span>
            </h2>
            <p className="mx-auto mt-4 max-w-[48ch] text-[17px] text-white/60">
              Install it, run the demo, then point it at your own index.
            </p>
            <div className="mx-auto mt-8 w-full max-w-md">
              <CopyCommand command="pip install smolvec" />
            </div>
            <Link href="/docs" className="mt-6 inline-flex items-center gap-1.5 text-[15px] text-white/80 hover:text-white">
              Read the docs <ArrowRight className="size-4" aria-hidden />
            </Link>
          </div>

          <figure className={`${panel} flex flex-col overflow-hidden p-2`}>
            <div className="relative aspect-square overflow-hidden rounded-[12px] bg-black">
              <Image src="/vedant.png" alt="Vedant Pandhare" fill unoptimized sizes="(max-width: 1024px) 100vw, 300px" className="object-cover" />
            </div>
            <figcaption className="flex flex-1 flex-col gap-4 px-3 pt-4 pb-3">
              <div>
                <p className="text-[12px] font-medium tracking-[0.08em] text-white/40 uppercase">Built by</p>
                <p className="mt-1 text-[18px] font-semibold tracking-[-0.01em]">Vedant Pandhare</p>
              </div>
              <a
                href="https://vedant.sparkstudio.co.in"
                target="_blank"
                rel="noopener noreferrer"
                className="mt-auto inline-flex items-center justify-center gap-1.5 rounded-full bg-ember px-4 py-2.5 text-[15px] font-medium text-canvas transition-[filter,scale] duration-150 hover:brightness-110 active:scale-[0.97]"
              >
                View my portfolio <ArrowUpRight className="size-4" aria-hidden />
              </a>
            </figcaption>
          </figure>
        </div>
      </section>

      <footer className="border-t border-white/10">
        <div className="mx-auto flex max-w-6xl flex-col gap-6 px-6 py-10 text-[14px] text-white/50 sm:flex-row sm:items-center sm:justify-between">
          <p>SmolVec · Apache-2.0 · Demo data: SciFact, CC BY-NC 2.0</p>
          <div className="flex flex-wrap gap-x-5 gap-y-2">
            <a className="inline-flex items-center gap-1 hover:text-white" href={REPO}>
              GitHub <ArrowUpRight className="size-3.5" aria-hidden />
            </a>
            <a className="inline-flex items-center gap-1 hover:text-white" href="https://pypi.org/project/smolvec/">
              PyPI <ArrowUpRight className="size-3.5" aria-hidden />
            </a>
            <a className="inline-flex items-center gap-1 hover:text-white" href={`${REPO}/blob/main/docs/mcp.md`}>
              MCP docs <ArrowUpRight className="size-3.5" aria-hidden />
            </a>
            <a className="inline-flex items-center gap-1 hover:text-white" href={`${REPO}/blob/main/action/README.md`}>
              GitHub Action <ArrowUpRight className="size-3.5" aria-hidden />
            </a>
          </div>
        </div>
      </footer>
    </main>
  )
}
