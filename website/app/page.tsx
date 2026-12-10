import {
  ArrowUpRight,
  Ban,
  Copy,
  EyeOff,
  FileClock,
  Magnet,
  Shuffle,
} from "lucide-react"

import { CopyCommand } from "@/components/copy-command"
import { HalftoneCube } from "@/components/halftone-cube"
import { ShrinkStats } from "@/components/shrink-stats"
import { UsageTabs } from "@/components/usage-tabs"

const REPO = "https://github.com/VedantPandhare/Smolvec"

function GithubMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" fill="currentColor" aria-hidden className={className}>
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  )
}

const FINDINGS = [
  {
    icon: Ban,
    title: "Broken vectors",
    body: "NaN, infinite, all-zero or oddly sized vectors that can never be found, or that match everything.",
  },
  {
    icon: Copy,
    title: "Duplicates",
    body: "Exact and near copies that fill your top results with the same text, with the rate and a 95% interval.",
  },
  {
    icon: Magnet,
    title: "Hubs",
    body: "Chunks that show up for unrelated questions and push the right answers out of the top 10.",
  },
  {
    icon: EyeOff,
    title: "Unreachable chunks",
    body: "Chunks their own questions can't find, with the likely cause: a hub, a duplicate, boilerplate or length.",
  },
  {
    icon: FileClock,
    title: "Stale and orphaned",
    body: "Chunks whose source file changed or was deleted, matched against a manifest of your documents.",
  },
  {
    icon: Shuffle,
    title: "A second model",
    body: "A block of vectors that looks like it came from a different embedding model than the rest.",
  },
]

const DEMO = [
  { what: "Exact copies", found: "40 of 40" },
  { what: "Near-duplicates", found: "29 of 30" },
  { what: "Broken vectors", found: "8 of 8" },
  { what: "Second-model chunks", found: "300 of 300" },
  { what: "Orphaned, stale and missing sources", found: "50 of 50" },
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

function SectionHeading({ eyebrow, title, children }: { eyebrow: string; title: React.ReactNode; children?: React.ReactNode }) {
  return (
    <div className="max-w-2xl">
      <p className="text-[12px] font-medium tracking-[0.08em] text-lime uppercase">{eyebrow}</p>
      <h2 className="mt-3 text-[32px] leading-[1.15] font-semibold tracking-[-0.02em] text-balance text-white sm:text-[40px]">
        {title}
      </h2>
      {children && <p className="mt-4 text-[17px] leading-relaxed text-pretty text-white/60">{children}</p>}
    </div>
  )
}

export default function Home() {
  return (
    <main className="min-h-dvh bg-black text-white">
      <header className="absolute inset-x-0 top-0 z-20">
        <nav className="mx-auto flex max-w-6xl items-center justify-between px-6 py-5">
          <a href="#" className="flex items-center gap-2 text-[15px] font-semibold tracking-[-0.01em]">
            <span aria-hidden className="grid size-6 place-items-center rounded-[6px] bg-white text-[11px] font-bold text-black">
              sv
            </span>
            SmolVec
          </a>
          <div className="flex items-center gap-1 text-[14px] text-white/65">
            <a href="#finds" className="hidden rounded-md px-3 py-2 hover:text-white sm:block">
              What it finds
            </a>
            <a href="#shrink" className="hidden rounded-md px-3 py-2 hover:text-white sm:block">
              Shrink
            </a>
            <a href="#use" className="hidden rounded-md px-3 py-2 hover:text-white sm:block">
              Use it
            </a>
            <a
              href={REPO}
              className="ml-2 inline-flex items-center gap-1.5 rounded-[8px] bg-white/10 px-3 py-2 text-white shadow-[0_0_0_1px_rgba(255,255,255,0.12)] hover:bg-white/15"
            >
              <GithubMark className="size-4" />
              GitHub
            </a>
          </div>
        </nav>
      </header>

      <HalftoneCube dotSize={7} focusY={0.77} size={0.13} className="min-h-[980px] sm:min-h-[1040px]">
        <div className="pointer-events-none absolute inset-x-0 bottom-0 -z-0 h-40 bg-gradient-to-b from-transparent to-black" />
        <div className="relative mx-auto max-w-3xl px-6 pt-32 text-center sm:pt-36">
          <p className="inline-flex items-center gap-2 rounded-full bg-white/[0.06] px-3 py-1 text-[13px] text-white/70 shadow-[0_0_0_1px_rgba(255,255,255,0.1)]">
            <span aria-hidden className="size-1.5 rounded-full bg-lime" />
            v0.1.0 · open source · Apache-2.0
          </p>
          <h1 className="mt-6 text-[44px] leading-[1.05] font-semibold tracking-[-0.025em] text-balance sm:text-[64px]">
            A checkup for your <span className="font-instrument font-normal italic">vector index</span>.
          </h1>
          <p className="mx-auto mt-5 max-w-[58ch] text-[17px] leading-relaxed text-pretty text-white/65 sm:text-[18px]">
            SmolVec finds the broken, duplicate, stale and unreachable chunks in your RAG index, and
            shows how far it can shrink without changing your results. Read-only, on your own
            machine.
          </p>
          <div className="pointer-events-auto mx-auto mt-8 flex max-w-md flex-col gap-3">
            <CopyCommand command="pip install smolvec" />
            <p className="text-[13.5px] text-white/45">
              Then <code className="font-mono text-white/70">smolvec demo</code>: a full report on a
              sample index in about a minute.
            </p>
          </div>
        </div>
      </HalftoneCube>

      <section id="finds" className="mx-auto max-w-6xl scroll-mt-8 px-6 py-20 sm:py-24">
        <SectionHeading eyebrow="What it finds" title="Problems that build up after the index is filled">
          Teams load chunks into Pinecone, Qdrant, Chroma or pgvector and rarely look inside again.
          SmolVec copies the index, checks it, and explains each finding with its evidence.
        </SectionHeading>
        <div className="mt-12 grid gap-px overflow-clip rounded-2xl bg-white/10 shadow-[0_0_0_1px_rgba(255,255,255,0.1)] sm:grid-cols-2 lg:grid-cols-3">
          {FINDINGS.map(({ icon: Icon, title, body }) => (
            <div key={title} className="bg-[#09090b] p-6">
              <Icon className="size-5 text-lime" strokeWidth={1.75} aria-hidden />
              <h3 className="mt-4 text-[17px] font-semibold tracking-[-0.01em]">{title}</h3>
              <p className="mt-2 text-[15px] leading-relaxed text-white/55">{body}</p>
            </div>
          ))}
        </div>
      </section>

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
          BEIR SciFact, 5,183 abstracts, 768 dimensions. Memory counts vectors only. Drag across a
          card to see each setting.
        </p>
      </section>

      <section className="mx-auto max-w-6xl px-6 py-20 sm:py-24">
        <div className="grid items-start gap-12 lg:grid-cols-[1fr_1.1fr]">
          <SectionHeading eyebrow="Try it" title="A demo with problems planted on purpose">
            <code className="font-mono text-[15px] text-white/80">smolvec demo</code> downloads a
            10 MB index of 5,183 scientific abstracts with known problems hidden in it, checks it
            and opens the report. This is what it found.
          </SectionHeading>
          <dl className="divide-y divide-white/10 overflow-clip rounded-2xl bg-[#09090b] shadow-[0_0_0_1px_rgba(255,255,255,0.1)]">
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
      </section>

      <section id="use" className="mx-auto max-w-6xl scroll-mt-8 px-6 py-20 sm:py-24">
        <SectionHeading eyebrow="Use it your way" title="From the terminal, your assistant or CI" />
        <div className="mt-12">
          <UsageTabs />
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-6 py-20 sm:py-24">
        <SectionHeading eyebrow="Ground rules" title="Built to be safe to point at production" />
        <div className="mt-12 grid gap-4 sm:grid-cols-2">
          {RULES.map((r) => (
            <div key={r.title} className="rounded-2xl bg-[#09090b] p-6 shadow-[0_0_0_1px_rgba(255,255,255,0.1)]">
              <h3 className="text-[17px] font-semibold tracking-[-0.01em]">{r.title}</h3>
              <p className="mt-2 text-[15px] leading-relaxed text-white/55">{r.body}</p>
            </div>
          ))}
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
