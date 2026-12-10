import type { Metadata } from "next"

import cli from "@/lib/cli-reference.json"
import { SiteHeader } from "@/components/site/header"
import { REPO } from "@/components/site/github-mark"

export const metadata: Metadata = {
  title: "Docs · SmolVec",
  description:
    "Install SmolVec, point it at Chroma, Qdrant, pgvector, Pinecone or files, and learn every command, check and report it produces.",
}

type Param = (typeof cli.commands)[number]["params"][number]

const NAV = [
  { id: "overview", label: "Overview" },
  { id: "install", label: "Install" },
  { id: "quickstart", label: "Quickstart" },
  { id: "configuration", label: "Configuration" },
  { id: "sources", label: "Sources" },
  { id: "snapshots", label: "Snapshots and pre-flight" },
  { id: "checks", label: "The checks" },
  { id: "shrink", label: "Shrink" },
  { id: "reports", label: "Reports and fix files" },
  { id: "over-time", label: "Staleness and diff" },
  { id: "commands", label: "Command reference" },
  { id: "assistants", label: "Claude Code and MCP" },
  { id: "action", label: "GitHub Action" },
  { id: "exit-codes", label: "Exit codes" },
  { id: "safety", label: "Safety rules" },
]

/* ------------------------------------------------------------------ */
/*  Building blocks                                                    */
/* ------------------------------------------------------------------ */

function Code({ children, label }: { children: string; label?: string }) {
  return (
    <figure className="my-5">
      {label && <figcaption className="mb-2 font-mono text-[12px] text-white/40">{label}</figcaption>}
      <pre className="overflow-x-auto rounded-[10px] bg-[#0c0c0e] p-4 font-mono text-[13.5px] leading-[1.7] text-white/85 shadow-[0_0_0_1px_rgba(255,255,255,0.1)]">
        <code>{children}</code>
      </pre>
    </figure>
  )
}

function C({ children }: { children: React.ReactNode }) {
  return (
    <code className="rounded-[5px] bg-white/[0.08] px-1.5 py-0.5 font-mono text-[0.88em] text-white/90">
      {children}
    </code>
  )
}

function Section({ id, title, children }: { id: string; title: string; children: React.ReactNode }) {
  return (
    <section id={id} className="scroll-mt-24 border-t border-white/10 pt-12 pb-4 first:border-t-0 first:pt-0">
      <h2 className="text-[28px] leading-[1.2] font-semibold tracking-[-0.02em] text-white">
        <a href={`#${id}`} className="hover:text-white/80">
          {title}
        </a>
      </h2>
      <div className="mt-5 space-y-4 text-[16px] leading-[1.7] text-white/70 [&_strong]:font-semibold [&_strong]:text-white">
        {children}
      </div>
    </section>
  )
}

function H3({ id, children }: { id?: string; children: React.ReactNode }) {
  return (
    <h3 id={id} className="scroll-mt-24 pt-4 text-[19px] font-semibold tracking-[-0.01em] text-white">
      {children}
    </h3>
  )
}

function Table({ head, rows }: { head: string[]; rows: React.ReactNode[][] }) {
  return (
    <div className="my-5 overflow-x-auto rounded-[10px] shadow-[0_0_0_1px_rgba(255,255,255,0.1)]">
      <table className="w-full border-collapse text-left text-[14.5px]">
        <thead className="bg-white/[0.04] text-[13px] text-white/55">
          <tr>
            {head.map((h) => (
              <th key={h} scope="col" className="px-4 py-2.5 font-medium">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-white/[0.07]">
          {rows.map((r, i) => (
            <tr key={i} className="align-top">
              {r.map((cell, j) => (
                <td key={j} className="px-4 py-3 text-white/70">
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/* ------------------------------------------------------------------ */
/*  Command reference, from lib/cli-reference.json                     */
/* ------------------------------------------------------------------ */

function usage(name: string, params: Param[]) {
  const args = params.filter((p) => p.argument).map((p) => `<${(p.metavar ?? p.name).toLowerCase()}>`)
  const hasOptions = params.some((p) => !p.argument)
  return ["smolvec", name, ...args, hasOptions ? "[options]" : ""].filter(Boolean).join(" ")
}

function describeDefault(p: Param) {
  if (p.argument) return p.required ? "required" : ""
  if (p.kind === "flag") return p.default ? "on" : "off"
  if (p.default === null || p.default === undefined || p.default === "") return ""
  return String(p.default)
}

function range(p: { min: number | null; max: number | null }) {
  const { min, max } = p
  if (min === null && max === null) return ""
  if (min !== null && max !== null) return `${min} to ${max}`
  return min !== null ? `at least ${min}` : `at most ${max}`
}

function CommandReference() {
  return (
    <div className="space-y-10">
      {cli.commands.map((c) => (
        <div key={c.name} id={`cmd-${c.name}`} className="scroll-mt-24">
          <h3 className="font-mono text-[18px] font-semibold text-white">smolvec {c.name}</h3>
          <p className="mt-2">{c.help}</p>
          <Code>{usage(c.name, c.params)}</Code>
          {c.params.length > 0 && (
            <dl className="my-5 divide-y divide-white/[0.07] rounded-[10px] text-[14.5px] shadow-[0_0_0_1px_rgba(255,255,255,0.1)]">
              {c.params.map((p) => {
                const def = describeDefault(p)
                return (
                  <div key={p.name} className="grid gap-1.5 px-4 py-3 md:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)] md:gap-6">
                    <dt className="flex flex-wrap items-baseline gap-x-2 gap-y-1 font-mono text-[13.5px] text-white/90">
                      <span className="break-all">
                        {p.argument ? `<${(p.metavar ?? p.name).toLowerCase()}>` : p.flags.join(", ")}
                        {!p.argument && p.kind !== "flag" && (
                          <span className="text-white/40"> {p.kind.toUpperCase()}</span>
                        )}
                      </span>
                      {def && (
                        <span className="rounded bg-white/[0.06] px-1.5 py-0.5 text-[12px] text-white/55">
                          {p.argument ? def : `default: ${def}`}
                        </span>
                      )}
                    </dt>
                    <dd className="text-white/70">
                      {p.help}
                      {range(p) && <span className="text-white/40"> ({range(p)})</span>}
                    </dd>
                  </div>
                )
              })}
            </dl>
          )}
        </div>
      ))}
    </div>
  )
}

/* ------------------------------------------------------------------ */
/*  Page                                                               */
/* ------------------------------------------------------------------ */

export default function DocsPage() {
  return (
    <div className="min-h-dvh bg-black text-white">
      <SiteHeader current="/docs" />

      {/* Section links on small screens. */}
      <nav aria-label="Sections" className="border-b border-white/10 lg:hidden">
        <div className="mx-auto flex max-w-6xl gap-1 overflow-x-auto px-4 py-2 text-[13.5px]">
          {NAV.map((n) => (
            <a key={n.id} href={`#${n.id}`} className="shrink-0 rounded-md px-2.5 py-1.5 text-white/60 hover:text-white">
              {n.label}
            </a>
          ))}
        </div>
      </nav>

      <div className="mx-auto grid max-w-6xl gap-12 px-6 py-12 lg:grid-cols-[220px_minmax(0,1fr)]">
        <aside className="hidden lg:block">
          <nav aria-label="Sections" className="sticky top-24 space-y-0.5 text-[14px]">
            <p className="mb-3 text-[12px] font-medium tracking-[0.08em] text-white/40 uppercase">
              Docs · v{cli.version}
            </p>
            {NAV.map((n) => (
              <a key={n.id} href={`#${n.id}`} className="block rounded-md px-2.5 py-1.5 text-white/60 hover:bg-white/5 hover:text-white">
                {n.label}
              </a>
            ))}
          </nav>
        </aside>

        <main className="min-w-0 max-w-[760px] space-y-12">
          <div>
            <p className="text-[12px] font-medium tracking-[0.08em] text-lime uppercase">Documentation</p>
            <h1 className="mt-3 text-[40px] leading-[1.1] font-semibold tracking-[-0.025em] sm:text-[48px]">
              SmolVec docs
            </h1>
            <p className="mt-4 text-[17px] leading-relaxed text-white/60">
              Everything you need to run a checkup on your vector index: install, configure, run
              each command, and read what comes out.
            </p>
          </div>

          <Section id="overview" title="Overview">
            <p>
              SmolVec is a read-only checkup for the vector databases behind RAG apps. It copies your
              index into a local <strong>snapshot</strong>, runs its checks on that copy, and writes a
              report with the evidence for every finding. It never writes to your database: fixes come
              out as files you review and apply yourself.
            </p>
            <p>The typical loop:</p>
            <Code>{`smolvec snapshot          # copy the index (read-only)
smolvec check <snapshot>  # run every check, write the report
# review report.html and fixes/, apply what you agree with
smolvec diff <old> <new>  # after re-indexing: did it get better?`}</Code>
          </Section>

          <Section id="install" title="Install">
            <p>
              Python 3.10 or newer. The core install has no database clients; add the extra for your
              database:
            </p>
            <Code>{`pip install smolvec                 # files (.npy / .parquet / .jsonl) and the demo
pip install "smolvec[chroma]"       # or [qdrant], [pgvector], [pinecone]
uvx smolvec demo                    # run without installing (needs uv)`}</Code>
            <Table
              head={["Extra", "Adds"]}
              rows={[
                [<C key="a">chroma</C>, "Chroma (local folder or server)"],
                [<C key="a">qdrant</C>, "Qdrant (local mode or server)"],
                [<C key="a">pgvector</C>, "Postgres with pgvector, read-only transactions"],
                [<C key="a">pinecone</C>, "Pinecone serverless vector indexes"],
                [<C key="a">st</C>, "sentence-transformers, to re-embed with your model for the text checks"],
                [<C key="a">local</C>, "a small local LLM that writes each chunk's own question"],
                [<C key="a">gemini</C>, "Gemini as embedder or question writer (only if you allow it)"],
                [<C key="a">mcp</C>, "the MCP server for Claude Code, Claude Desktop, Cursor and others"],
              ]}
            />
          </Section>

          <Section id="quickstart" title="Quickstart">
            <H3>The demo, in about a minute</H3>
            <p>
              <C>smolvec demo</C> downloads a ready-made index (10 MB, checksum-verified): 5,183
              scientific abstracts from BEIR SciFact embedded with bge-small, with problems planted on
              purpose. It checks it and opens the report. Offline, download the zip from the
              release page and run <C>smolvec demo --from-file smolvec-demo-scifact-v1.zip</C>.
            </p>
            <H3>On your own index</H3>
            <Code>{`pip install "smolvec[chroma]"
smolvec init                      # writes smolvec.toml and keeps .smolvec/ out of git
# edit [source] in smolvec.toml
smolvec snapshot                  # read-only copy into .smolvec/snapshots/
smolvec check <snapshot-name> --open`}</Code>
            <p>
              The report lands in <C>.smolvec/reports/&lt;snapshot&gt;/</C>. Snapshots hold copies of
              your data, so <C>.smolvec/</C> always stays out of git.
            </p>
          </Section>

          <Section id="configuration" title="Configuration">
            <p>
              <C>smolvec init</C> writes this <C>smolvec.toml</C>. Command-line options override it.
            </p>
            <Code label="smolvec.toml">{cli.config_template}</Code>
            <H3>Secrets come only from environment variables</H3>
            <p>
              SmolVec never accepts a secret as a flag or a config value, and never prints, logs or
              stores one.
            </p>
            <Table
              head={["Variable", "Used for"]}
              rows={[
                [<C key="a">QDRANT_API_KEY</C>, "Qdrant Cloud or a secured Qdrant server"],
                [<C key="a">DATABASE_URL</C>, "the pgvector connection string"],
                [<C key="a">PINECONE_API_KEY</C>, "Pinecone"],
                [<C key="a">GEMINI_API_KEY</C>, "Gemini, only when allowed in [questions] allow_remote"],
              ]}
            />
          </Section>

          <Section id="sources" title="Sources">
            <Table
              head={["type", "Set in [source]", "Notes"]}
              rows={[
                [<C key="a">chroma</C>, <span key="b"><C>path</C> or <C>url</C>, <C>collection</C></span>, "Local folder or server."],
                [<C key="a">qdrant</C>, <span key="b"><C>url</C> or <C>path</C>, <C>collection</C>, <C>vector_name</C></span>, "Named vectors are supported. Key from QDRANT_API_KEY."],
                [<C key="a">pgvector</C>, <span key="b"><C>collection</C> (table), <C>vector_field</C>, <C>id_field</C></span>, "Connection from DATABASE_URL. Runs in read-only transactions; vector and halfvec columns both work."],
                [<C key="a">pinecone</C>, <span key="b"><C>collection</C> (index), <C>namespace</C></span>, "Serverless vector indexes. Reads cost read units: estimated first and capped by [pinecone] max_read_units. Document indexes (created with a schema) and pod-based indexes aren't supported yet: export to files."],
                [<C key="a">files</C>, <span key="b"><C>vectors</C>, <C>records</C>, <C>metric</C></span>, "A .npy matrix plus optional .parquet / .jsonl with id, text and metadata. The metric is required."],
              ]}
            />
            <p>
              Set <C>text_field</C> if chunk text is stored, <C>source_id_field</C> and{" "}
              <C>content_hash_field</C> for the staleness checks, and <C>id_field</C> if your chunk ids
              live in a payload field.
            </p>
          </Section>

          <Section id="snapshots" title="Snapshots and pre-flight">
            <p>
              Before reading anything, <C>smolvec snapshot</C> shows a <strong>pre-flight
              estimate</strong>: time, disk, memory, model downloads and, for Pinecone, read units. Large
              or costly runs ask first; <C>--yes</C> skips the question, but hard stops (not enough
              disk, over the Pinecone cap) still apply.
            </p>
            <p>
              <strong>full</strong> mode copies every vector. <strong>within</strong> mode copies a
              random sample, and every number it affects is labelled as a within-sample estimate.
              <C>mode = &quot;auto&quot;</C> picks by size; Pinecone defaults to within because reads
              cost money.
            </p>
          </Section>

          <Section id="checks" title="The checks">
            <p>
              <C>smolvec check</C> runs all of these. Every finding carries its evidence and a
              confidence level, and SmolVec would rather miss a problem than raise a false alarm.
            </p>
            <Table
              head={["Check", "What it looks for"]}
              rows={[
                ["Broken vectors", "NaN, infinite and all-zero vectors, and norm outliers."],
                ["Duplicates", "Exact and near copies (cosine at or above 0.98), with the rate and a 95% interval. --full-dedup lists every pair."],
                ["Hubs", "Chunks that appear in far more result lists than chance allows, and for unrelated questions."],
                ["Mixed model", "A block of vectors that looks like it came from another embedding model. Reported as possible, with the evidence."],
                ["Reachability", "Does each chunk's own question find it? Unreachable (not in the top 50) or crowded out (below the top 10), with likely causes."],
                ["Staleness", "With --manifest: orphan, stale and missing sources."],
                ["Shrink", "How far the index can be compressed and still return the same top-10."],
              ]}
            />
            <H3>Reachability and the embedder</H3>
            <p>
              The text checks re-embed questions with the model that built your index (
              <C>--embedder st:&lt;model&gt;</C>; e5, bge and nomic prefixes are applied
              automatically). First, the embedder must reproduce 20 stored vectors with a median
              cosine of at least 0.99, so a wrong model or prefix can&apos;t produce wrong numbers.
              Questions come from a small local LLM, Gemini (only if allowed), or the chunk&apos;s own
              sentences (free, labelled optimistic). <C>--embedder none</C> runs fully offline. With{" "}
              <C>--queries log.jsonl</C>, your real queries drive the hub and Shrink checks.
            </p>
          </Section>

          <Section id="shrink" title="Shrink">
            <p>
              Shrink tries fewer dimensions × float32, float16, int8 and binary × rescoring from a
              larger shortlist, and measures how many of each query&apos;s exact top-10 results every
              setting keeps. It recommends the cheapest setting that keeps 95% (
              <C>--target-overlap</C>), and writes config files for Qdrant, pgvector, FAISS or Pinecone
              into <C>fixes/</C>.
            </p>
            <p>
              When the queries are the chunks themselves (pseudo-queries) or the snapshot is a sample,
              the recommendation must clear the target plus 4 points, because both can flatter lossy
              settings. Pinecone stores float32 only, so for Pinecone only the dimension rows apply,
              and fewer dimensions means a new index.
            </p>
            <Code>{`smolvec shrink <snapshot> --target-overlap 0.95 --open`}</Code>
          </Section>

          <Section id="reports" title="Reports and fix files">
            <Table
              head={["File", "What it is"]}
              rows={[
                [<C key="a">report.html</C>, "One offline page: a status card per check, findings with evidence and short text previews, the Shrink chart."],
                [<C key="a">report.json</C>, "The same content, versioned (schema v1), for CI and tools."],
                [<C key="a">fixes/delete_ids.txt</C>, "Orphan chunks and the extra copies of chunks with identical text. High confidence only."],
                [<C key="a">fixes/reembed_ids.txt</C>, "Broken vectors and stale chunks. High confidence only."],
                [<C key="a">fixes/compression_config.*</C>, "Shrink settings for your database."],
              ]}
            />
            <p>
              Near-duplicates and hubs stay advice and never go into the fix lists. Use{" "}
              <C>--no-text</C> for a report without chunk text, or{" "}
              <C>smolvec report report.json --no-text --out shared/</C> for a copy to share.
            </p>
          </Section>

          <Section id="over-time" title="Staleness and diff">
            <Code>{`smolvec manifest ./docs --out manifest.json         # hash your source files
smolvec check <snapshot> --manifest manifest.json  # + orphan / stale / missing
smolvec diff <old> <new> --gate --markdown pr.md   # what changed; exit 1 if worse`}</Code>
            <p>
              <strong>Diff</strong> matches chunks by id (or by text after re-chunking) and reports
              added, removed and changed chunks, how far each shared chunk&apos;s top-10 moved, and new
              hubs, duplicates or broken vectors. If the embedding model changed, vector comparisons are
              skipped and shown as not measured. With <C>--gate</C> it exits 1 when a{" "}
              <C>[gate]</C> limit is crossed.
            </p>
          </Section>

          <Section id="commands" title="Command reference">
            <p>
              Generated from the CLI itself, so it matches <C>smolvec &lt;command&gt; --help</C> for
              version {cli.version}.
            </p>
            <CommandReference />
          </Section>

          <Section id="assistants" title="Claude Code and MCP">
            <Code label="Claude Code">{`/plugin marketplace add VedantPandhare/Smolvec
/plugin install smolvec@smolvec`}</Code>
            <p>
              The plugin runs the SmolVec MCP server and adds the <C>/index-checkup</C> and{" "}
              <C>/shrink</C> skills. For other MCP clients, run <C>smolvec mcp</C> over stdio (
              <C>pip install &quot;smolvec[mcp]&quot;</C>).
            </p>
            <Table
              head={["Tool", "What it does", "Needs confirm"]}
              rows={[
                [<C key="a">list_snapshots</C>, "Local snapshots, and whether each has a report", "no"],
                [<C key="a">take_snapshot</C>, "Reads the [source] from smolvec.toml into a snapshot", "yes"],
                [<C key="a">run_checkup</C>, "All checks; writes report.html, report.json and fixes/", "yes"],
                [<C key="a">recommend_compression</C>, "Shrink only", "yes"],
                [<C key="a">diff_snapshots</C>, "What changed between two snapshots, with the gate verdict", "yes"],
                [<C key="a">get_findings</C>, "Findings from the last checkup, most confident first", "no"],
                [<C key="a">explain_chunk</C>, "One chunk's findings, nearest neighbours and likely causes", "no"],
              ]}
            />
            <p>
              A costly tool called without <C>confirm=true</C> only returns its estimate. Remote models
              stay off unless <C>[questions] allow_remote = true</C> is in your config; no tool argument
              can turn them on. Findings reach the assistant as previews of at most 200 characters, or
              ids only with <C>include_text=false</C>.
            </p>
          </Section>

          <Section id="action" title="GitHub Action">
            <Code>{`- uses: VedantPandhare/Smolvec/action@v0.1.0
  with:
    snapshot-a: before
    snapshot-b: after
    comment: "true"        # needs permissions: pull-requests: write`}</Code>
            <p>
              It runs <C>smolvec diff --gate</C> on two snapshots, writes the summary to the job page
              and optionally a PR comment, and fails the job when a limit is crossed (
              <C>fail-on-gate: &quot;false&quot;</C> reports only). All inputs:{" "}
              <a className="text-lime underline-offset-4 hover:underline" href={`${REPO}/blob/main/action/README.md`}>
                action/README.md
              </a>
              .
            </p>
          </Section>

          <Section id="exit-codes" title="Exit codes">
            <Table
              head={["Code", "Meaning"]}
              rows={[
                [<C key="a">0</C>, "OK"],
                [<C key="a">1</C>, "A gate limit was crossed (diff --gate)"],
                [<C key="a">2</C>, "Usage or config error, or text-only checks requested and the embedder check failed"],
                [<C key="a">3</C>, "Could not read the source"],
                [<C key="a">4</C>, "Pre-flight hard stop: not enough disk, or over the Pinecone budget"],
              ]}
            />
          </Section>

          <Section id="safety" title="Safety rules">
            <ul className="list-disc space-y-2 pl-5 marker:text-white/30">
              <li><strong>Read-only.</strong> Adapters only read, and pgvector runs in read-only transactions.</li>
              <li><strong>Estimate first.</strong> Anything that costs time, disk, downloads or money is shown before it runs.</li>
              <li><strong>Secrets in your environment.</strong> Never flags, logs, reports or snapshots.</li>
              <li><strong>Remote only if you allow it.</strong> Gemini is used only with your explicit permission.</li>
              <li><strong>Evidence and confidence</strong> on every finding; only high-confidence findings reach the fix lists.</li>
            </ul>
          </Section>
        </main>
      </div>
    </div>
  )
}
