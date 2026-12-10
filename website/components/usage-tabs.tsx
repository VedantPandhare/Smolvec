"use client"

import * as React from "react"
import { AnimatePresence, motion } from "motion/react"
import { Check, Copy, GitPullRequest, Plug, Sparkles, SquareTerminal, type LucideIcon } from "lucide-react"

import { cn } from "@/lib/utils"

type Tab = {
  id: string
  label: string
  sub: string
  icon: LucideIcon
  file: string
  code: string
  points: string[]
}

const TABS: Tab[] = [
  {
    id: "cli",
    label: "Command line",
    sub: "pip install, then four commands",
    icon: SquareTerminal,
    file: "terminal",
    code: `pip install "smolvec[chroma]"   # or [qdrant], [pgvector], [pinecone]
smolvec init                    # writes smolvec.toml; point [source] at your index
smolvec snapshot                # read-only copy into .smolvec/
smolvec check --open            # report.html, report.json and fix lists`,
    points: [
      "Every command shows its pre-flight estimate before it reads anything.",
      "The report is one offline page that opens in your browser.",
      "Exit codes for scripts: 0 ok, 1 gate, 2 config, 3 source, 4 pre-flight stop.",
    ],
  },
  {
    id: "claude",
    label: "Claude Code",
    sub: "a plugin with skills and tools",
    icon: Sparkles,
    file: "claude code",
    code: `/plugin marketplace add VedantPandhare/Smolvec
/plugin install smolvec@smolvec

> Check my Chroma collection "docs" with smolvec`,
    points: [
      "Adds the MCP server plus the /index-checkup and /shrink skills.",
      "Costly steps return an estimate and wait for your yes.",
      "Ask in plain words: the assistant picks the right tool.",
    ],
  },
  {
    id: "mcp",
    label: "Other MCP clients",
    sub: "Claude Desktop, Cursor and more",
    icon: Plug,
    file: "mcp config (json)",
    code: `{
  "mcpServers": {
    "smolvec": {
      "command": "uvx",
      "args": ["--from", "smolvec[mcp]", "smolvec", "mcp"]
    }
  }
}`,
    points: [
      "Runs over stdio with uvx; there is nothing to host.",
      "Findings reach the assistant as short previews, or ids only.",
      "Secrets stay in your environment, never in tool arguments.",
    ],
  },
  {
    id: "action",
    label: "GitHub Action",
    sub: "fail the build when it got worse",
    icon: GitPullRequest,
    file: ".github/workflows/index.yml",
    code: `- uses: VedantPandhare/Smolvec/action@v0.1.0
  with:
    snapshot-a: before
    snapshot-b: after
    comment: "true"      # summary as a PR comment`,
    points: [
      "Runs smolvec diff --gate on a snapshot from before and after re-indexing.",
      "Writes a summary to the job page, and optionally a PR comment.",
      'Set fail-on-gate: "false" to report without failing the job.',
    ],
  },
]

/** Light highlighting: comments dimmed, the leading command in the accent. */
function Line({ text }: { text: string }) {
  const hash = text.indexOf("#")
  const body = hash >= 0 ? text.slice(0, hash) : text
  const comment = hash >= 0 ? text.slice(hash) : ""
  const m = body.match(/^(\s*)(pip|smolvec|\/plugin|- uses:)(.*)$/)
  return (
    <span className="block">
      {m ? (
        <>
          {m[1]}
          <span className="text-[#f6a582]">{m[2]}</span>
          <span className="text-white/85">{m[3]}</span>
        </>
      ) : (
        <span className={body.startsWith(">") ? "text-white" : "text-white/80"}>{body}</span>
      )}
      {comment && <span className="text-white/35">{comment}</span>}
      {!text && " "}
    </span>
  )
}

function CopyButton({ text }: { text: string }) {
  const [done, setDone] = React.useState(false)
  return (
    <button
      type="button"
      onClick={async () => {
        await navigator.clipboard.writeText(text)
        setDone(true)
        window.setTimeout(() => setDone(false), 1500)
      }}
      aria-label={done ? "Copied" : "Copy code"}
      className="grid size-7 place-items-center rounded-md text-white/45 transition-colors hover:bg-white/10 hover:text-white"
    >
      {done ? <Check className="size-3.5 text-ember" /> : <Copy className="size-3.5" />}
    </button>
  )
}

export function UsageTabs() {
  const [active, setActive] = React.useState(TABS[0].id)
  const refs = React.useRef<(HTMLButtonElement | null)[]>([])
  const tab = TABS.find((t) => t.id === active) ?? TABS[0]

  const onKey = (e: React.KeyboardEvent, i: number) => {
    const fwd = e.key === "ArrowRight" || e.key === "ArrowDown"
    const back = e.key === "ArrowLeft" || e.key === "ArrowUp"
    if (!fwd && !back) return
    e.preventDefault()
    const next = (i + (fwd ? 1 : -1) + TABS.length) % TABS.length
    setActive(TABS[next].id)
    refs.current[next]?.focus()
  }

  return (
    <div className="rounded-[30px] bg-white/[0.07] p-2 shadow-[0_0_0_1px_rgba(255,255,255,0.06)]">
      <div className="grid gap-2 rounded-[24px] bg-inset p-2 lg:grid-cols-[300px_minmax(0,1fr)]">
        <div role="tablist" aria-label="Ways to run SmolVec" aria-orientation="vertical" className="flex gap-1.5 overflow-x-auto p-1 lg:flex-col">
          {TABS.map((t, i) => {
            const on = t.id === active
            const Icon = t.icon
            return (
              <button
                key={t.id}
                ref={(el) => {
                  refs.current[i] = el
                }}
                role="tab"
                id={`tab-${t.id}`}
                aria-selected={on}
                aria-controls={`panel-${t.id}`}
                tabIndex={on ? 0 : -1}
                onClick={() => setActive(t.id)}
                onKeyDown={(e) => onKey(e, i)}
                className={cn(
                  "group flex shrink-0 items-center gap-3 rounded-[16px] px-3 py-3 text-left transition-[background-color,box-shadow] duration-200 focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-ember",
                  on ? "bg-white/[0.07] shadow-[0_0_0_1px_rgba(255,255,255,0.08)]" : "hover:bg-white/[0.04]",
                )}
              >
                <span
                  className={cn(
                    "grid size-10 shrink-0 place-items-center rounded-[12px] transition-colors duration-200",
                    on ? "bg-ember text-canvas" : "bg-white/[0.06] text-white/60 group-hover:text-white/85",
                  )}
                >
                  <Icon className="size-5" strokeWidth={1.75} aria-hidden />
                </span>
                <span className="min-w-0">
                  <span className={cn("block text-[15px] font-medium", on ? "text-white" : "text-white/70")}>{t.label}</span>
                  <span className="hidden text-[13px] text-white/40 lg:block">{t.sub}</span>
                </span>
              </button>
            )
          })}
        </div>

        <div role="tabpanel" id={`panel-${tab.id}`} aria-labelledby={`tab-${tab.id}`} className="min-w-0 rounded-[18px] bg-black/30 shadow-[0_0_0_1px_rgba(255,255,255,0.07)]">
          <div className="flex items-center gap-3 border-b border-white/[0.07] px-4 py-2.5">
            <span className="flex gap-1.5" aria-hidden>
              <span className="size-2.5 rounded-full bg-white/10" />
              <span className="size-2.5 rounded-full bg-white/10" />
              <span className="size-2.5 rounded-full bg-white/10" />
            </span>
            <span className="flex-1 truncate text-center font-mono text-[12px] text-white/40">{tab.file}</span>
            <CopyButton text={tab.code} />
          </div>
          <AnimatePresence mode="wait" initial={false}>
            <motion.div
              key={tab.id}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.22, ease: [0.23, 1, 0.32, 1] }}
            >
              <pre className="overflow-x-auto px-5 py-5 font-mono text-[13.5px] leading-[1.8]">
                <code>
                  {tab.code.split("\n").map((line, k) => (
                    <Line key={k} text={line} />
                  ))}
                </code>
              </pre>
              <ul className="grid gap-3 border-t border-white/[0.07] px-5 py-5 sm:grid-cols-3">
                {tab.points.map((p) => (
                  <li key={p} className="flex gap-2.5 text-[14px] leading-relaxed text-white/60">
                    <span aria-hidden className="mt-[9px] size-1.5 shrink-0 rounded-full bg-ember" />
                    {p}
                  </li>
                ))}
              </ul>
            </motion.div>
          </AnimatePresence>
        </div>
      </div>
    </div>
  )
}
