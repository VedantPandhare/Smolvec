"use client"

import * as React from "react"
import { cn } from "@/lib/utils"

const TABS = [
  {
    id: "cli",
    label: "Command line",
    note: "Works with Chroma, Qdrant, pgvector, Pinecone or plain .npy files. Nothing is written to your database.",
    code: `pip install "smolvec[chroma]"  # or [qdrant], [pgvector], [pinecone]
smolvec init                   # writes smolvec.toml; point [source] at your index
smolvec snapshot               # read-only copy into .smolvec/
smolvec check --open           # report.html, report.json and fix lists`,
  },
  {
    id: "claude",
    label: "Claude Code",
    note: "The plugin adds the MCP server and the /index-checkup and /shrink skills. Costly steps show an estimate and wait for your yes.",
    code: `/plugin marketplace add VedantPandhare/Smolvec
/plugin install smolvec@smolvec

> Check my Chroma collection "docs" with smolvec`,
  },
  {
    id: "mcp",
    label: "Other MCP clients",
    note: "Claude Desktop, Cursor and any client that speaks MCP over stdio. Secrets stay in your environment, never in tool arguments.",
    code: `{
  "mcpServers": {
    "smolvec": {
      "command": "uvx",
      "args": ["--from", "smolvec[mcp]", "smolvec", "mcp"]
    }
  }
}`,
  },
  {
    id: "action",
    label: "GitHub Action",
    note: "Compares a snapshot from before and after re-indexing, and fails the job when the index got worse.",
    code: `- uses: VedantPandhare/Smolvec/action@v0.1.0
  with:
    snapshot-a: before
    snapshot-b: after
    comment: "true"   # summary as a PR comment`,
  },
] as const

export function UsageTabs() {
  const [active, setActive] = React.useState<(typeof TABS)[number]["id"]>("cli")
  const refs = React.useRef<(HTMLButtonElement | null)[]>([])
  const tab = TABS.find((t) => t.id === active) ?? TABS[0]

  const onKey = (e: React.KeyboardEvent, i: number) => {
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0
    if (!step) return
    e.preventDefault()
    const next = (i + step + TABS.length) % TABS.length
    setActive(TABS[next].id)
    refs.current[next]?.focus()
  }

  return (
    <div className="overflow-clip rounded-2xl bg-[#0c0c0e] shadow-[0_0_0_1px_rgba(255,255,255,0.1),inset_0_1px_0_rgba(255,255,255,0.04)]">
      <div role="tablist" aria-label="Ways to run SmolVec" className="flex gap-1 overflow-x-auto border-b border-white/10 p-2">
        {TABS.map((t, i) => (
          <button
            key={t.id}
            ref={(el) => {
              refs.current[i] = el
            }}
            role="tab"
            id={`tab-${t.id}`}
            aria-selected={t.id === active}
            aria-controls={`panel-${t.id}`}
            tabIndex={t.id === active ? 0 : -1}
            onClick={() => setActive(t.id)}
            onKeyDown={(e) => onKey(e, i)}
            className={cn(
              "shrink-0 rounded-[8px] px-3.5 py-2 text-[14px] font-medium transition-[background-color,color] duration-150 focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-lime",
              t.id === active ? "bg-white/10 text-white" : "text-white/55 hover:text-white/85",
            )}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div role="tabpanel" id={`panel-${tab.id}`} aria-labelledby={`tab-${tab.id}`} className="p-5 sm:p-6">
        <p className="max-w-[62ch] text-[15px] leading-relaxed text-white/60">{tab.note}</p>
        <pre className="mt-4 overflow-x-auto rounded-[10px] bg-black/60 p-4 font-mono text-[13.5px] leading-[1.7] text-white/85 shadow-[0_0_0_1px_rgba(255,255,255,0.08)]">
          <code>{tab.code}</code>
        </pre>
      </div>
    </div>
  )
}
