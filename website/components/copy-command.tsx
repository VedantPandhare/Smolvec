"use client"

import * as React from "react"
import { Check, Copy } from "lucide-react"
import { cn } from "@/lib/utils"

/** A one-line shell command with a copy button. */
export function CopyCommand({ command, className }: { command: string; className?: string }) {
  const [copied, setCopied] = React.useState(false)

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(command)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    } catch {
      setCopied(false)
    }
  }

  return (
    <div
      className={cn(
        "flex items-center gap-3 rounded-[10px] bg-white/[0.06] py-1.5 pr-1.5 pl-4 font-mono text-[14px] shadow-[0_0_0_1px_rgba(255,255,255,0.12)] backdrop-blur-sm",
        className,
      )}
    >
      <span aria-hidden className="text-white/40 select-none">
        $
      </span>
      <code className="min-w-0 flex-1 truncate text-white/90">{command}</code>
      <button
        type="button"
        onClick={copy}
        aria-label={copied ? "Copied" : `Copy: ${command}`}
        className="grid size-8 shrink-0 place-items-center rounded-[6px] text-white/60 transition-[background-color,color,scale] duration-150 ease-out hover:bg-white/10 hover:text-white active:scale-[0.96] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ember"
      >
        {copied ? (
          <Check className="size-4 text-ember" strokeWidth={2} />
        ) : (
          <Copy className="size-4" strokeWidth={1.75} />
        )}
      </button>
      <span aria-live="polite" className="sr-only">
        {copied ? "Copied to clipboard" : ""}
      </span>
    </div>
  )
}
