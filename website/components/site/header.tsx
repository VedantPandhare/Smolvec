import Link from "next/link"

import { cn } from "@/lib/utils"
import { GithubMark, REPO } from "@/components/site/github-mark"

const LINKS = [
  { href: "/#how", label: "How it works" },
  { href: "/#finds", label: "What it finds" },
  { href: "/#shrink", label: "Shrink" },
  { href: "/docs", label: "Docs" },
]

/** Site header. `overlay` sits on top of the home hero; otherwise it sticks to the top. */
export function SiteHeader({ overlay = false, current }: { overlay?: boolean; current?: string }) {
  return (
    <header
      className={cn(
        "z-30",
        overlay
          ? "absolute inset-x-0 top-0"
          : "sticky top-0 border-b border-white/10 bg-canvas/80 backdrop-blur-md",
      )}
    >
      <nav className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
        <Link href="/" className="flex items-center gap-2 text-[15px] font-semibold tracking-[-0.01em]">
          <span
            aria-hidden
            className="grid size-6 place-items-center rounded-[6px] bg-ember text-[11px] font-bold text-canvas"
          >
            sv
          </span>
          SmolVec
        </Link>
        <div className="flex items-center gap-1 text-[14px] text-white/65">
          {LINKS.map((l) => (
            <Link
              key={l.href}
              href={l.href}
              aria-current={current === l.href ? "page" : undefined}
              className={cn(
                "rounded-md px-3 py-2 hover:text-white aria-[current=page]:text-white",
                l.href !== "/docs" && "hidden md:block",
              )}
            >
              {l.label}
            </Link>
          ))}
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
  )
}
