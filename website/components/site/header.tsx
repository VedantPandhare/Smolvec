import Link from "next/link"

import { cn } from "@/lib/utils"
import { GithubMark, REPO } from "@/components/site/github-mark"
import { LogoMark } from "@/components/site/logo-mark"

const LINKS = [
  { href: "/#how", label: "How it works" },
  { href: "/#finds", label: "What it finds" },
  { href: "/#shrink", label: "Shrink" },
  { href: "/docs", label: "Docs" },
]

/** Site header: logo and GitHub at the sides, links in a tab that hangs from the top edge with
 * slanted sides. `overlay` sits on top of the home hero; otherwise it sticks to the top. */
export function SiteHeader({ overlay = false, current }: { overlay?: boolean; current?: string }) {
  return (
    <header
      className={cn(
        "z-30 border-t border-white/[0.07]",
        overlay ? "absolute inset-x-0 top-0" : "sticky top-0 bg-canvas/85 backdrop-blur-md",
      )}
    >
      <nav className="mx-auto grid h-[60px] max-w-6xl grid-cols-[1fr_auto_1fr] items-start px-6">
        <Link href="/" className="flex items-center gap-2.5 self-center text-[15px] font-semibold tracking-[-0.01em]">
          <LogoMark size={20} />
          SmolVec
        </Link>

        <div className="nav-tab relative mx-8 flex h-[52px] items-center gap-1 rounded-b-[16px] bg-surface px-3 text-[14px] text-white/60">
          {LINKS.map((l) => (
            <Link
              key={l.href}
              href={l.href}
              aria-current={current === l.href ? "page" : undefined}
              className={cn(
                "rounded-md px-3 py-1.5 font-medium transition-colors hover:text-white aria-[current=page]:text-white",
                l.href !== "/docs" && "hidden md:block",
              )}
            >
              {l.label}
            </Link>
          ))}
        </div>

        <a
          href={REPO}
          className="inline-flex items-center gap-1.5 self-center justify-self-end rounded-full px-3 py-1.5 text-[14px] text-white/75 shadow-[0_0_0_1px_rgba(255,255,255,0.12)] transition-colors hover:bg-white/[0.06] hover:text-white"
        >
          <GithubMark className="size-4" />
          <span className="hidden sm:inline">GitHub</span>
        </a>
      </nav>
    </header>
  )
}
