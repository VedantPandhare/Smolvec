import Link from "next/link"
import { ArrowRight, type LucideIcon } from "lucide-react"

import {
  CutoutCard,
  CutoutCardAction,
  CutoutCardContent,
  CutoutCardInsetLabel,
  CutoutCardMedia,
  CutoutCardPin,
  CutoutCorner,
} from "@/components/ui/cutout-card"
import { cn } from "@/lib/utils"

// The cutout-card module is a client module, so its class-name constants can't be read from this
// server component; the surface classes are spelled out here instead.
const SURFACE =
  "group/cutout relative overflow-hidden bg-card text-card-foreground border border-white/[0.08] shadow-[0_1px_2px_-1px_rgba(0,0,0,0.4),0_8px_16px_-4px_rgba(0,0,0,0.35)] transition-[border-color] duration-500 hover:border-white/15"

/** One "what it finds" card: a dotted panel with the icon, a number cut into its corner, and a
 * pin saying where the finding goes (the fix lists, or advice only). */
export function FindingCard({
  icon: Icon,
  title,
  body,
  goes,
  index,
}: {
  icon: LucideIcon
  title: string
  body: string
  goes: "Fix list" | "Advice"
  index: number
}) {
  const fix = goes === "Fix list"
  return (
    <CutoutCard className={cn(SURFACE, "rounded-[24px]")}>
      <CutoutCardMedia className="h-40 bg-inset">
        <div
          aria-hidden
          className="absolute inset-0 [background-image:radial-gradient(rgba(232,121,74,0.55)_1px,transparent_1.4px)] [background-size:7px_7px] [mask-image:radial-gradient(ellipse_at_70%_40%,black,transparent_75%)] transition-transform duration-700 ease-[cubic-bezier(0.23,1,0.32,1)] group-hover/cutout:scale-105"
        />
        <span
          aria-hidden
          className="absolute top-1/2 left-1/2 grid size-[88px] -translate-x-1/2 -translate-y-1/2 place-items-center rounded-[26px] bg-[radial-gradient(circle_at_30%_25%,rgba(232,121,74,0.32),rgba(232,121,74,0.08)_70%)] shadow-[0_0_0_1px_rgba(232,121,74,0.35),0_12px_40px_-8px_rgba(232,121,74,0.45)] transition-transform duration-500 ease-[cubic-bezier(0.23,1,0.32,1)] group-hover/cutout:-translate-y-[calc(50%+4px)]"
        >
          <Icon strokeWidth={1.5} className="size-11 text-[#f8d3c0]" />
        </span>
        <CutoutCardInsetLabel className="bottom-0 left-0 rounded-tr-[18px] bg-card px-5 py-2.5">
          <span className="font-mono text-[12px] tracking-widest text-white/45 tabular-nums">0{index}</span>
          <CutoutCorner className="absolute -right-[31px] -bottom-px rotate-90 text-card" />
          <CutoutCorner className="absolute -top-[31px] -left-px rotate-90 text-card" />
        </CutoutCardInsetLabel>
        <CutoutCardPin
          className={cn(
            "top-0 right-0 rounded-bl-[14px] px-3.5 py-1.5 text-[12.5px] font-semibold",
            fix ? "bg-ember text-canvas" : "bg-[#3a3734] text-white/80",
          )}
        >
          {goes}
          <CutoutCorner className={cn("absolute top-0 -left-[23px] -rotate-90", fix ? "text-ember" : "text-[#3a3734]")} size={24} />
          <CutoutCorner className={cn("absolute right-0 -bottom-[23px] -rotate-90", fix ? "text-ember" : "text-[#3a3734]")} size={24} />
        </CutoutCardPin>
      </CutoutCardMedia>
      <CutoutCardContent className="pb-14">
        <h3 className="text-[18px] font-semibold tracking-[-0.01em] text-white">{title}</h3>
        <p className="mt-2 text-[15px] leading-relaxed text-pretty text-white/55">{body}</p>
      </CutoutCardContent>
      <CutoutCardAction className="bottom-5 left-6">
        <Link href="/docs#checks" className="inline-flex items-center gap-1.5 text-[14px] font-medium text-ember hover:underline">
          How it&apos;s checked <ArrowRight className="size-3.5" aria-hidden />
        </Link>
      </CutoutCardAction>
    </CutoutCard>
  )
}
