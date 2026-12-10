"use client"

import * as React from "react"
import { AnimatePresence, motion, useReducedMotion } from "motion/react"
import { Pause, Play } from "lucide-react"

import { ACCENT, PLAIN, cubelets, paintDots, paintScene, ramp, type Box, type Camera, type Vec } from "@/lib/cube3d"
import { cn } from "@/lib/utils"
import { useHalftoneCanvas } from "@/components/use-halftone-canvas"

/**
 * "How it works": a looping, hands-off walk through four commands. Each step shows the command
 * and a short version of its output, while the cube (your index) shows what happens to it.
 * Layout idea from Cult UI's FeatureCarousel (MIT); the code here is our own.
 */

const STEP_SECONDS = 7.5
const DOT = 4

type Line = { at: number; text: string; tone?: "dim" | "accent" }
type Step = {
  name: string
  title: string
  body: string
  command: string
  lines: Line[]
  tags: { text: string; x: string; y: string }[]
}

const STEPS: Step[] = [
  {
    name: "Snapshot",
    title: "Copy it, never touch it",
    body: "SmolVec estimates the time, disk and cost first, then reads your index into a local snapshot. Your database is only ever read.",
    command: "smolvec snapshot",
    lines: [
      { at: 1.0, text: "pre-flight  5,183 vectors · 384 dims · 8 MB on disk", tone: "dim" },
      { at: 1.6, text: "reading your index (read-only)…" },
      { at: 5.0, text: "saved  .smolvec/snapshots/scifact" },
      { at: 5.6, text: "# nothing was written to your index", tone: "accent" },
    ],
    tags: [
      { text: "Your index · read-only", x: "26%", y: "84%" },
      { text: "Snapshot · .smolvec/", x: "74%", y: "84%" },
    ],
  },
  {
    name: "Check",
    title: "Find what's wrong",
    body: "Every check runs on the copy. Each finding carries its evidence and a confidence level, so you can see why it was flagged.",
    command: "smolvec check scifact",
    lines: [
      { at: 1.6, text: "broken vectors           8" },
      { at: 2.4, text: "exact copies            40" },
      { at: 3.2, text: "near-duplicates         29" },
      { at: 4.0, text: "second-model chunks    300" },
      { at: 4.8, text: "stale and orphaned      50" },
      { at: 5.6, text: "report  .smolvec/reports/scifact/report.html", tone: "accent" },
    ],
    tags: [{ text: "Flagged chunks", x: "50%", y: "88%" }],
  },
  {
    name: "Shrink",
    title: "Shrink it, keep the answers",
    body: "It tries smaller number formats and fewer dimensions, and recommends the cheapest one that still returns your current top-10 results.",
    command: "smolvec shrink scifact-nomic",
    lines: [
      { at: 1.0, text: "float32    15.9 MB   top-10 kept  100%", tone: "dim" },
      { at: 1.8, text: "int8        4.0 MB   top-10 kept  100%" },
      { at: 2.6, text: "binary 8x   0.5 MB   top-10 kept 92.5%", tone: "dim" },
      { at: 3.4, text: "256 dims    5.3 MB   top-10 kept 68.6%", tone: "dim" },
      { at: 4.4, text: "recommended  int8 → fixes/compression_config.*", tone: "accent" },
    ],
    tags: [{ text: "int8: a quarter of the memory", x: "50%", y: "88%" }],
  },
  {
    name: "Fix files",
    title: "You stay in charge",
    body: "High-confidence fixes come out as plain lists of ids. Nothing is written to your index: you review them and apply them yourself.",
    command: "ls .smolvec/reports/scifact/fixes",
    lines: [
      { at: 0.8, text: "delete_ids.txt   reembed_ids.txt   compression_config.*" },
      { at: 2.0, text: "# exact copies and orphans  → delete_ids.txt", tone: "dim" },
      { at: 2.8, text: "# broken and stale chunks   → reembed_ids.txt", tone: "dim" },
      { at: 3.8, text: "# your index is unchanged: apply them when you agree", tone: "accent" },
    ],
    tags: [
      { text: "Your index · unchanged", x: "36%", y: "88%" },
      { text: "Fix lists", x: "80%", y: "88%" },
    ],
  },
  {
    name: "Diff",
    title: "Catch it when it gets worse",
    body: "After you re-index, compare the new snapshot with the old one. With --gate it exits 1 when a limit is crossed, so CI can stop the merge.",
    command: "smolvec diff before after --gate",
    lines: [
      { at: 1.0, text: "chunks           800 matched by id", tone: "dim" },
      { at: 1.8, text: "vectors changed   20" },
      { at: 2.6, text: "new broken        20" },
      { at: 3.6, text: "gate  max_new_broken = 0  → failed" },
      { at: 4.4, text: "exit 1  # the CI job stops here", tone: "accent" },
    ],
    tags: [
      { text: "Before", x: "26%", y: "84%" },
      { text: "After re-indexing", x: "74%", y: "84%" },
    ],
  },
]

/** Pieces flagged by the check, in the order the output lines name them; all on visible faces. */
const FLAGGED: Vec[][] = [
  [[1, 1, 1]],
  [[-1, 1, 0], [-1, 0, 1]],
  [[0, 1, -1], [1, -1, 1]],
  [[-1, -1, -1], [-1, -1, 0], [-1, -1, 1]],
  [[1, 0, 1], [0, 1, 0]],
]
const same = (a: Vec, b: Vec) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2]
const flagGroup = (i: Vec) => FLAGGED.findIndex((g) => g.some((v) => same(v, i)))

function scene(step: number, L: number, cam: Camera): Box[] {
  if (step === 0) {
    const size = 0.62
    const src = cubelets(0, [-2.1, 0, 0], size)
    const dst = cubelets(0, [2.1, 0, 0], size)
    const done = ramp(L, 1.6, 5.0) * dst.length
    const out: Box[] = [...src]
    dst.forEach((b, k) => {
      if (k < Math.floor(done)) out.push(b)
      else if (k === Math.floor(done) && k < dst.length) {
        const f = done - k
        const s = src[k]
        const x = s.c[0] + (b.c[0] - s.c[0]) * f
        const y = s.c[1] + (b.c[1] - s.c[1]) * f + Math.sin(f * Math.PI) * 0.9
        const z = s.c[2] + (b.c[2] - s.c[2]) * f
        out.push({ ...b, c: [x, y, z], accent: true })
      }
    })
    return out
  }
  if (step === 1) {
    const split = ramp(L, 0.3, 1.3) * 0.5
    return cubelets(split, [0, 0, 0], 0.95).map((b) => {
      const g = flagGroup(b.i)
      const on = g >= 0 && L >= FLAG_TIMES[g]
      return { ...b, accent: on, dim: on ? 1 : 0.8 }
    })
  }
  if (step === 2) {
    const shrink = 1 - 0.37 * ramp(L, 1.8, 3.2)
    return cubelets(0.5, [0, 0, 0], 0.95).map((b) => ({ ...b, h: b.h * shrink, accent: L > 3.2 && same(b.i, [1, 1, 1]) }))
  }
  if (step === 4) {
    const size = 0.62
    const before = cubelets(0, [-2.1, 0, 0], size)
    const after = cubelets(0, [2.1, 0, 0], size).map((b) => {
      const k = BROKEN.findIndex((v) => same(v, b.i))
      const on = k >= 0 && L >= 1.8 + k * 0.2
      return { ...b, accent: on, dim: on ? 1 : 0.9 }
    })
    return [...before, ...after]
  }
  // Fix files: the flagged pieces stay where they are; copies of their ids gather in a list.
  const base = cubelets(0.5, [-0.9, 0, 0], 0.85).map((b) => {
    const on = flagGroup(b.i) >= 0
    return { ...b, accent: on && L < 4.4, dim: on ? 1 : 0.8 }
  })
  const flagged = base.filter((b) => flagGroup(b.i) >= 0)
  const list: Box[] = flagged.map((b, k) => {
    const f = ramp(L, 1.0 + k * 0.25, 2.0 + k * 0.25)
    const target: Vec = [2.1 + (k % 3) * 0.5, 0.9 - Math.floor(k / 3) * 0.5, 0.6]
    return {
      c: [b.c[0] + (target[0] - b.c[0]) * f, b.c[1] + (target[1] - b.c[1]) * f + Math.sin(f * Math.PI) * 0.6, b.c[2] + (target[2] - b.c[2]) * f],
      h: b.h * (1 - 0.3 * f),
      accent: true,
    }
  })
  void cam
  return [...base, ...list.filter((_, k) => L > 1.0 + k * 0.25)]
}
const FLAG_TIMES = [1.6, 2.4, 3.2, 4.0, 4.8]
/** The pieces that turn up broken in the new snapshot, all on visible faces. */
const BROKEN: Vec[] = [[1, 1, 1], [0, 1, 1], [1, 0, 1], [-1, 1, 1]]

export function CommandSimulation() {
  const reduceMotion = useReducedMotion()
  const [step, setStep] = React.useState(0)
  const [paused, setPaused] = React.useState(false)
  const [elapsed, setElapsed] = React.useState(0)
  const stepRef = React.useRef(0)
  const startRef = React.useRef(0)
  const wrapRef = React.useRef<HTMLDivElement>(null)
  const canvasRef = React.useRef<HTMLCanvasElement>(null)
  const pausedAtRef = React.useRef<number | null>(null)

  // Step clock: advances on its own; pausing freezes the current step.
  React.useEffect(() => {
    startRef.current = performance.now()
  }, [])
  // Only run while on screen, so it starts at step 1 when the reader gets here.
  const [onScreen, setOnScreen] = React.useState(false)
  const rootRef = React.useRef<HTMLDivElement>(null)
  React.useEffect(() => {
    const el = rootRef.current
    if (!el) return
    const io = new IntersectionObserver(([e]) => setOnScreen(e.isIntersecting), { threshold: 0.2 })
    io.observe(el)
    return () => io.disconnect()
  }, [])
  const running = onScreen && !paused

  // On narrow screens the step pills scroll sideways: keep the current one in view.
  const pillsRef = React.useRef<HTMLOListElement>(null)
  React.useEffect(() => {
    const ol = pillsRef.current
    const li = ol?.children[step] as HTMLElement | undefined
    if (ol && li) ol.scrollTo({ left: Math.max(0, li.offsetLeft - ol.offsetLeft - 8), behavior: "smooth" })
  }, [step])

  React.useEffect(() => {
    if (!running) {
      pausedAtRef.current = performance.now()
      return
    }
    if (pausedAtRef.current !== null) {
      startRef.current += performance.now() - pausedAtRef.current
      pausedAtRef.current = null
    }
    const id = window.setInterval(() => {
      const local = (performance.now() - startRef.current) / 1000
      if (local >= STEP_SECONDS) {
        const next = (stepRef.current + 1) % STEPS.length
        stepRef.current = next
        startRef.current = performance.now()
        setStep(next)
        setElapsed(0)
      } else setElapsed(local)
    }, 200)
    return () => window.clearInterval(id)
  }, [running])

  const localTime = () => {
    const now = pausedAtRef.current ?? performance.now()
    return (now - startRef.current) / 1000
  }

  useHalftoneCanvas(wrapRef, canvasRef, DOT, ({ ctx, octx, gw, gh, t, still }) => {
    const L = still ? STEP_SECONDS : localTime()
    const cam: Camera = {
      yaw: Math.PI / 4 + Math.sin(t * 0.25) * 0.12,
      pitch: 0.55,
      cx: gw * 0.5,
      cy: gh * 0.47,
      scale: Math.min(gw * 0.62, gh) * 0.2,
      dist: 10,
    }
    paintScene(octx, gw, gh, cam, scene(stepRef.current, L, cam), { y: -1.75, half: 8, glow: 3.8 })
    paintDots(ctx, octx, gw, gh, DOT, { plain: PLAIN, accent: ACCENT })
  })

  const current = STEPS[step]
  const L = reduceMotion ? STEP_SECONDS : elapsed
  const typed = reduceMotion ? current.command.length : Math.floor(ramp(L, 0.1, 0.8) * current.command.length)

  return (
    <div ref={rootRef} className="rounded-[34px] bg-white/[0.07] p-2 shadow-[0_0_0_1px_rgba(255,255,255,0.06)]">
      <div className="relative grid gap-8 overflow-hidden rounded-[28px] bg-inset p-5 sm:p-8 lg:grid-cols-[minmax(0,0.95fr)_minmax(0,1.05fr)]">
        <div className="flex min-w-0 flex-col">
          <div className="flex items-center justify-between gap-3">
            <ol ref={pillsRef} className="relative -mx-1 flex min-w-0 gap-1.5 overflow-x-auto px-1 py-1 [scrollbar-width:none]" aria-label="Steps">
              {STEPS.map((s, k) => (
                <li
                  key={s.name}
                  aria-current={k === step ? "step" : undefined}
                  className={cn(
                    "flex shrink-0 items-center gap-1.5 rounded-full py-1 pr-2.5 pl-1.5 text-[12.5px] font-medium transition-[background-color,color] duration-300",
                    k === step ? "bg-ember/15 text-[#f6c9b3]" : k < step ? "bg-white/[0.06] text-white/55" : "bg-white/[0.03] text-white/35",
                  )}
                >
                  <span
                    className={cn(
                      "grid size-4 place-items-center rounded-full text-[10px] tabular-nums",
                      k === step ? "bg-ember text-canvas" : "bg-white/10",
                    )}
                  >
                    {k + 1}
                  </span>
                  {s.name}
                </li>
              ))}
            </ol>
            <button
              type="button"
              onClick={() => setPaused((p) => !p)}
              className="grid size-8 shrink-0 place-items-center rounded-full text-white/50 transition-colors hover:bg-white/10 hover:text-white"
              aria-label={paused ? "Play the walkthrough" : "Pause the walkthrough"}
            >
              {paused ? <Play className="size-3.5" /> : <Pause className="size-3.5" />}
            </button>
          </div>

          <AnimatePresence mode="wait" initial={false}>
            <motion.div
              key={step}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.3, ease: [0.23, 1, 0.32, 1] }}
              className="mt-8"
            >
              <h3 className="text-[24px] leading-tight font-semibold tracking-[-0.02em] text-white sm:text-[28px]">
                {current.title}
              </h3>
              <p className="mt-3 max-w-[46ch] text-[15.5px] leading-relaxed text-pretty text-white/60">{current.body}</p>
            </motion.div>
          </AnimatePresence>

          <div className="mt-8 min-h-[236px] rounded-[14px] bg-black/35 p-4 font-mono text-[12.5px] leading-[1.75] shadow-[0_0_0_1px_rgba(255,255,255,0.07)] sm:text-[13px]">
            <div className="mb-3 flex gap-1.5" aria-hidden>
              <span className="size-2.5 rounded-full bg-white/10" />
              <span className="size-2.5 rounded-full bg-white/10" />
              <span className="size-2.5 rounded-full bg-white/10" />
            </div>
            <p className="whitespace-pre text-white">
              <span className="text-ember">$ </span>
              {current.command.slice(0, typed)}
              {typed < current.command.length && <span className="ml-px inline-block h-[1.1em] w-[7px] translate-y-[2px] bg-white/70" />}
            </p>
            {current.lines.map((line) => {
              const shown = reduceMotion || L >= line.at
              return (
                <p
                  key={line.text}
                  className={cn(
                    "overflow-hidden whitespace-pre text-ellipsis transition-opacity duration-300",
                    shown ? "opacity-100" : "opacity-0",
                    line.tone === "dim" ? "text-white/45" : line.tone === "accent" ? "text-[#f6a582]" : "text-white/80",
                  )}
                >
                  {line.text}
                </p>
              )
            })}
          </div>
          <p className="mt-3 text-[12px] leading-relaxed text-white/35">
            Shortened output. Check numbers from the demo index (5,183 SciFact abstracts, bge-small); Shrink
            numbers from SciFact with nomic-embed-text; Diff numbers from the CI test pair (800 chunks, 20 vectors zeroed).
          </p>
        </div>

        <div ref={wrapRef} className="relative min-h-[340px] overflow-hidden rounded-[20px] sm:min-h-[420px]">
          <canvas ref={canvasRef} aria-hidden className="absolute inset-0" />
          <AnimatePresence initial={false}>
            {current.tags.map((tag) => (
              <motion.span
                key={`${step}-${tag.text}`}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.3, delay: 0.2 }}
                style={{ left: tag.x, top: tag.y }}
                className="absolute -translate-x-1/2 rounded-full bg-black/55 px-3 py-1 text-[12px] whitespace-nowrap text-white/75 shadow-[0_0_0_1px_rgba(255,255,255,0.1)] backdrop-blur-sm"
              >
                {tag.text}
              </motion.span>
            ))}
          </AnimatePresence>
        </div>
      </div>
    </div>
  )
}
