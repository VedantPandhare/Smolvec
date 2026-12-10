"use client"

import * as React from "react"

import { ACCENT, PLAIN, cubelets, paintDots, paintScene, project, ramp, type Camera, type Vec } from "@/lib/cube3d"
import { cn } from "@/lib/utils"
import { useHalftoneCanvas } from "@/components/use-halftone-canvas"

/**
 * Hero animation: a halftone cube splits into 27 equal pieces, one piece lifts out and lights
 * up, and an arrow names it: first "1 chunk", then "= 1 vector". Then it closes again.
 * Original code.
 */

const CYCLE = 11 // seconds per loop
const GAP = 0.5 // space between pieces when split, as a share of a piece
const PICK: Vec = [1, 1, 1] // the corner piece nearest the top right
const DIR: Vec = [0.577, 0.577, 0.577]

export function SplitCube({ dotSize = 5, className }: { dotSize?: number; className?: string }) {
  const wrapRef = React.useRef<HTMLDivElement>(null)
  const canvasRef = React.useRef<HTMLCanvasElement>(null)
  const fontRef = React.useRef("")

  useHalftoneCanvas(
    wrapRef,
    canvasRef,
    dotSize,
    ({ ctx, octx, w, h, gw, gh, t, still }) => {
      const p = (t % CYCLE) / CYCLE
      const split = still ? 1 : ramp(p, 0.1, 0.25) * (1 - ramp(p, 0.8, 0.94))
      const lift = still ? 1 : ramp(p, 0.28, 0.36) * (1 - ramp(p, 0.74, 0.8))

      const cam: Camera = {
        yaw: Math.PI / 4 + Math.sin(t * 0.2) * 0.22,
        pitch: 0.6,
        cx: gw * 0.53,
        cy: gh * 0.45,
        scale: Math.min(gw, gh) * 0.17,
        dist: 9,
      }
      const boxes = cubelets(GAP * split).map((b) => {
        const picked = b.i[0] === PICK[0] && b.i[1] === PICK[1] && b.i[2] === PICK[2]
        if (!picked) return { ...b, dim: 1 - 0.25 * lift }
        const out = 0.55 * lift
        return {
          ...b,
          c: [b.c[0] + DIR[0] * out, b.c[1] + DIR[1] * out, b.c[2] + DIR[2] * out] as Vec,
          accent: lift > 0.3,
        }
      })
      paintScene(octx, gw, gh, cam, boxes, { y: -1.9, half: 7, glow: 3.4 })
      paintDots(ctx, octx, gw, gh, dotSize, { plain: PLAIN, accent: ACCENT })

      // Arrow and label, drawn crisp over the dots.
      const show = still ? 1 : ramp(p, 0.38, 0.44) * (1 - ramp(p, 0.72, 0.77))
      if (show <= 0) return
      const picked = boxes.find((b) => b.accent) ?? boxes[boxes.length - 1]
      const top = project(cam, [picked.c[0], picked.c[1] + picked.h, picked.c[2]])
      const tx = top[0] * dotSize + dotSize / 2
      const ty = top[1] * dotSize + dotSize / 2

      if (!fontRef.current) fontRef.current = getComputedStyle(document.body).fontFamily
      ctx.font = `500 15px ${fontRef.current}`
      const first = "1 chunk"
      const second = "= 1 vector"
      const label = still ? `${first} ${second}` : null
      const textW = label ? ctx.measureText(label).width : Math.max(ctx.measureText(first).width, ctx.measureText(second).width)
      const pw = textW + 28
      const ph = 34
      const px = Math.min(w - pw - 8, tx + Math.max(56, w * 0.12))
      const py = Math.max(8, ty - Math.max(92, h * 0.16))

      // Curved arrow from the label down to the piece, drawn in as it appears.
      const sx = px + 12
      const sy = py + ph + 4
      const ex = tx + 8
      const ey = ty - 10
      const qx = sx - 24
      const qy = ey - 4
      const draw = still ? 1 : ramp(p, 0.38, 0.46)
      ctx.save()
      ctx.globalAlpha = show
      ctx.strokeStyle = ACCENT
      ctx.lineWidth = 1.6
      ctx.lineCap = "round"
      const len = 220
      ctx.setLineDash([len * draw, len])
      ctx.beginPath()
      ctx.moveTo(sx, sy)
      ctx.quadraticCurveTo(qx, qy, ex, ey)
      ctx.stroke()
      ctx.setLineDash([])
      if (draw > 0.98) {
        const a = Math.atan2(ey - qy, ex - qx)
        ctx.beginPath()
        ctx.moveTo(ex - 9 * Math.cos(a - 0.45), ey - 9 * Math.sin(a - 0.45))
        ctx.lineTo(ex, ey)
        ctx.lineTo(ex - 9 * Math.cos(a + 0.45), ey - 9 * Math.sin(a + 0.45))
        ctx.stroke()
      }

      // Label pill.
      ctx.fillStyle = "rgba(232,121,74,0.14)"
      ctx.beginPath()
      ctx.roundRect(px, py, pw, ph, 17)
      ctx.fill()
      ctx.strokeStyle = "rgba(232,121,74,0.55)"
      ctx.lineWidth = 1
      ctx.stroke()
      ctx.fillStyle = "#f6c9b3"
      ctx.textBaseline = "middle"
      if (label) {
        ctx.fillText(label, px + 14, py + ph / 2 + 1)
      } else {
        const swap = ramp(p, 0.55, 0.6)
        ctx.globalAlpha = show * (1 - swap)
        ctx.fillText(first, px + 14, py + ph / 2 + 1 - 6 * swap)
        ctx.globalAlpha = show * swap
        ctx.fillText(second, px + 14, py + ph / 2 + 1 + 6 * (1 - swap))
      }
      ctx.restore()
    },
    CYCLE * 0.5,
  )

  return (
    <div ref={wrapRef} className={cn("relative", className)}>
      <canvas ref={canvasRef} aria-hidden className="absolute inset-0" />
    </div>
  )
}
