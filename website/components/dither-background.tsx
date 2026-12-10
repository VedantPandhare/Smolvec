"use client"

import * as React from "react"

/**
 * A still, faint ordered-dither texture behind the whole site: soft clouds of noise turned into
 * a grid of small squares with an 8x8 Bayer matrix. Drawn once per window size; it never
 * animates and never reacts to the pointer. Original code.
 */

const CELL = 5 // CSS pixels between squares
const DOT = 1.7 // square size, CSS pixels
const COLOR = "232,121,74"
const ALPHA = 0.26

const BAYER8 = (() => {
  const b2 = [[0, 2], [3, 1]]
  let m = b2
  for (let n = 2; n < 8; n *= 2) {
    const next: number[][] = Array.from({ length: n * 2 }, () => Array(n * 2).fill(0))
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const v = m[y][x] * 4
        next[y][x] = v
        next[y][x + n] = v + 2
        next[y + n][x] = v + 3
        next[y + n][x + n] = v + 1
      }
    }
    m = next
  }
  return m.map((row) => row.map((v) => (v + 0.5) / 64))
})()

function hash(x: number, y: number) {
  let h = x * 374761393 + y * 668265263
  h = (h ^ (h >>> 13)) * 1274126177
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295
}

function valueNoise(x: number, y: number) {
  const xi = Math.floor(x), yi = Math.floor(y)
  const xf = x - xi, yf = y - yi
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf)
  const a = hash(xi, yi), b = hash(xi + 1, yi), c = hash(xi, yi + 1), d = hash(xi + 1, yi + 1)
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v
}

function fbm(x: number, y: number) {
  let sum = 0, amp = 0.5, f = 1
  for (let o = 0; o < 4; o++) {
    sum += amp * valueNoise(x * f, y * f)
    f *= 2.03
    amp *= 0.5
  }
  return sum / 0.9375
}

export function DitherBackground() {
  const ref = React.useRef<HTMLCanvasElement>(null)

  React.useEffect(() => {
    const canvas = ref.current
    const ctx = canvas?.getContext("2d")
    if (!canvas || !ctx) return
    let raf = 0

    const paint = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      const w = window.innerWidth
      const h = window.innerHeight
      canvas.width = Math.round(w * dpr)
      canvas.height = Math.round(h * dpr)
      canvas.style.width = `${w}px`
      canvas.style.height = `${h}px`
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, w, h)
      ctx.fillStyle = `rgba(${COLOR},${ALPHA})`
      const cols = Math.ceil(w / CELL)
      const rows = Math.ceil(h / CELL)
      const s = 1 / 300
      for (let gy = 0; gy < rows; gy++) {
        for (let gx = 0; gx < cols; gx++) {
          const x = gx * CELL, y = gy * CELL
          // Clouds, a little denser towards the edges so the middle stays calm for text.
          const edge = Math.min(1, Math.hypot(x / w - 0.5, (y / h - 0.45) * 1.2) * 1.6)
          const n = fbm(x * s + 11.3, y * s + 4.7)
          const density = Math.max(0, Math.min(1, (n - 0.4) * 2.4)) * (0.35 + 0.65 * edge)
          if (density > BAYER8[gy & 7][gx & 7]) ctx.fillRect(x, y, DOT, DOT)
        }
      }
    }
    const onResize = () => {
      cancelAnimationFrame(raf)
      raf = requestAnimationFrame(paint)
    }
    paint()
    window.addEventListener("resize", onResize)
    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener("resize", onResize)
    }
  }, [])

  return <canvas ref={ref} aria-hidden className="pointer-events-none fixed inset-0 -z-10" />
}
