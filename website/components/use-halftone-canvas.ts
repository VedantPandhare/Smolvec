"use client"

import * as React from "react"

export interface FrameEnv {
  ctx: CanvasRenderingContext2D
  octx: CanvasRenderingContext2D
  /** CSS pixel size of the canvas. */
  w: number
  h: number
  /** Offscreen grid size, one cell per dot. */
  gw: number
  gh: number
  /** Seconds since start; a fixed value when motion is reduced. */
  t: number
  still: boolean
}

/**
 * Runs `frame` every animation frame on a canvas that fills `wrapRef`, with a matching offscreen
 * grid of one pixel per dot. Pauses while offscreen, draws one still frame when the user asks
 * for reduced motion, and follows the element's size.
 */
export function useHalftoneCanvas(
  wrapRef: React.RefObject<HTMLElement | null>,
  canvasRef: React.RefObject<HTMLCanvasElement | null>,
  dotSize: number,
  frame: (env: FrameEnv) => void,
  stillTime = 5,
) {
  const frameRef = React.useRef(frame)
  React.useEffect(() => {
    frameRef.current = frame
  })

  React.useEffect(() => {
    const wrap = wrapRef.current
    const canvas = canvasRef.current
    if (!wrap || !canvas) return
    const ctx = canvas.getContext("2d")
    const off = document.createElement("canvas")
    const octx = off.getContext("2d", { willReadFrequently: true })
    if (!ctx || !octx) return

    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)")
    let w = 0, h = 0, gw = 0, gh = 0, dpr = 1
    let raf = 0, visible = false
    const start = performance.now()

    const resize = () => {
      const r = wrap.getBoundingClientRect()
      dpr = Math.min(window.devicePixelRatio || 1, 2)
      w = r.width
      h = r.height
      canvas.width = Math.max(1, Math.round(w * dpr))
      canvas.height = Math.max(1, Math.round(h * dpr))
      canvas.style.width = `${w}px`
      canvas.style.height = `${h}px`
      gw = Math.max(1, Math.ceil(w / dotSize))
      gh = Math.max(1, Math.ceil(h / dotSize))
      off.width = gw
      off.height = gh
    }

    const draw = (time: number) => {
      const still = reduce.matches
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, w, h)
      frameRef.current({ ctx, octx, w, h, gw, gh, t: still ? stillTime : (time - start) / 1000, still })
    }
    const loop = (time: number) => {
      draw(time)
      if (!reduce.matches && visible) raf = requestAnimationFrame(loop)
    }
    const restart = () => {
      cancelAnimationFrame(raf)
      raf = requestAnimationFrame(loop)
    }

    const ro = new ResizeObserver(() => {
      resize()
      draw(performance.now())
    })
    ro.observe(wrap)
    const io = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting
      if (visible) restart()
    })
    io.observe(wrap)
    reduce.addEventListener("change", restart)
    resize()

    return () => {
      cancelAnimationFrame(raf)
      ro.disconnect()
      io.disconnect()
      reduce.removeEventListener("change", restart)
    }
  }, [wrapRef, canvasRef, dotSize, stillTime])
}
