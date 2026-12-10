"use client";

import * as React from "react";
import { cn } from "@/lib/utils";

/**
 * A cube drawn as a halftone: the scene is rendered to a tiny offscreen canvas (one pixel per
 * dot), then every pixel becomes a dot whose area follows its brightness. The cube rotates,
 * splits into eight blocks and joins again; faces that point inward show in the accent colour.
 * Original code; the look follows the owner's reference (a halftone cube hero).
 */

type Vec = [number, number, number];

const CYCLE = 11; // seconds per split-and-join loop
const LIGHT: Vec = normalize([-0.45, 0.8, 0.5]); // from the upper left, towards the viewer
const FACES: { n: Vec; corners: Vec[] }[] = [
  { n: [1, 0, 0], corners: [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]] },
  { n: [-1, 0, 0], corners: [[-1, -1, 1], [-1, 1, 1], [-1, 1, -1], [-1, -1, -1]] },
  { n: [0, 1, 0], corners: [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]] },
  { n: [0, -1, 0], corners: [[-1, -1, 1], [-1, -1, -1], [1, -1, -1], [1, -1, 1]] },
  { n: [0, 0, 1], corners: [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]] },
  { n: [0, 0, -1], corners: [[1, -1, -1], [-1, -1, -1], [-1, 1, -1], [1, 1, -1]] },
];
const OCTANTS: Vec[] = [];
for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) OCTANTS.push([x, y, z]);

function normalize([x, y, z]: Vec): Vec {
  const l = Math.hypot(x, y, z) || 1;
  return [x / l, y / l, z / l];
}

function rotate([x, y, z]: Vec, yaw: number, pitch: number): Vec {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const x1 = x * cy + z * sy;
  const z1 = -x * sy + z * cy;
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  return [x1, y * cp - z1 * sp, y * sp + z1 * cp];
}

const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

/** How far the blocks are apart at time t (0 joined, 1 fully split). */
function splitAt(t: number) {
  const p = (t % CYCLE) / CYCLE;
  if (p < 0.28) return 0;
  if (p < 0.42) return easeInOut((p - 0.28) / 0.14);
  if (p < 0.68) return 1;
  if (p < 0.82) return 1 - easeInOut((p - 0.68) / 0.14);
  return 0;
}

export interface HalftoneCubeProps {
  /** Distance between dot centres, in CSS pixels. */
  dotSize?: number;
  /** Accent for the inner faces, any CSS colour. */
  accent?: string;
  /** Vertical centre of the cube, as a share of the height (0 top, 1 bottom). */
  focusY?: number;
  /** Cube size, as a share of the shorter side. */
  size?: number;
  className?: string;
  children?: React.ReactNode;
}

export function HalftoneCube({
  dotSize = 7,
  accent = "#c8f560",
  focusY = 0.6,
  size = 0.2,
  className,
  children,
}: HalftoneCubeProps) {
  const wrapRef = React.useRef<HTMLDivElement>(null);
  const canvasRef = React.useRef<HTMLCanvasElement>(null);

  React.useEffect(() => {
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !canvas) return;
    const ctx = canvas.getContext("2d");
    const off = document.createElement("canvas");
    const octx = off.getContext("2d", { willReadFrequently: true });
    if (!ctx || !octx) return;

    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
    let w = 0, h = 0, gw = 0, gh = 0, dpr = 1;
    let raf = 0, visible = true, start = performance.now();
    let pointerX = 0, pointerY = 0, tiltX = 0, tiltY = 0;

    const resize = () => {
      const r = wrap.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = r.width;
      h = r.height;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      gw = Math.ceil(w / dotSize);
      gh = Math.ceil(h / dotSize);
      off.width = gw;
      off.height = gh;
    };

    const draw = (time: number) => {
      const t = reduce.matches ? 2.45 : (time - start) / 1000; // reduced motion: one still frame, three-quarter view
      const split = reduce.matches ? 0.75 : splitAt(t);
      tiltX += (pointerX - tiltX) * 0.05;
      tiltY += (pointerY - tiltY) * 0.05;
      const yaw = t * 0.32 + tiltX * 0.35;
      const pitch = 0.5 + Math.sin(t * 0.4) * 0.06 + tiltY * 0.15; // positive: we look down on the top face

      // Scene on the small canvas: R = brightness, G = 255 for inner (accent) faces.
      octx.fillStyle = "#000";
      octx.fillRect(0, 0, gw, gh);
      const cx = gw / 2;
      const cy = gh * focusY;
      const scale = Math.min(gw, gh) * size;
      const camera = 7;
      const quads: { pts: [number, number][]; z: number; lum: number; inner: boolean }[] = [];

      for (const o of OCTANTS) {
        const gap = 1 + split * 0.95;
        const centre: Vec = [o[0] * 0.5 * gap, o[1] * 0.5 * gap, o[2] * 0.5 * gap];
        const size = 0.5 * (1 - split * 0.12);
        for (const f of FACES) {
          const n = rotate(f.n, yaw, pitch);
          if (n[2] <= 0.02) continue; // faces away from the camera
          const inner = f.n[0] * o[0] + f.n[1] * o[1] + f.n[2] * o[2] < 0;
          if (inner && split < 0.02) continue; // hidden inside the whole cube
          const pts: [number, number][] = [];
          let zSum = 0;
          for (const c of f.corners) {
            const p = rotate([centre[0] + c[0] * size, centre[1] + c[1] * size, centre[2] + c[2] * size], yaw, pitch);
            const k = camera / (camera - p[2]);
            pts.push([cx + p[0] * scale * k, cy - p[1] * scale * k]);
            zSum += p[2];
          }
          const diffuse = Math.max(0, n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2]);
          quads.push({ pts, z: zSum / 4, lum: 0.16 + 0.84 * diffuse, inner });
        }
      }
      quads.sort((a, b) => a.z - b.z);
      for (const q of quads) {
        octx.fillStyle = `rgb(${Math.round(q.lum * 255)},${q.inner ? 255 : 0},0)`;
        octx.beginPath();
        octx.moveTo(q.pts[0][0], q.pts[0][1]);
        for (let i = 1; i < 4; i++) octx.lineTo(q.pts[i][0], q.pts[i][1]);
        octx.closePath();
        octx.fill();
      }

      // Dots on the visible canvas.
      const px = octx.getImageData(0, 0, gw, gh).data;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const rMax = dotSize * 0.46;
      const plain = new Path2D();
      const lit = new Path2D();
      const faint = new Path2D();
      for (let gy = 0; gy < gh; gy++) {
        for (let gx = 0; gx < gw; gx++) {
          const i = (gy * gw + gx) * 4;
          const lum = px[i] / 255;
          const x = gx * dotSize + dotSize / 2;
          const y = gy * dotSize + dotSize / 2;
          if (lum < 0.04) {
            faint.moveTo(x + 0.6, y);
            faint.arc(x, y, 0.6, 0, Math.PI * 2);
            continue;
          }
          const r = Math.max(0.6, rMax * Math.sqrt(lum));
          const path = px[i + 1] > 128 ? lit : plain;
          path.moveTo(x + r, y);
          path.arc(x, y, r, 0, Math.PI * 2);
        }
      }
      ctx.fillStyle = "rgba(255,255,255,0.09)";
      ctx.fill(faint);
      ctx.fillStyle = "#f4f4f5";
      ctx.fill(plain);
      ctx.fillStyle = accent;
      ctx.fill(lit);
    };

    const loop = (time: number) => {
      draw(time);
      if (!reduce.matches && visible) raf = requestAnimationFrame(loop);
    };
    const restart = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(loop);
    };

    const onPointer = (e: PointerEvent) => {
      const r = wrap.getBoundingClientRect();
      pointerX = ((e.clientX - r.left) / r.width - 0.5) * 2;
      pointerY = ((e.clientY - r.top) / r.height - 0.5) * 2;
    };

    const ro = new ResizeObserver(() => {
      resize();
      draw(performance.now());
    });
    ro.observe(wrap);
    const io = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      if (visible) restart();
    });
    io.observe(wrap);
    reduce.addEventListener("change", restart);
    window.addEventListener("pointermove", onPointer, { passive: true });
    resize();
    start = performance.now();
    restart();

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
      reduce.removeEventListener("change", restart);
      window.removeEventListener("pointermove", onPointer);
    };
  }, [dotSize, accent, focusY, size]);

  return (
    <div ref={wrapRef} className={cn("relative isolate overflow-hidden bg-black", className)}>
      <canvas ref={canvasRef} aria-hidden className="absolute inset-0 -z-10" />
      {children}
    </div>
  );
}
