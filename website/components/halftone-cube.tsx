"use client";

import * as React from "react";
import { cn } from "@/lib/utils";

/**
 * A cube drawn as a halftone. The scene is rendered to a tiny offscreen canvas (one pixel per
 * dot), then every pixel becomes a dot whose area follows its brightness. The cube is cut into
 * a 3x3 grid of pillars that rise and fall in a staggered wave, casting shadows on a dotted
 * floor. The top of the highest pillar shows in the accent colour.
 * Original code; the look follows the owner's reference (a halftone cube hero).
 */

type Vec = [number, number, number];

const CYCLE = 12; // seconds per rise-and-settle loop
const LIGHT_CAM: Vec = normalize([-0.5, 0.72, 0.42]); // camera space: upper left, in front
const FLOOR_Y = -1;
const FLOOR_HALF = 7;
const GRID = [-1, 0, 1];

const FACES: { n: Vec; corners: Vec[] }[] = [
  { n: [1, 0, 0], corners: [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]] },
  { n: [-1, 0, 0], corners: [[-1, -1, 1], [-1, 1, 1], [-1, 1, -1], [-1, -1, -1]] },
  { n: [0, 1, 0], corners: [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]] },
  { n: [0, -1, 0], corners: [[-1, -1, 1], [-1, -1, -1], [1, -1, -1], [1, -1, 1]] },
  { n: [0, 0, 1], corners: [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]] },
  { n: [0, 0, -1], corners: [[1, -1, -1], [-1, -1, -1], [-1, 1, -1], [1, 1, -1]] },
];

function normalize([x, y, z]: Vec): Vec {
  const l = Math.hypot(x, y, z) || 1;
  return [x / l, y / l, z / l];
}

/** World to camera: yaw around y, then pitch around x. */
function rotate([x, y, z]: Vec, yaw: number, pitch: number): Vec {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const x1 = x * cy + z * sy;
  const z1 = -x * sy + z * cy;
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  return [x1, y * cp - z1 * sp, y * sp + z1 * cp];
}

/** Camera to world: the inverse of rotate(). */
function unrotate([x, y, z]: Vec, yaw: number, pitch: number): Vec {
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const y1 = y * cp + z * sp;
  const z1 = -y * sp + z * cp;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  return [x * cy - z1 * sy, y1, x * sy + z1 * cy];
}

/** Convex hull of 2D points (monotone chain). */
function hull(points: [number, number][]) {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o: number[], a: number[], b: number[]) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: [number, number][] = [];
  for (const q of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
    lower.push(q);
  }
  const upper: [number, number][] = [];
  for (const q of p.reverse()) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
    upper.push(q);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

const smoothstep = (t: number) => t * t * (3 - 2 * t);

/** How strongly the pillars move at time t: 0 a whole cube, 1 the full wave. */
function waveAt(t: number) {
  const p = (t % CYCLE) / CYCLE;
  if (p < 0.2) return 0;
  if (p < 0.34) return smoothstep((p - 0.2) / 0.14);
  if (p < 0.78) return 1;
  if (p < 0.92) return 1 - smoothstep((p - 0.78) / 0.14);
  return 0;
}

export interface HalftoneCubeProps {
  /** Distance between dot centres, in CSS pixels. */
  dotSize?: number;
  /** Accent for the top of the highest pillar, any CSS colour. */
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
      const still = reduce.matches;
      const t = still ? 5.2 : (time - start) / 1000;
      const wave = still ? 1 : waveAt(t);
      tiltX += (pointerX - tiltX) * 0.05;
      tiltY += (pointerY - tiltY) * 0.05;
      // Three-quarter view from above, swaying gently; the pointer tilts it a little.
      const yaw = Math.PI / 4 + Math.sin(t * 0.22) * 0.28 + tiltX * 0.25;
      const pitch = 0.66 + tiltY * 0.08;
      const lightWorld = unrotate(LIGHT_CAM, yaw, pitch);

      const cx = gw / 2;
      const cy = gh * focusY;
      const scale = Math.min(gw, gh) * size;
      const camera = 9;
      const project = (p: Vec): [number, number, number] => {
        const c = rotate(p, yaw, pitch);
        const k = camera / (camera - c[2]);
        return [cx + c[0] * scale * k, cy - c[1] * scale * k, c[2]];
      };
      const fillPath = (pts: number[][]) => {
        octx.beginPath();
        pts.forEach(([x, y], k) => (k ? octx.lineTo(x, y) : octx.moveTo(x, y)));
        octx.closePath();
        octx.fill();
      };

      // R = brightness, G = 255 marks the accent.
      octx.fillStyle = "#000";
      octx.fillRect(0, 0, gw, gh);

      // Floor: a large quad, brightest under the cube, fading out.
      const floor = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, z]) =>
        project([x * FLOOR_HALF, FLOOR_Y, z * FLOOR_HALF]),
      );
      const centre = project([0, FLOOR_Y, 0]);
      const glow = octx.createRadialGradient(centre[0], centre[1], 0, centre[0], centre[1], scale * 3.4);
      glow.addColorStop(0, "rgb(62,0,0)");
      glow.addColorStop(0.35, "rgb(36,0,0)");
      glow.addColorStop(0.7, "rgb(13,0,0)");
      glow.addColorStop(1, "rgb(0,0,0)");
      octx.fillStyle = glow;
      fillPath(floor);

      // Pillars: 3x3, each rising on its own phase of the wave.
      const cell = 2 / 3;
      const half = (cell / 2) * (1 - 0.06 * wave);
      const pillars: { x: number; z: number; lift: number }[] = [];
      for (const i of GRID) {
        for (const j of GRID) {
          const phase = (i + 1) * 0.9 + (j + 1) * 0.55;
          const lift = wave * 0.42 * (1 + Math.sin(t * 1.25 + phase));
          pillars.push({ x: i * cell, z: j * cell, lift });
        }
      }
      const highest = pillars.reduce((a, b) => (b.lift > a.lift ? b : a));

      // Shadows on the floor, cast along the light's direction.
      octx.fillStyle = "rgb(6,0,0)";
      for (const p of pillars) {
        const pts: [number, number][] = [];
        for (const dx of [-half, half]) {
          for (const dz of [-half, half]) {
            for (const y of [FLOOR_Y + p.lift, 1 + p.lift]) {
              const d = (y - FLOOR_Y) / lightWorld[1];
              pts.push([p.x + dx - lightWorld[0] * d, p.z + dz - lightWorld[2] * d]);
            }
          }
        }
        fillPath(hull(pts).map(([x, z]) => project([x, FLOOR_Y, z])));
      }

      // Pillar faces, far to near.
      const quads: { pts: number[][]; z: number; lum: number; accent: boolean }[] = [];
      for (const p of pillars) {
        for (const f of FACES) {
          const n = rotate(f.n, yaw, pitch);
          if (n[2] <= 0.02) continue;
          const pts: number[][] = [];
          let z = 0;
          for (const [x, y, zz] of f.corners) {
            const q = project([p.x + x * half, p.lift + y, p.z + zz * half]);
            pts.push([q[0], q[1]]);
            z += q[2];
          }
          const diffuse = Math.max(0, n[0] * LIGHT_CAM[0] + n[1] * LIGHT_CAM[1] + n[2] * LIGHT_CAM[2]);
          quads.push({
            pts,
            z: z / 4,
            lum: 0.16 + 0.84 * diffuse,
            accent: f.n[1] === 1 && p === highest && wave > 0.35,
          });
        }
      }
      quads.sort((a, b) => a.z - b.z);
      for (const q of quads) {
        octx.fillStyle = `rgb(${Math.round(q.lum * 255)},${q.accent ? 255 : 0},0)`;
        fillPath(q.pts);
      }

      // Dots.
      const px = octx.getImageData(0, 0, gw, gh).data;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const rMax = dotSize * 0.47;
      const plain = new Path2D();
      const lit = new Path2D();
      for (let gy = 0; gy < gh; gy++) {
        for (let gx = 0; gx < gw; gx++) {
          const i = (gy * gw + gx) * 4;
          const lum = px[i] / 255;
          if (lum < 0.035) continue;
          const x = gx * dotSize + dotSize / 2;
          const y = gy * dotSize + dotSize / 2;
          const r = Math.max(0.5, rMax * Math.sqrt(lum));
          const path = px[i + 1] > 128 ? lit : plain;
          path.moveTo(x + r, y);
          path.arc(x, y, r, 0, Math.PI * 2);
        }
      }
      ctx.fillStyle = "#f1f1f3";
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
