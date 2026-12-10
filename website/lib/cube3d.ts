/**
 * A tiny renderer for scenes made of axis-aligned cubes, drawn as a halftone.
 *
 * The scene is first painted onto a small offscreen canvas with one pixel per dot: the red
 * channel holds brightness and the green channel marks accent pixels. Each pixel then becomes
 * a dot on the visible canvas whose area follows that brightness. Used by the hero cube and the
 * "how it works" simulation. Original code.
 */

export type Vec = [number, number, number]

export interface Box {
  /** Centre, world units. */
  c: Vec
  /** Half the edge length. */
  h: number
  accent?: boolean
  /** Brightness multiplier, 0 to 1. */
  dim?: number
}

export interface Camera {
  yaw: number
  pitch: number
  /** Screen centre on the offscreen grid. */
  cx: number
  cy: number
  /** Grid pixels per world unit. */
  scale: number
  /** Distance for the perspective divide. */
  dist: number
}

export interface Floor {
  y: number
  half: number
  /** Radius of the bright patch under the scene, world units. */
  glow: number
}

const FACES: { n: Vec; corners: Vec[] }[] = [
  { n: [1, 0, 0], corners: [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]] },
  { n: [-1, 0, 0], corners: [[-1, -1, 1], [-1, 1, 1], [-1, 1, -1], [-1, -1, -1]] },
  { n: [0, 1, 0], corners: [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]] },
  { n: [0, -1, 0], corners: [[-1, -1, 1], [-1, -1, -1], [1, -1, -1], [1, -1, 1]] },
  { n: [0, 0, 1], corners: [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]] },
  { n: [0, 0, -1], corners: [[1, -1, -1], [-1, -1, -1], [-1, 1, -1], [1, 1, -1]] },
]

export function normalize([x, y, z]: Vec): Vec {
  const l = Math.hypot(x, y, z) || 1
  return [x / l, y / l, z / l]
}

/** Light in camera space: above, a little left, in front, so all three visible faces read. */
const LIGHT: Vec = normalize([-0.28, 0.75, 0.6])

/** World to camera: yaw around y, then pitch around x. */
export function rotate([x, y, z]: Vec, yaw: number, pitch: number): Vec {
  const cy = Math.cos(yaw), sy = Math.sin(yaw)
  const x1 = x * cy + z * sy
  const z1 = -x * sy + z * cy
  const cp = Math.cos(pitch), sp = Math.sin(pitch)
  return [x1, y * cp - z1 * sp, y * sp + z1 * cp]
}

function unrotate([x, y, z]: Vec, yaw: number, pitch: number): Vec {
  const cp = Math.cos(pitch), sp = Math.sin(pitch)
  const y1 = y * cp + z * sp
  const z1 = -y * sp + z * cp
  const cy = Math.cos(yaw), sy = Math.sin(yaw)
  return [x * cy - z1 * sy, y1, x * sy + z1 * cy]
}

/** Project a world point to the offscreen grid: [x, y, depth]; larger depth is nearer. */
export function project(cam: Camera, p: Vec): Vec {
  const c = rotate(p, cam.yaw, cam.pitch)
  const k = cam.dist / (cam.dist - c[2])
  return [cam.cx + c[0] * cam.scale * k, cam.cy - c[1] * cam.scale * k, c[2]]
}

function hull(points: [number, number][]) {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const cross = (o: number[], a: number[], b: number[]) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  const lower: [number, number][] = []
  for (const q of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop()
    lower.push(q)
  }
  const upper: [number, number][] = []
  for (const q of p.reverse()) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop()
    upper.push(q)
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1))
}

export const smoothstep = (t: number) => {
  const x = Math.min(1, Math.max(0, t))
  return x * x * (3 - 2 * x)
}

/** 0 before a, 1 after b, smooth in between. */
export const ramp = (p: number, a: number, b: number) => smoothstep((p - a) / (b - a))

/** Paint floor, shadows and boxes onto the offscreen grid. */
export function paintScene(octx: CanvasRenderingContext2D, gw: number, gh: number, cam: Camera, boxes: Box[], floor?: Floor) {
  const fill = (pts: number[][]) => {
    octx.beginPath()
    pts.forEach(([x, y], k) => (k ? octx.lineTo(x, y) : octx.moveTo(x, y)))
    octx.closePath()
    octx.fill()
  }
  octx.fillStyle = "#000"
  octx.fillRect(0, 0, gw, gh)

  if (floor) {
    const quad = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, z]) =>
      project(cam, [x * floor.half, floor.y, z * floor.half]),
    )
    const centre = project(cam, [0, floor.y, 0])
    const glow = octx.createRadialGradient(centre[0], centre[1], 0, centre[0], centre[1], cam.scale * floor.glow)
    glow.addColorStop(0, "rgb(58,0,0)")
    glow.addColorStop(0.35, "rgb(34,0,0)")
    glow.addColorStop(0.7, "rgb(12,0,0)")
    glow.addColorStop(1, "rgb(0,0,0)")
    octx.fillStyle = glow
    fill(quad)

    const light = unrotate(LIGHT, cam.yaw, cam.pitch)
    octx.fillStyle = "rgb(5,0,0)"
    for (const b of boxes) {
      const pts: [number, number][] = []
      for (const dx of [-b.h, b.h]) {
        for (const dz of [-b.h, b.h]) {
          for (const y of [b.c[1] - b.h, b.c[1] + b.h]) {
            const d = (y - floor.y) / light[1]
            pts.push([b.c[0] + dx - light[0] * d, b.c[2] + dz - light[2] * d])
          }
        }
      }
      fill(hull(pts).map(([x, z]) => project(cam, [x, floor.y, z])))
    }
  }

  paintFaces(octx, cam, boxes, (lum, accent) => `rgb(${Math.round(lum * 255)},${accent ? 255 : 0},0)`)
}

/** Draw the visible faces of the boxes, far to near; `color` turns brightness into a fill. */
export function paintFaces(
  ctx: CanvasRenderingContext2D,
  cam: Camera,
  boxes: Box[],
  color: (lum: number, accent: boolean) => string,
) {
  // Convex boxes of equal-ish size: drawing whole boxes far to near is enough.
  const order = boxes
    .map((b) => ({ b, z: rotate(b.c, cam.yaw, cam.pitch)[2] }))
    .sort((a, b) => a.z - b.z)
  for (const { b } of order) {
    for (const f of FACES) {
      const n = rotate(f.n, cam.yaw, cam.pitch)
      if (n[2] <= 0.02) continue
      const pts = f.corners.map(([x, y, z]) => {
        const q = project(cam, [b.c[0] + x * b.h, b.c[1] + y * b.h, b.c[2] + z * b.h])
        return [q[0], q[1]]
      })
      const diffuse = Math.max(0, n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2])
      ctx.fillStyle = color((0.2 + 0.8 * diffuse) * (b.dim ?? 1), !!b.accent)
      ctx.beginPath()
      pts.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)))
      ctx.closePath()
      ctx.fill()
    }
  }
}

/** Index of the box whose visible face is under grid point (x, y), nearest first; -1 if none. */
export function boxAt(cam: Camera, boxes: Box[], x: number, y: number) {
  const order = boxes
    .map((b, k) => ({ b, k, z: rotate(b.c, cam.yaw, cam.pitch)[2] }))
    .sort((a, b) => b.z - a.z)
  for (const { b, k } of order) {
    for (const f of FACES) {
      const n = rotate(f.n, cam.yaw, cam.pitch)
      if (n[2] <= 0.02) continue
      const pts = f.corners.map(([cx, cy, cz]) => project(cam, [b.c[0] + cx * b.h, b.c[1] + cy * b.h, b.c[2] + cz * b.h]))
      let inside = false
      for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
        const [xi, yi] = pts[i]
        const [xj, yj] = pts[j]
        if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside
      }
      if (inside) return k
    }
  }
  return -1
}

/** Turn the offscreen grid into dots on the visible canvas (CSS pixel coordinates). */
export function paintDots(
  ctx: CanvasRenderingContext2D,
  octx: CanvasRenderingContext2D,
  gw: number,
  gh: number,
  dotSize: number,
  colors: { plain: string; accent: string },
) {
  const px = octx.getImageData(0, 0, gw, gh).data
  const rMax = dotSize * 0.47
  const plain = new Path2D()
  const lit = new Path2D()
  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      const i = (gy * gw + gx) * 4
      const lum = px[i] / 255
      if (lum < 0.035) continue
      const x = gx * dotSize + dotSize / 2
      const y = gy * dotSize + dotSize / 2
      const r = Math.max(0.5, rMax * Math.sqrt(lum))
      const path = px[i + 1] > 128 ? lit : plain
      path.moveTo(x + r, y)
      path.arc(x, y, r, 0, Math.PI * 2)
    }
  }
  ctx.fillStyle = colors.plain
  ctx.fill(plain)
  ctx.fillStyle = colors.accent
  ctx.fill(lit)
}

/** Equal 3x3x3 cubelets of a cube of edge 2, pushed apart by `gap` (0 = whole cube). */
export function cubelets(gap: number, centre: Vec = [0, 0, 0], size = 1): (Box & { i: Vec })[] {
  const cell = (2 / 3) * size
  const out: (Box & { i: Vec })[] = []
  for (const x of [-1, 0, 1]) {
    for (const y of [-1, 0, 1]) {
      for (const z of [-1, 0, 1]) {
        const step = cell * (1 + gap)
        out.push({
          i: [x, y, z],
          c: [centre[0] + x * step, centre[1] + y * step, centre[2] + z * step],
          h: cell / 2,
        })
      }
    }
  }
  return out
}

export const ACCENT = "#e8794a"
export const PLAIN = "#efe9e1"
