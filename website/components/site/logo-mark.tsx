import { cn } from "@/lib/utils"

/** The SmolVec mark: the cube seen from the front, a 3x3 grid of pieces with one in ember. */
export function LogoMark({ size = 24, className }: { size?: number; className?: string }) {
  const cells = [0, 1, 2].flatMap((row) => [0, 1, 2].map((col) => ({ row, col })))
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden className={cn("shrink-0", className)}>
      {cells.map(({ row, col }) => {
        const accent = row === 0 && col === 2
        return (
          <rect
            key={`${row}-${col}`}
            x={col * 8 + 0.75}
            y={row * 8 + 0.75}
            width={6.5}
            height={6.5}
            rx={1.6}
            fill={accent ? "#e8794a" : "#efe9e1"}
            fillOpacity={accent ? 1 : 0.92 - (row + col) * 0.1}
          />
        )
      })}
    </svg>
  )
}
