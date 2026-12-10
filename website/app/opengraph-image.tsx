import { ImageResponse } from "next/og"

export const alt = "SmolVec: make every vector count. A read-only checkup for RAG vector databases."
export const size = { width: 1200, height: 630 }
export const contentType = "image/png"

/** The preview card shown when the site is shared. */
export default function Image() {
  const cells = [0, 1, 2].flatMap((row) => [0, 1, 2].map((col) => ({ row, col })))
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          padding: 80,
          background: "#1a1918",
          backgroundImage: "radial-gradient(rgba(232,121,74,0.28) 1.5px, transparent 1.5px)",
          backgroundSize: "14px 14px",
          color: "#f4f1ec",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 20 }}>
          <div style={{ display: "flex", flexWrap: "wrap", width: 66, gap: 6 }}>
            {cells.map(({ row, col }) => (
              <div
                key={`${row}-${col}`}
                style={{
                  width: 18,
                  height: 18,
                  borderRadius: 4,
                  background: row === 0 && col === 2 ? "#e8794a" : "#efe9e1",
                  opacity: row === 0 && col === 2 ? 1 : 0.92 - (row + col) * 0.1,
                }}
              />
            ))}
          </div>
          <div style={{ fontSize: 40, fontWeight: 600 }}>SmolVec</div>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
          <div style={{ display: "flex", fontSize: 96, fontWeight: 700, letterSpacing: -3 }}>
            Make every vector&nbsp;<span style={{ color: "#e8794a" }}>count.</span>
          </div>
          <div style={{ fontSize: 34, color: "rgba(244,241,236,0.65)" }}>
            A read-only checkup for the vector index behind your RAG app.
          </div>
        </div>
      </div>
    ),
    size,
  )
}
