"use client"

import { HardDrive, Ruler } from "lucide-react"
import { StatCard } from "@/components/prestigeui/stat-card"

/*
 * Measured on BEIR SciFact (5,183 abstracts) with nomic-embed-text-v1.5, 768 dims.
 * Memory is vectors only: 5,183 x 768 x bytes per value. Overlap@10 is tolerance-aware,
 * with SciFact's real test queries. Source: docs/benchmarks.md in the repository.
 */
const memory = [
  { label: "float32", value: 15.92 },
  { label: "float16", value: 7.96 },
  { label: "int8", value: 3.98 },
]

const dimensionCuts = [
  { label: "768 dims", value: 1 },
  { label: "512 dims", value: 0.834 },
  { label: "256 dims", value: 0.686 },
  { label: "128 dims", value: 0.545 },
]

export function ShrinkStats() {
  return (
    <div className="grid gap-4 md:grid-cols-2">
      <StatCard
        label="Index memory, int8"
        icon={HardDrive}
        data={memory}
        format={{ style: "unit", unit: "megabyte", maximumFractionDigits: 1 }}
        period="Same top-10 results"
        goodDirection="down"
        baseWord="at"
        pointName="setting"
        tone="forest"
      />
      <StatCard
        label="Top-10 kept when cutting dimensions"
        icon={Ruler}
        data={dimensionCuts}
        format={{ style: "percent", maximumFractionDigits: 1 }}
        period="Real queries"
        baseWord="at"
        pointName="setting"
        tone="ember"
      />
    </div>
  )
}
