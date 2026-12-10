"use client"

import { Binary, HardDrive, Ruler, Target } from "lucide-react"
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

// Binary codes (3.1% of the memory), rescored from a shortlist 1x or 8x the top 10.
const binary = [
  { label: "1x shortlist", value: 0.529 },
  { label: "8x shortlist", value: 0.925 },
]

// e5-small-v2 on SciFact: hit@10 of the real test queries, without and with e5's prefixes.
const prefixes = [
  { label: "no prefixes", value: 0.8 },
  { label: "query: / passage:", value: 0.827 },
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
      <StatCard
        label="Top-10 kept, binary with oversampling"
        icon={Binary}
        data={binary}
        format={{ style: "percent", maximumFractionDigits: 1 }}
        period="3.1% of the memory"
        baseWord="with a"
        pointName="setting"
        tone="cobalt"
      />
      <StatCard
        label="Hit@10 with the model's prefixes"
        icon={Target}
        data={prefixes}
        format={{ style: "percent", maximumFractionDigits: 1 }}
        period="e5-small-v2"
        baseWord="with"
        pointName="setting"
        tone="cobalt"
      />
    </div>
  )
}
