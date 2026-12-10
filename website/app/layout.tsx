import type { Metadata } from "next"
import { Geist, Geist_Mono, Instrument_Serif } from "next/font/google"

import "./globals.css"
import { cn } from "@/lib/utils"
import { DitherBackground } from "@/components/dither-background"
import { SITE_PUBLIC, SITE_URL } from "@/lib/site"

const geist = Geist({ subsets: ["latin"], variable: "--font-sans" })
const fontMono = Geist_Mono({ subsets: ["latin"], variable: "--font-mono" })
const instrument = Instrument_Serif({
  subsets: ["latin"],
  weight: ["400"],
  style: ["normal", "italic"],
  variable: "--font-instrument",
})

const description =
  "Find the broken, duplicate, stale and unreachable chunks in your vector index, and see how far it can shrink without changing your results. Read-only, on your own machine."

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: "SmolVec: make every vector count",
  description,
  openGraph: { title: "SmolVec: make every vector count", description, type: "website", siteName: "SmolVec" },
  twitter: { card: "summary_large_image", title: "SmolVec: make every vector count", description },
  robots: SITE_PUBLIC ? undefined : { index: false, follow: false },
}

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode
}>) {
  return (
    <html
      lang="en"
      className={cn("dark antialiased", fontMono.variable, geist.variable, instrument.variable)}
    >
      <body className="bg-canvas text-foreground">
        <DitherBackground />
        {children}
      </body>
    </html>
  )
}
