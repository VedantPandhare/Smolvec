# SmolVec website

The project site: Next.js (App Router) and Tailwind, with shadcn/ui and the `@prestige` registry
(`stat-card`). The hero cube (`components/halftone-cube.tsx`) is our own canvas code. Every
number on the page comes from `docs/benchmarks.md` and `docs/demo-data.md` in this repo.

```bash
npm install
npm run dev      # http://localhost:3000
npm run build    # static pages, no server code
```

**Deploy (launch day):**
1. In Vercel, import the GitHub repo.
2. Set **Root Directory** to `website`. The framework is detected as Next.js, and the default
   build settings work.

There are no environment variables. If a Prestige Pro component is added later, its licence
key goes in an environment variable, never in the repo.
