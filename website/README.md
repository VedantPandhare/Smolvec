# SmolVec website

The project site: Next.js (App Router) and Tailwind, with shadcn/ui and the `@prestige` registry
(`stat-card`). The hero cube (`components/split-cube.tsx`), the how-it-works simulation and the dither
background are our own canvas code. Every
number on the page comes from `docs/benchmarks.md` and `docs/demo-data.md` in this repo.

```bash
npm install
npm run dev      # http://localhost:3000
npm run build    # static pages, no server code
```

## Deploy on Vercel

1. In Vercel: **Add New → Project**, import the GitHub repo `VedantPandhare/Smolvec` (Vercel can
   read private repos once you grant it access).
2. Set **Root Directory** to `website`. Next.js is detected; keep the default build and output
   settings. Node 20 or newer.
3. Deploy. Every push to `main` then redeploys; other branches get preview URLs.

Environment variables (Project → Settings → Environment Variables):

| Variable | When | Effect |
|---|---|---|
| `SITE_PUBLIC` | set to `1` on launch day | Until then robots.txt and the page metadata ask search engines not to index the site. |
| `NEXT_PUBLIC_SITE_URL` | only with a custom domain | Base URL for links in the share card and sitemap. Without it the Vercel production URL is used. |

Neither is a secret. After changing one, redeploy.

Until launch, the site is reachable by anyone with its URL, even with indexing off. Its GitHub links
return 404 while the repo is private, and `pip install smolvec` gets the 0.0.1 placeholder. For a
private preview, turn on **Settings → Deployment Protection → Vercel Authentication** for all
deployments (on the Hobby plan this covers preview URLs; check the plan for production).

The pages are static (no server code). `app/opengraph-image.tsx` builds the share card,
`app/icon.svg` is the favicon, and the portrait is `public/vedant.png`.
