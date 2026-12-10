/**
 * Where the site lives and whether search engines may index it.
 *
 * SITE_URL: NEXT_PUBLIC_SITE_URL if set (a custom domain), else the production URL Vercel
 * provides automatically, else localhost.
 * SITE_PUBLIC: search engines are told to stay away until this is "1", so a deploy before
 * launch day does not show up in search results.
 */
export const SITE_URL =
  process.env.NEXT_PUBLIC_SITE_URL ??
  (process.env.VERCEL_PROJECT_PRODUCTION_URL ? `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL}` : "http://localhost:3000")

export const SITE_PUBLIC = process.env.SITE_PUBLIC === "1"
