# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Personal academic website for Zhanfeng Mo, built with Hugo and the PaperMod theme, deployed to GitHub Pages at https://mzf666.github.io/.

## Commands

- **Dev server:** `hugo server -D` (serves at localhost:1313)
- **Build:** `hugo --minify`
- **New blog post:** `hugo new posts/my-post.md`
- **Requires:** Hugo extended version

## Deployment

Push to `main` triggers `.github/workflows/deploy.yml` which builds with `hugo --minify` and deploys to `gh-pages` branch via peaceiris/actions-gh-pages.

## Architecture

### Theme

PaperMod, included as a git submodule at `themes/PaperMod/`. Clone with `--recurse-submodules`.

### Custom Layouts (override PaperMod defaults)

- `layouts/index.html` — Custom homepage with hero section (profile photo, bio, social links), research interests pills, selected publications (first 4 from data), recent blog posts (first 3), and ClustrMaps visitor globe
- `layouts/_default/publications.html` — Full publications page, groups entries by year descending
- `layouts/partials/extend_head.html` — Loads custom CSS
- `layouts/partials/visited-map.html` — ClustrMaps globe widget

### Data-Driven Content

- `data/publications.json` — Array of publication entries with fields: `title`, `authors`, `venue`, `year`, `url`, `note`. Used by both homepage and publications page templates.
- `data/visited_places.json` — Visited places data

### Content

- `content/_index.md` — Homepage front matter (photo, subtitle, about, interests, social links with inline SVG icons). No body content; all rendering is done by `layouts/index.html`.
- `content/publications/_index.md` — Publications page (uses layout `publications`)
- `content/posts/` — Blog posts with standard Hugo front matter

### Styling

- `assets/css/extended/custom.css` — PaperMod's extension point for custom CSS
- Hugo config enables `unsafe` goldmark rendering for inline HTML in markdown

### Configuration

`hugo.yaml` — Site config. Key: `params.socialIcons` for nav social links, `menu.main` for nav items (Home, Publications, Blog), `markup.goldmark.renderer.unsafe: true` for HTML in content.
