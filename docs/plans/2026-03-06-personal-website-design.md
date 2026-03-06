# Personal Academic Website — Design Document

**Date:** 2026-03-06
**Author:** Zhanfeng Mo
**Status:** Approved

## Overview

Build a personal academic website hosted on GitHub Pages using Hugo with the PaperMod theme. Apple-inspired minimal design with clean typography, generous whitespace, and light/dark mode toggle.

**Reference:** https://lilianweng.github.io (for general feel, not exact copy)

## Technology Stack

- **Static site generator:** Hugo
- **Theme:** PaperMod (git submodule)
- **Map library:** Leaflet.js (open-source, no API key)
- **Map tiles:** CartoDB Positron (light) / CartoDB Dark Matter (dark)
- **BibTeX parsing:** Python or Node script at build time, converting .bib to Hugo data file
- **Hosting:** GitHub Pages via `gh-pages` branch
- **CI/CD:** GitHub Actions (Hugo build + deploy)

## Site Structure

```
site/
├── config.yml
├── content/
│   ├── _index.md              # Homepage (bio, photo, interests)
│   ├── publications/
│   │   └── _index.md          # Publications page
│   └── posts/                 # Blog posts
│       └── *.md
├── data/
│   ├── publications.bib       # BibTeX source
│   └── visited_places.json    # Map pin data
├── layouts/
│   ├── _default/baseof.html
│   ├── page/
│   │   ├── home.html          # Custom homepage layout
│   │   └── publications.html  # BibTeX-rendered publications
│   └── shortcodes/
│       └── visited-map.html   # Leaflet map shortcode
├── static/
│   ├── images/profile.jpg
│   └── css/custom.css         # Apple-style overrides
└── themes/PaperMod/           # Git submodule
```

## Navigation

Home | Publications | Blog | [dark mode toggle]

## Pages

### Homepage (single scrollable page)

1. **Header:** Photo (circular, ~150px) + Name + Title + Institution + Social links (GitHub, Google Scholar, Email, Phone)
2. **About:** 2-3 sentences
3. **Research Interests:** Clean list or pill/tag style
4. **Recent Publications:** 3-5 most recent, with "View all" link
5. **Recent Posts:** Latest blog posts (if any), with "View all" link
6. **Visited Places Map:** Interactive Leaflet.js world map with color-coded pins at bottom of page

### Publications Page

- Source: `publications.bib` parsed at build time
- Display: Title (linked), authors (own name bolded), venue, year
- Grouped by year, newest first
- Google Scholar profile link at top

### Blog

- Standard PaperMod blog layout
- Markdown posts in `content/posts/`
- Archive, tags, search (PaperMod built-in)

## Map Feature

- **Library:** Leaflet.js loaded via CDN
- **Data format:** `data/visited_places.json`
  ```json
  [
    {"name": "NTU Singapore", "lat": 1.34, "lng": 103.68, "type": "home", "note": "Home institution"},
    {"name": "ICML 2025", "lat": 48.86, "lng": 2.35, "type": "conference", "note": "Paper presentation"}
  ]
  ```
- **Pin colors:** By type (home, conference, collaboration, travel)
- **Interaction:** Click pin to see name and note
- **Dark mode:** Map tiles switch with site theme

## Design Principles

- **Typography:** System font stack (-apple-system, SF Pro, Segoe UI)
- **Colors:** Light mode default, dark mode toggle. Subtle blue accent for links.
- **Spacing:** Wide margins, generous padding — Apple-style restraint
- **Photo:** Circular crop with subtle shadow
- **Responsiveness:** Mobile-first, works on all screen sizes

## Deployment

- GitHub Action triggers on push to `main`
- Runs Hugo build
- Deploys to `gh-pages` branch via `peaceiris/actions-gh-pages`
- Site accessible at `username.github.io/repo-name`
