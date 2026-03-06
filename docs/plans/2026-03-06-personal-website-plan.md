# Personal Academic Website Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a Hugo-based personal academic website with PaperMod theme, publications from BibTeX, interactive Leaflet.js map, blog section, and GitHub Pages deployment.

**Architecture:** Hugo static site generator with PaperMod theme (git submodule). Custom layouts for homepage (hero + sections) and publications page (BibTeX-parsed). Leaflet.js map embedded via Hugo shortcode. GitHub Actions for CI/CD to `gh-pages`.

**Tech Stack:** Hugo, PaperMod theme, Leaflet.js, HTML/CSS/JS, GitHub Actions

---

### Task 1: Initialize Git Repository and Hugo Project

**Files:**
- Create: `.gitignore`
- Create: `hugo.yaml` (Hugo config)

**Step 1: Initialize git repo**

Run: `cd /Users/eric/Documents/Projects/web_page && git init`
Expected: `Initialized empty Git repository`

**Step 2: Create .gitignore**

```gitignore
public/
resources/
.hugo_build.lock
.DS_Store
node_modules/
```

**Step 3: Install Hugo (if not installed)**

Run: `brew install hugo`
Expected: Hugo installed or already installed message.

Run: `hugo version`
Expected: Version output confirming Hugo is available.

**Step 4: Initialize Hugo site in current directory**

Run: `hugo new site . --force`
Expected: Hugo site scaffolded in current directory (--force because directory is not empty).

**Step 5: Add PaperMod theme as git submodule**

Run: `git submodule add --depth=1 https://github.com/adityatelange/hugo-PaperMod.git themes/PaperMod`
Expected: Theme cloned into `themes/PaperMod/`.

**Step 6: Create hugo.yaml config**

```yaml
baseURL: "https://mzf666.github.io/"
languageCode: en-us
title: Zhanfeng Mo
theme: PaperMod

params:
  env: production
  defaultTheme: auto
  showBreadCrumbs: false
  showReadingTime: true
  showShareButtons: false
  showPostNavLinks: true
  showCodeCopyButtons: true
  showToc: true
  homeInfoParams:
    enabled: false
  socialIcons:
    - name: github
      url: "https://github.com/mzf666"
    - name: googlescholar
      url: "https://scholar.google.com/citations?user=DhN2kNoAAAAJ"
    - name: email
      url: "mailto:ZHANFENG001@ntu.edu.sg"
  assets:
    favicon: "/favicon.ico"
    disableFingerprinting: true
  label:
    text: "Zhanfeng Mo"

menu:
  main:
    - identifier: home
      name: Home
      url: /
      weight: 1
    - identifier: publications
      name: Publications
      url: /publications/
      weight: 2
    - identifier: blog
      name: Blog
      url: /posts/
      weight: 3

markup:
  goldmark:
    renderer:
      unsafe: true

outputs:
  home:
    - HTML
    - RSS
    - JSON
```

**Step 7: Commit**

```bash
git add .gitignore hugo.yaml themes/PaperMod docs/
git commit -m "feat: initialize Hugo project with PaperMod theme"
```

---

### Task 2: Create Custom Homepage Layout

**Files:**
- Create: `layouts/index.html`
- Create: `content/_index.md`
- Create: `static/css/custom.css`

**Step 1: Create the homepage layout**

Create `layouts/index.html`:

```html
{{ define "main" }}
<div class="home-container">
  <!-- Hero Section -->
  <section class="hero">
    <div class="hero-content">
      <div class="hero-photo">
        {{ if .Params.photo }}
        <img src="{{ .Params.photo }}" alt="{{ .Site.Title }}" class="profile-photo" />
        {{ end }}
      </div>
      <div class="hero-text">
        <h1>{{ .Site.Title }}</h1>
        {{ with .Params.subtitle }}<p class="subtitle">{{ . }}</p>{{ end }}
        {{ with .Params.institution }}<p class="institution">{{ . }}</p>{{ end }}
        <div class="social-links">
          {{ range .Params.social }}
          <a href="{{ .url }}" target="_blank" rel="noopener" title="{{ .name }}">
            {{ .icon | safeHTML }}
            <span>{{ .name }}</span>
          </a>
          {{ end }}
        </div>
      </div>
    </div>
  </section>

  <!-- About Section -->
  {{ with .Params.about }}
  <section class="home-section">
    <h2>About</h2>
    <p>{{ . | safeHTML }}</p>
  </section>
  {{ end }}

  <!-- Research Interests -->
  {{ with .Params.interests }}
  <section class="home-section">
    <h2>Research Interests</h2>
    <div class="interests-list">
      {{ range . }}
      <span class="interest-pill">{{ . }}</span>
      {{ end }}
    </div>
  </section>
  {{ end }}

  <!-- Recent Publications -->
  {{ with .Site.Data.publications }}
  <section class="home-section">
    <h2>Selected Publications</h2>
    <div class="publications-list">
      {{ range first 5 . }}
      <div class="pub-entry">
        <div class="pub-year">{{ .year }}</div>
        <div class="pub-details">
          <a href="{{ .url }}" target="_blank" class="pub-title">{{ .title }}</a>
          <p class="pub-authors">{{ .authors | safeHTML }}</p>
          <p class="pub-venue">{{ .venue }}{{ with .note }} — <strong>{{ . }}</strong>{{ end }}</p>
        </div>
      </div>
      {{ end }}
    </div>
    <a href="/publications/" class="view-all">View all publications →</a>
  </section>
  {{ end }}

  <!-- Recent Blog Posts -->
  {{ $posts := where .Site.RegularPages "Section" "posts" }}
  {{ if $posts }}
  <section class="home-section">
    <h2>Recent Posts</h2>
    <div class="posts-list">
      {{ range first 3 $posts }}
      <a href="{{ .Permalink }}" class="post-entry">
        <span class="post-title">{{ .Title }}</span>
        <span class="post-date">{{ .Date.Format "Jan 2006" }}</span>
      </a>
      {{ end }}
    </div>
    <a href="/posts/" class="view-all">View all posts →</a>
  </section>
  {{ end }}

  <!-- Visited Places Map -->
  {{ if .Site.Data.visited_places }}
  <section class="home-section">
    <h2>Visited Places</h2>
    {{ partial "visited-map.html" . }}
  </section>
  {{ end }}
</div>
{{ end }}
```

**Step 2: Create homepage content**

Create `content/_index.md`:

```yaml
---
title: "Home"
photo: "/images/profile.jpg"
subtitle: "Ph.D. Candidate in Computer Science"
institution: "Nanyang Technological University, Singapore"
about: "I am a Ph.D. candidate in Computer Science at Nanyang Technological University. My research focuses on LLM post-training, multi-agent systems, and learning theory. I am passionate about developing efficient and scalable methods for training and deploying large language models."
interests:
  - LLM Post-training
  - Multi-Agent LLM
  - Long-Term Memory
  - Learning Theory
  - Neural Network Pruning
social:
  - name: GitHub
    url: "https://github.com/mzf666"
    icon: '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.87a3.37 3.37 0 0 0-.94-2.61c3.14-.35 6.44-1.54 6.44-7A5.44 5.44 0 0 0 20 4.77 5.07 5.07 0 0 0 19.91 1S18.73.65 16 2.48a13.38 13.38 0 0 0-7 0C6.27.65 5.09 1 5.09 1A5.07 5.07 0 0 0 5 4.77a5.44 5.44 0 0 0-1.5 3.78c0 5.42 3.3 6.61 6.44 7A3.37 3.37 0 0 0 9 18.13V22"></path></svg>'
  - name: Google Scholar
    url: "https://scholar.google.com/citations?user=DhN2kNoAAAAJ"
    icon: '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M12 24a7 7 0 1 1 0-14 7 7 0 0 1 0 14zm0-24L0 9.5l4.838 3.94A8 8 0 0 1 12 9a8 8 0 0 1 7.162 4.44L24 9.5z"/></svg>'
  - name: Email
    url: "mailto:ZHANFENG001@ntu.edu.sg"
    icon: '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 4h16c1.1 0 2 .9 2 2v12c0 1.1-.9 2-2 2H4c-1.1 0-2-.9-2-2V6c0-1.1.9-2 2-2z"></path><polyline points="22,6 12,13 2,6"></polyline></svg>'
---
```

**Step 3: Create custom CSS**

Create `static/css/custom.css` — Apple-inspired minimal styles:

```css
/* Apple-style system font stack */
:root {
  --font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  --accent: #0071e3;
  --accent-hover: #0077ed;
  --bg-secondary: #f5f5f7;
  --text-secondary: #86868b;
  --border-color: #d2d2d7;
  --radius: 12px;
  --max-width: 780px;
}

.dark {
  --bg-secondary: #1d1d1f;
  --text-secondary: #a1a1a6;
  --border-color: #424245;
}

body {
  font-family: var(--font-family);
  -webkit-font-smoothing: antialiased;
}

/* Home Container */
.home-container {
  max-width: var(--max-width);
  margin: 0 auto;
  padding: 0 1.5rem;
}

/* Hero Section */
.hero {
  padding: 3rem 0 2rem;
}

.hero-content {
  display: flex;
  align-items: center;
  gap: 2.5rem;
}

.profile-photo {
  width: 150px;
  height: 150px;
  border-radius: 50%;
  object-fit: cover;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
  flex-shrink: 0;
}

.hero-text h1 {
  font-size: 2.2rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin: 0 0 0.3rem;
}

.subtitle {
  font-size: 1.15rem;
  color: var(--text-secondary);
  margin: 0 0 0.15rem;
  font-weight: 400;
}

.institution {
  font-size: 1rem;
  color: var(--text-secondary);
  margin: 0 0 1rem;
}

.social-links {
  display: flex;
  gap: 1rem;
  flex-wrap: wrap;
}

.social-links a {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  font-size: 0.9rem;
  color: var(--accent);
  text-decoration: none;
  transition: color 0.2s;
}

.social-links a:hover {
  color: var(--accent-hover);
}

/* Sections */
.home-section {
  padding: 2rem 0;
  border-top: 1px solid var(--border-color);
}

.home-section h2 {
  font-size: 1.5rem;
  font-weight: 600;
  letter-spacing: -0.01em;
  margin: 0 0 1.2rem;
}

/* Research Interests */
.interests-list {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
}

.interest-pill {
  background: var(--bg-secondary);
  padding: 0.4rem 1rem;
  border-radius: 100px;
  font-size: 0.9rem;
  font-weight: 500;
}

/* Publications */
.pub-entry {
  display: flex;
  gap: 1.2rem;
  padding: 0.8rem 0;
}

.pub-year {
  font-size: 0.85rem;
  color: var(--text-secondary);
  font-weight: 600;
  min-width: 3rem;
  padding-top: 0.15rem;
}

.pub-title {
  font-weight: 600;
  font-size: 1rem;
  text-decoration: none;
  color: var(--accent);
  line-height: 1.4;
}

.pub-title:hover {
  text-decoration: underline;
}

.pub-authors, .pub-venue {
  font-size: 0.88rem;
  color: var(--text-secondary);
  margin: 0.2rem 0 0;
  line-height: 1.4;
}

/* Blog Posts */
.posts-list {
  display: flex;
  flex-direction: column;
}

.post-entry {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  padding: 0.6rem 0;
  text-decoration: none;
  border-bottom: 1px solid var(--border-color);
}

.post-entry:last-child {
  border-bottom: none;
}

.post-title {
  font-weight: 500;
  color: var(--content);
}

.post-date {
  font-size: 0.85rem;
  color: var(--text-secondary);
}

/* View All Link */
.view-all {
  display: inline-block;
  margin-top: 1rem;
  font-size: 0.9rem;
  color: var(--accent);
  text-decoration: none;
  font-weight: 500;
}

.view-all:hover {
  text-decoration: underline;
}

/* Map Section */
#visited-map {
  width: 100%;
  height: 420px;
  border-radius: var(--radius);
  overflow: hidden;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06);
}

.dark #visited-map {
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.3);
}

/* Responsive */
@media (max-width: 640px) {
  .hero-content {
    flex-direction: column;
    text-align: center;
  }

  .social-links {
    justify-content: center;
  }

  .hero-text h1 {
    font-size: 1.8rem;
  }

  .pub-entry {
    flex-direction: column;
    gap: 0.2rem;
  }

  .pub-year {
    min-width: unset;
  }
}
```

**Step 4: Add custom CSS to Hugo config**

Add to `hugo.yaml` under `params`:

```yaml
params:
  assets:
    customCSS:
      - css/custom.css
```

Note: PaperMod loads custom CSS via `layouts/partials/extend_head.html`. Create this file:

Create `layouts/partials/extend_head.html`:

```html
<link rel="stylesheet" href="{{ "css/custom.css" | absURL }}" />
```

**Step 5: Add placeholder profile photo**

Run: `mkdir -p static/images`

Place your profile photo at `static/images/profile.jpg`. For now, create a placeholder:

Run: `touch static/images/.gitkeep`

**Step 6: Test locally**

Run: `hugo server -D`
Expected: Site builds and serves at `http://localhost:1313/`. Homepage shows hero section with name, subtitle, about, and interests.

**Step 7: Commit**

```bash
git add layouts/index.html content/_index.md static/css/custom.css layouts/partials/extend_head.html static/images/.gitkeep
git commit -m "feat: add custom homepage with hero, about, and interests sections"
```

---

### Task 3: Create Publications Data and Page

**Files:**
- Create: `data/publications.json`
- Create: `layouts/_default/publications.html`
- Create: `content/publications/_index.md`

**Step 1: Create publications data file**

Create `data/publications.json` (extracted from `pub.tex`):

```json
[
  {
    "title": "Multi-Agent Tool-Integrated Policy Optimization",
    "authors": "<strong>Zhanfeng Mo</strong>, Xingxuan Li, Lidong Bing",
    "venue": "Arxiv Preprint",
    "year": "2025",
    "url": "https://arxiv.org/abs/2510.04678",
    "note": ""
  },
  {
    "title": "Probabilistic Neural Pruning via Sparsity Evolutionary Fokker-Planck-Kolmogorov Equation",
    "authors": "<strong>Zhanfeng Mo</strong>, Haosen Shi, Sinno Jialin Pan",
    "venue": "ICLR 2025",
    "year": "2025",
    "url": "https://openreview.net/forum?id=hJ1BaJ5ELp",
    "note": "Spotlight top 1.4%"
  },
  {
    "title": "Parameter and Memory Efficient Pretraining via Low-rank Riemannian Optimization",
    "authors": "<strong>Zhanfeng Mo</strong>, Long-Kai Huang, Sinno Jialin Pan",
    "venue": "ICLR 2025",
    "year": "2025",
    "url": "https://openreview.net/forum?id=i0zzO7Hslk",
    "note": ""
  },
  {
    "title": "Generalization Error Bound for an SGD Family via a Gaussian Approximation Method",
    "authors": "Hao Chen, <strong>Zhanfeng Mo</strong>, Zhouwang Yang",
    "venue": "Int. J. Appl. Math. Comput. Sci.",
    "year": "2025",
    "url": "https://doi.org/10.61822/amcs-2025-0018",
    "note": ""
  },
  {
    "title": "First Try Matters: Revisiting the Role of Reflection in Reasoning Models",
    "authors": "Liwei Kang, Yue Deng, Yao Xiao, <strong>Zhanfeng Mo</strong>, Wee Sun Lee, Lidong Bing",
    "venue": "Arxiv Preprint",
    "year": "2025",
    "url": "https://arxiv.org/abs/2510.08308",
    "note": ""
  },
  {
    "title": "Causality-driven candidate identification for reliable DNA methylation biomarker discovery",
    "authors": "Xinlu Tang, Rui Guo, <strong>Zhanfeng Mo</strong>, Wenli Fu, Xiaohua Qian",
    "venue": "Nature Communications",
    "year": "2025",
    "url": "https://www.nature.com/articles/s41467-025-56054-y",
    "note": ""
  },
  {
    "title": "Graph Principal Flow Network for Conditional Graph Generation",
    "authors": "<strong>Zhanfeng Mo</strong>, Tianze Luo, Sinno Jialin Pan",
    "venue": "WWW 2024",
    "year": "2024",
    "url": "https://doi.org/10.1145/3589334.3645570",
    "note": ""
  },
  {
    "title": "Fast Graph Generation via Spectral Diffusion",
    "authors": "Tianze Luo, <strong>Zhanfeng Mo</strong>, Sinno Jialin Pan",
    "venue": "IEEE T-PAMI",
    "year": "2024",
    "url": "https://arxiv.org/abs/2211.08892",
    "note": ""
  },
  {
    "title": "Learning Adaptive Graph Transforms: Meta-Framelet-based Graph Convolutional Network",
    "authors": "Tianze Luo, <strong>Zhanfeng Mo</strong>, Sinno Jialin Pan",
    "venue": "ICLR 2024",
    "year": "2024",
    "url": "https://openreview.net/pdf?id=5RielfrDkP",
    "note": ""
  },
  {
    "title": "Pruning via Sparsity-indexed ODE: a Continuous Sparsity Viewpoint",
    "authors": "<strong>Zhanfeng Mo</strong>, Haosen Shi, Sinno Jialin Pan",
    "venue": "ICML 2023",
    "year": "2023",
    "url": "https://openreview.net/forum?id=xN4eYXdY64",
    "note": ""
  },
  {
    "title": "Group-shrinkage feature selection with a spatial network for mining DNA methylation data",
    "authors": "Xinlu Tang, <strong>Zhanfeng Mo</strong>, Cheng Chang, Xiaohua Qian",
    "venue": "Computers in Biology and Medicine",
    "year": "2023",
    "url": "https://doi.org/10.1016/j.compbiomed.2023.106573",
    "note": ""
  },
  {
    "title": "Theoretical Investigation of Generalization Bound for Residual Networks",
    "authors": "Hao Chen, <strong>Zhanfeng Mo</strong>, Zhouwang Yang, Xiao Wang",
    "venue": "IJCAI 2019",
    "year": "2019",
    "url": "https://www.ijcai.org/proceedings/2019/288",
    "note": "Oral"
  }
]
```

**Step 2: Create publications page layout**

Create `layouts/_default/publications.html`:

```html
{{ define "main" }}
<div class="home-container">
  <section class="publications-page">
    <h1>Publications</h1>
    <p class="scholar-link">
      <a href="https://scholar.google.com/citations?user=DhN2kNoAAAAJ" target="_blank" rel="noopener">
        View full profile on Google Scholar →
      </a>
    </p>

    {{ $pubs := .Site.Data.publications }}
    {{ $years := slice }}
    {{ range $pubs }}
      {{ $years = $years | append .year }}
    {{ end }}
    {{ $years = $years | uniq }}

    {{ range $year := $years }}
    <div class="pub-year-group">
      <h2 class="pub-year-heading">{{ $year }}</h2>
      {{ range $pubs }}
        {{ if eq .year $year }}
        <div class="pub-entry">
          <div class="pub-details">
            <a href="{{ .url }}" target="_blank" class="pub-title">{{ .title }}</a>
            <p class="pub-authors">{{ .authors | safeHTML }}</p>
            <p class="pub-venue">{{ .venue }}{{ with .note }} — <strong>{{ . }}</strong>{{ end }}</p>
          </div>
        </div>
        {{ end }}
      {{ end }}
    </div>
    {{ end }}
  </section>
</div>
{{ end }}
```

**Step 3: Create publications content file**

Create `content/publications/_index.md`:

```yaml
---
title: "Publications"
layout: "publications"
---
```

**Step 4: Add publications page styles to custom.css**

Append to `static/css/custom.css`:

```css
/* Publications Page */
.publications-page h1 {
  font-size: 2rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin: 2rem 0 0.5rem;
}

.scholar-link {
  margin-bottom: 2rem;
}

.scholar-link a {
  color: var(--accent);
  text-decoration: none;
  font-weight: 500;
}

.scholar-link a:hover {
  text-decoration: underline;
}

.pub-year-heading {
  font-size: 1.2rem;
  font-weight: 600;
  color: var(--text-secondary);
  margin: 1.5rem 0 0.5rem;
  padding-bottom: 0.3rem;
  border-bottom: 1px solid var(--border-color);
}
```

**Step 5: Test locally**

Run: `hugo server -D`
Expected: Navigate to `/publications/` — shows all publications grouped by year.

**Step 6: Commit**

```bash
git add data/publications.json layouts/_default/publications.html content/publications/_index.md static/css/custom.css
git commit -m "feat: add publications page with data from BibTeX"
```

---

### Task 4: Create Visited Places Map

**Files:**
- Create: `data/visited_places.json`
- Create: `layouts/partials/visited-map.html`

**Step 1: Create map data**

Create `data/visited_places.json` with placeholder data (user will fill in actual places):

```json
[
  {
    "name": "Nanyang Technological University",
    "lat": 1.3483,
    "lng": 103.6831,
    "type": "home",
    "note": "Ph.D. studies"
  },
  {
    "name": "University of Science and Technology of China",
    "lat": 31.8227,
    "lng": 117.2776,
    "type": "education",
    "note": "B.S. in Statistics"
  },
  {
    "name": "Shanghai",
    "lat": 31.2304,
    "lng": 121.4737,
    "type": "work",
    "note": "Research internship"
  }
]
```

**Step 2: Create the map partial**

Create `layouts/partials/visited-map.html`:

```html
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

<div id="visited-map"></div>

<script>
(function() {
  const places = {{ .Site.Data.visited_places | jsonify }};

  const lightTiles = 'https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png';
  const darkTiles = 'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png';

  const isDark = document.body.classList.contains('dark');
  const tileUrl = isDark ? darkTiles : lightTiles;

  const map = L.map('visited-map', {
    scrollWheelZoom: false,
    zoomControl: true
  }).setView([20, 80], 3);

  let tileLayer = L.tileLayer(tileUrl, {
    attribution: '&copy; <a href="https://carto.com/">CARTO</a>',
    maxZoom: 18
  }).addTo(map);

  const pinColors = {
    home: '#e63946',
    education: '#457b9d',
    conference: '#2a9d8f',
    work: '#e9c46a',
    travel: '#264653'
  };

  places.forEach(function(place) {
    const color = pinColors[place.type] || '#0071e3';
    const marker = L.circleMarker([place.lat, place.lng], {
      radius: 7,
      fillColor: color,
      color: '#fff',
      weight: 2,
      opacity: 1,
      fillOpacity: 0.85
    }).addTo(map);

    marker.bindPopup('<strong>' + place.name + '</strong>' + (place.note ? '<br>' + place.note : ''));
  });

  // Watch for dark mode toggle
  const observer = new MutationObserver(function() {
    const nowDark = document.body.classList.contains('dark');
    map.removeLayer(tileLayer);
    tileLayer = L.tileLayer(nowDark ? darkTiles : lightTiles, {
      attribution: '&copy; <a href="https://carto.com/">CARTO</a>',
      maxZoom: 18
    }).addTo(map);
  });

  observer.observe(document.body, { attributes: true, attributeFilter: ['class'] });
})();
</script>
```

**Step 3: Test locally**

Run: `hugo server -D`
Expected: Homepage shows interactive map at bottom with pins for NTU, USTC, and Shanghai.

**Step 4: Commit**

```bash
git add data/visited_places.json layouts/partials/visited-map.html
git commit -m "feat: add interactive Leaflet.js visited places map"
```

---

### Task 5: Set Up Blog Section

**Files:**
- Create: `content/posts/_index.md`
- Create: `content/posts/hello-world.md` (starter post)

**Step 1: Create posts index**

Create `content/posts/_index.md`:

```yaml
---
title: "Blog"
---
```

**Step 2: Create a starter blog post**

Create `content/posts/hello-world.md`:

```yaml
---
title: "Hello World"
date: 2026-03-06
draft: false
tags: ["general"]
summary: "Welcome to my personal blog."
---

Welcome to my blog! I'll be sharing thoughts on machine learning research, LLM post-training, and other topics I find interesting.
```

**Step 3: Test locally**

Run: `hugo server -D`
Expected: Blog link in nav works, shows the hello-world post.

**Step 4: Commit**

```bash
git add content/posts/
git commit -m "feat: add blog section with starter post"
```

---

### Task 6: GitHub Actions Deployment

**Files:**
- Create: `.github/workflows/deploy.yml`

**Step 1: Create GitHub Actions workflow**

Create `.github/workflows/deploy.yml`:

```yaml
name: Deploy Hugo Site

on:
  push:
    branches:
      - main

permissions:
  contents: write

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout
        uses: actions/checkout@v4
        with:
          submodules: true
          fetch-depth: 0

      - name: Setup Hugo
        uses: peaceiris/actions-hugo@v3
        with:
          hugo-version: "latest"
          extended: true

      - name: Build
        run: hugo --minify

      - name: Deploy
        uses: peaceiris/actions-gh-pages@v4
        with:
          github_token: ${{ secrets.GITHUB_TOKEN }}
          publish_dir: ./public
```

**Step 2: Commit**

```bash
git add .github/workflows/deploy.yml
git commit -m "feat: add GitHub Actions workflow for deployment"
```

---

### Task 7: Final Integration Test and Polish

**Step 1: Run full local build**

Run: `hugo --minify`
Expected: Site builds with no errors. Output in `public/` directory.

**Step 2: Run local server and verify all pages**

Run: `hugo server`
Expected: All pages work:
- Homepage: hero, about, interests, publications, map
- `/publications/`: full publication list grouped by year
- `/posts/`: blog index with hello-world post
- Dark mode toggle works
- Map tiles switch with theme
- Responsive layout on mobile widths

**Step 3: Final commit**

```bash
git add -A
git commit -m "chore: final polish and integration"
```

**Step 4: Push to GitHub**

Create a repo on GitHub (e.g., `mzf666.github.io` or `mzf666/homepage`), then:

```bash
git remote add origin https://github.com/mzf666/<repo-name>.git
git branch -M main
git push -u origin main
```

Expected: GitHub Action triggers, builds site, deploys to `gh-pages` branch.

---

### Summary

| Task | Description | Estimated Steps |
|------|-------------|-----------------|
| 1 | Init Git + Hugo + PaperMod | 7 steps |
| 2 | Custom homepage layout + CSS | 7 steps |
| 3 | Publications data + page | 6 steps |
| 4 | Visited places map (Leaflet.js) | 4 steps |
| 5 | Blog section | 4 steps |
| 6 | GitHub Actions deployment | 2 steps |
| 7 | Integration test + deploy | 4 steps |

**Dependencies:** Task 1 → Tasks 2-6 (parallel) → Task 7
