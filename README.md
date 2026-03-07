# Zhanfeng Mo - Personal Academic Website

Personal academic website built with [Hugo](https://gohugo.io/) and the [PaperMod](https://github.com/adityatelange/hugo-PaperMod) theme, deployed to [GitHub Pages](https://mzf666.github.io/).

## Prerequisites

- [Hugo](https://gohugo.io/installation/) (extended version)
- [Git](https://git-scm.com/)

## Local Development

```bash
# Clone with submodules (PaperMod theme)
git clone --recurse-submodules https://github.com/mzf666/mzf666.github.io.git
cd mzf666.github.io

# Start local dev server
hugo server -D
```

The site will be available at `http://localhost:1313/`.

## Project Structure

```
.
├── content/
│   ├── _index.md              # Homepage
│   ├── posts/                 # Blog posts
│   └── publications/          # Publications page
├── data/
│   └── publications.json      # Publication entries
├── layouts/                   # Custom template overrides
├── static/                    # Static assets (images, favicon)
├── themes/PaperMod/           # Theme (git submodule)
├── hugo.yaml                  # Site configuration
└── .github/workflows/deploy.yml
```

## Content Management

### Homepage

Edit `content/_index.md` to update the homepage content (bio, profile photo, etc.).

### Publications

Publication entries are stored in `data/publications.json` and rendered by the template in `layouts/publications/`. Add new publications by appending entries to the JSON file.

### Blog Posts

Create a new post:

```bash
hugo new posts/my-new-post.md
```

Posts use standard Hugo front matter (`title`, `date`, `draft`, `tags`, etc.).

## Configuration

Site configuration lives in `hugo.yaml`. Key settings:

- `baseURL` - Site URL (`https://mzf666.github.io/`)
- `params.author` - Author name
- `params.socialIcons` - Social links (GitHub, Google Scholar, email)
- `menu.main` - Navigation menu items

## Deployment

Deployment is automated via GitHub Actions. Pushing to `main` triggers the workflow in `.github/workflows/deploy.yml`, which builds the site with `hugo --minify` and deploys to the `gh-pages` branch.
