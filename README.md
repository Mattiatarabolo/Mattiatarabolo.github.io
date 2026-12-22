# mattiatarabolo.github.io

This repository holds the source of my academic website, https://mattiatarabolo.github.io.

The site is built with [Hugo](https://gohugo.io) and **Hugo Blox Kit** (the successor of Wowchemy), using its "Academic CV" blocks. Hugo Blox gives the site its search (Pagefind), light/dark mode and publication lists.

You only ever edit Markdown and YAML. **GitHub Actions** builds the site and publishes it whenever you push to `main`. You never commit the built HTML: `public/`, `resources/` and `node_modules/` are ignored.

```
content/            ← the pages (Markdown): home, publications, projects, CV, misc
data/authors/me.yaml← your profile: name, bio, links, interests, education
config/_default/    ← site settings: params (colours, analytics, search), menus, Hugo config
static/             ← files copied as-is (CV PDF, JS, the bank callback files)
assets/media/       ← site images (your avatar: assets/media/authors/me.jpg)
go.mod, go.sum      ← which version of Hugo Blox the site uses (Hugo module)
package.json, pnpm-lock.yaml ← Tailwind CSS and Pagefind (search) versions
hugoblox.yaml       ← the Hugo version the site is built with
check_site.py       ← post-build check, also run by GitHub Actions
.github/workflows/pages.yml ← the build-and-publish workflow
```

---

## 1. Install the tools

| Tool | Version | Why |
|---|---|---|
| Git | any recent | Clone, commit, push |
| **Hugo extended** | **exactly 0.162.1** | Builds the site |
| Go | 1.21 or later (1.27 is used) | Hugo downloads the Hugo Blox theme as a Go module, which needs Go |
| Node.js | 22 or later | Runs Tailwind CSS (styles) and Pagefind (search) |
| pnpm | 10 (comes with Node via `corepack`) | Installs Tailwind and Pagefind from `pnpm-lock.yaml` |
| Python 3 | 3.8 or later | Runs `check_site.py` (standard library only) |

**Why "extended":** Hugo Blox needs the extended Hugo build for its image and CSS processing.

**Why exactly 0.162.1:** Hugo Blox (currently the May 2026 version) is tested with Hugo 0.162.x and requires at least 0.161.1. **Avoid 0.162.0**: that release changed how empty `dict`s work and breaks every page with links (`assignment to entry in nil map`). 0.162.1 reverted the change. Newer Hugo versions (0.170+) aren't tested with this Hugo Blox version. The GitHub workflow pins the same version, so what you preview is what gets published.

Hugo downloads are on the official release page: https://github.com/gohugoio/hugo/releases/tag/v0.162.1

### Windows

```powershell
winget install --id Git.Git -e
winget install --id GoLang.Go -e
winget install --id OpenJS.NodeJS.LTS -e
winget install --id Python.Python.3.12 -e

# Hugo extended 0.162.1, pinned:
winget install --id Hugo.Hugo.Extended -e --version 0.162.1
```

If winget doesn't offer 0.162.1, download `hugo_extended_0.162.1_windows-amd64.zip` from the release page, unzip it into a folder such as `C:\tools\hugo`, and add that folder to your PATH (Start → "Edit environment variables for your account" → `Path` → New). Scoop can also pin it: `scoop install hugo-extended@0.162.1`.

### macOS

```sh
brew install git go node python
```

Homebrew's `hugo` is always the latest release, so install 0.162.1 from the official build:

```sh
cd /tmp
curl -LO https://github.com/gohugoio/hugo/releases/download/v0.162.1/hugo_extended_0.162.1_darwin-universal.tar.gz
tar -xzf hugo_extended_0.162.1_darwin-universal.tar.gz hugo
sudo mv hugo /usr/local/bin/hugo
xattr -d com.apple.quarantine /usr/local/bin/hugo 2>/dev/null || true
```

### Ubuntu / Debian

Don't use `apt install hugo` or the snap: they give the wrong version. Ubuntu's `golang` and `nodejs` packages are often too old too.

```sh
sudo apt update && sudo apt install -y git python3 curl

# Hugo extended 0.162.1
cd /tmp
wget https://github.com/gohugoio/hugo/releases/download/v0.162.1/hugo_extended_0.162.1_linux-amd64.deb
sudo dpkg -i hugo_extended_0.162.1_linux-amd64.deb
sudo apt-mark hold hugo

# Go (official tarball): see https://go.dev/dl/ for the current file name
wget https://go.dev/dl/go1.27.5.linux-amd64.tar.gz
sudo rm -rf /usr/local/go && sudo tar -C /usr/local -xzf go1.27.5.linux-amd64.tar.gz
echo 'export PATH=$PATH:/usr/local/go/bin' >> ~/.profile && source ~/.profile

# Node.js 22 (NodeSource)
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs
```

### Check everything (all systems)

```sh
hugo version     # v0.162.1 … +extended
go version
node --version   # v22 or later
python --version # or python3 --version
```

### Get the source and install the packages (once)

```sh
git clone https://github.com/Mattiatarabolo/Mattiatarabolo.github.io.git
cd Mattiatarabolo.github.io
corepack enable          # makes the `pnpm` command available (Windows: run the terminal as administrator once, or use `corepack pnpm …` instead of `pnpm …`)
pnpm install             # installs Tailwind and Pagefind into node_modules/
```

The first `hugo` command downloads the Hugo Blox theme (a few MB) into Go's module cache. That needs internet once; later builds work offline.

---

## 2. Preview locally

```sh
hugo server
```

Open **http://localhost:1313**. It reloads automatically when you save a file. Stop it with `Ctrl+C`.

The search box only works in a full build (section 4), because the search index is built after Hugo runs. `hugo server -D` also shows drafts.

---

## 3. Change the content

Every page is Markdown with a **front matter** block at the top, between `---` lines, in YAML.

### Your profile (name, bio, links, education)

`data/authors/me.yaml` holds your name, role, short bio, affiliation, the icon links under your photo (email/contact, ORCID, Google Scholar, GitHub, CV), research interests, and **education**. The education entries feed both the home page and the CV page, including the bullet points in each `summary`.

Link icons use names like `brands/github`, `academicons/orcid`, `academicons/google-scholar`, `academicons/cv`, `at-symbol`.

Your photo is `assets/media/authors/me.jpg`. Replace it, keeping the name.

### Home page

`content/_index.md` lists the home page **sections** (blocks) in order:

1. `resume-biography-3`: photo, name, links, the **About me** text (`text:`), a "Download CV" button, education and interests.
2. `collection` of `publications`: the publication list (`view: citation`).
3. `markdown` with `id: contact`: the Contact section (email, address, directions). The menu's "Contact" link jumps here.

Reorder, add or remove blocks there. Other available blocks are listed at https://docs.hugoblox.com.

### Add a publication

Each publication is a folder in `content/publications/` with an `index.md`. Its address is `/publication/<folder-name>/` (singular, to keep the old site's links working).

1. Copy an existing folder:
   ```sh
   cp -r content/publications/tarabolo-stability-of-sparse-ecosystems-2025 content/publications/tarabolo-my-new-paper-2026
   ```
   (PowerShell: `Copy-Item -Recurse content\publications\tarabolo-stability-of-sparse-ecosystems-2025 content\publications\tarabolo-my-new-paper-2026`)
2. Edit `index.md`:

   | Field | Meaning |
   |---|---|
   | `title` | Paper title |
   | `authors` | List of names. Write `me` for yourself: it's highlighted and linked to your profile |
   | `author_notes` | Optional, one per author (for example `Equal contribution`) |
   | `date` | Publication date `'YYYY-MM-DD'`; sets the order |
   | `publication_types` | Optional: `['article-journal']`, `['article']` (preprint), `['paper-conference']`, `['thesis']` |
   | `publication.name` | Journal, for example `'Physical Review E'` (also `volume`, `issue`) |
   | `abstract`, `summary` | Abstract (LaTeX `$…$` works) and optional short version |
   | `tags` | Topics; each gets a page at `/tag/<name>/` |
   | `featured` | `true` to mark it as featured |
   | `hugoblox.ids` | `doi: '10.xxxx/…'` and/or `arxiv: '2512.22563'`: adds DOI / Preprint buttons automatically |
   | `links` | Extra buttons: `- type: pdf` / `code` / `dataset` / `slides` / `video` / `site` with `url:` (and optional `label:`) |
   | `projects` | Folder names of related projects, for example `['SCDC']` |

3. Optional: a `cite.bib` file in the folder adds a "Cite" button, a `featured.jpg/png` adds an image, and a PDF in the folder is linked automatically.

### Add a research project

Projects live in `content/projects/<Name>/index.md` (address `/project/<name>/`). Copy an existing folder, for example `content/projects/GECaM`, and edit `title`, `date`, `summary`, `tags`, `links` (`- type: pdf` / `code` with `url:`), and the text below the front matter. A `featured.png` in the folder becomes the card image.

### Update the CV

- The **CV page** (`/cv/`, file `content/cv/index.md`) shows the education from `data/authors/me.yaml`. Edit the entries there.
- The **CV PDF** has two identical copies: `static/media/resume.pdf` (linked from the profile icon and both "Download CV" buttons) and `content/cv/cv.pdf` (served at `/cv/cv.pdf`, not linked). Replace both, keeping the names.

### Add a page

For a page under **Miscellaneous**, create `content/miscellaneous/<Name>/index.md`:

```markdown
---
title: "My new page"
summary: "One line shown in lists."
date: 2026-12-22
tags: ["Python"]
---

Text in Markdown. Math works: $E = mc^2$ and $$\int_0^1 f(x)\,dx$$
```

Raw HTML and `<script>` tags are allowed. The Bouchaud–Mézard page (`content/miscellaneous/Bouchaud_Mezard/`, script in `static/js/bouchaud_mezard.js`) is an example.

### Images and files

- An image for one page goes **in that page's folder**; use it with `![caption](picture.png)`.
- Files to download go in `static/`: `static/media/x.pdf` is served at `/media/x.pdf`.

### Menus

`config/_default/menus.yaml` holds the top navigation bar (`weight`: lower = further left). `url: /#contact` jumps to the Contact section on the home page.

### Site settings

`config/_default/params.yaml` (everything is under `hugoblox:`):

- `identity`: site name and description (used by search engines).
- `theme.mode`: the default mode, `light` (`dark` or `system` also work); `theme.pack`: the colour scheme, `minimal` (white, GitHub-blue accents, close to the old Wowchemy site).
- `typography.pack`: the font, `montserrat`, defined in `data/fonts/montserrat.yaml` (Montserrat everywhere, like the old site). Other packs: `academic`, `geometric`, `humanist`, `system`, ….
- `header.theme_toggle`: the sun/moon light/dark button (on); `header.theme_picker`: the colour-scheme picker (off, so visitors can't change the colours).
- `header.search` / `search.enable`: the search box.
- `analytics.google.measurement_id`: the Google Analytics ID (`G-5MQVMFMQC2`). Set it to `""` to turn analytics off.
- `content.math.enable`: LaTeX math (KaTeX).
- `copyright`: the footer notice and licence (CC BY-NC-ND).

`config/_default/hugo.yaml` holds the site address, the `permalinks` that keep the old `/publication/`, `/project/`, `/tag/` addresses, and technical settings.

---

## 4. Test before pushing

Build exactly as GitHub does:

```sh
hugo --minify
pnpm exec pagefind --site public
python check_site.py        # macOS/Ubuntu: python3 check_site.py
```

To look at the full build, including search, serve `public/`:

```sh
python -m http.server 1313 --directory public
```

Then open http://localhost:1313.

`check_site.py` must print `OK`. It fails if:

- any built file except the two callback pages mentions `bank-callback`: a link, the sitemap, the RSS feeds, or the Pagefind search index (it decompresses the index to look inside);
- `robots.txt` mentions `bank-callback`;
- `.well-known/assetlinks.json` or a callback page is missing, or `assetlinks.json` isn't valid JSON.

The GitHub workflow runs the same commands and doesn't publish if any of them fails.

### Common build errors

| Error | Cause and fix |
|---|---|
| `assignment to entry in nil map` | You're on Hugo 0.162.0. Use **0.162.1**. |
| `module "github.com/HugoBlox/kit/…" not found` / `go: command not found` | Go isn't installed or not on PATH; or there's no internet for the first download. |
| Errors mentioning `tailwindcss` or `@tailwindcss/cli` | Run `pnpm install` (or `corepack pnpm install`). |
| `this feature is not available in your current Hugo version` / `requires Hugo extended` | You have the non-extended Hugo. Install **hugo_extended**. |
| `failed to unmarshal YAML` / `error parsing page front matter` | A typo in front matter: indentation, a tab, or an unquoted value containing `:` (quote it: `title: 'A: B'`). The error names the file and line. |
| A new page doesn't show up | `draft: true`, or a `date` in the future (preview with `hugo server -D -F`). |
| `check_site.py`: "… mentions bank-callback" | Something links to the callback pages. Remove that link (section 6). |

---

## 5. Publish

```sh
git add -A
git commit -m "Add new publication"
git push
```

Pushing to `main` runs **Build and publish site** (about 2–3 minutes). Then the change is live (reload with `Ctrl+F5` if the browser shows an old copy).

- **See the run:** the repository's **Actions** tab. A green tick means it's published; a red cross means it failed (click for the log). The live site keeps the previous version until a run succeeds.
- **Re-run or publish without a change:** Actions → *Build and publish site* → **Run workflow**, or open a run → **Re-run jobs**.
- **Pull requests** to `main` are built and checked but not published, which is handy for trying bigger changes.
- One-time setting, already done: Settings → Pages → Source = **GitHub Actions**.

---

## 6. The bank callback files (don't touch)

`static/` contains four files that belong to my personal finance Android app, not to the website:

| File | What it does |
|---|---|
| `static/.well-known/assetlinks.json` | Lets Android open the app directly from the bank's redirect (App Links) |
| `static/bank-callback/index.html` | Redirect page for the production bank connection |
| `static/bank-callback-sandbox/index.html` | Redirect page for the sandbox (test) bank connection |
| `static/.nojekyll` | Stops GitHub's Jekyll from hiding `.well-known/` if the site is ever published from a branch again |

Rules:

- **Never move, rename, edit or delete them.** Their **source of truth** is the finance app's repository, folder `callback-site/`. Change them there and copy them here unchanged.
- **Keep them unlisted.** No page, menu, redirect or link may point to them. Don't put them in `content/`, which would add them to the menus, sitemap, feeds and search. Don't list them in `robots.txt`, because a `Disallow:` line would advertise the addresses. The pages already tell search engines `noindex`.
- Search: Pagefind only indexes pages that Hugo Blox marks with `data-pagefind-body`; the callback pages don't have it, so they aren't indexed. `check_site.py` verifies this on every build.

The site's GitHub repository is public, so this keeps the pages out of sight rather than secret. That's fine: they contain nothing secret.

---

## 7. Upgrading Hugo Blox or Hugo later

The Hugo Blox version is pinned in `go.mod`/`go.sum`, Hugo in `hugoblox.yaml` and `.github/workflows/pages.yml` (keep the two in step), and Tailwind/Pagefind in `pnpm-lock.yaml`. Upgrade on a branch and open a pull request: the workflow builds and checks it without publishing.

```sh
git switch -c upgrade-hugoblox
hugo mod get -u ./...     # latest Hugo Blox
hugo mod tidy
pnpm update               # Tailwind / Pagefind
```

Check the Hugo version that Hugo Blox's own template uses (`hugoblox.yaml` in https://github.com/HugoBlox/hugo-theme-academic-cv). Change it in both `hugoblox.yaml` and the workflow, then check `hugo server` page by page and run the section 4 test before merging. Hugo Blox's release notes: https://github.com/HugoBlox/kit/releases.
