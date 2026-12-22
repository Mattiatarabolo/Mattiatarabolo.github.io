# mattiatarabolo.github.io

This repository holds the source of my academic website, https://mattiatarabolo.github.io.

The site is built with [Hugo](https://gohugo.io) and the **Wowchemy v5 "Academic"** theme. The theme gives the site its search, dark mode and publication lists, and it is stored in `themes/`, so a build needs no Go and no internet connection.

You only ever edit Markdown and YAML. **GitHub Actions** builds the site and publishes it whenever you push to `main`. You never commit the built HTML: `public/` and `resources/` are ignored.

```
content/      ← the pages (Markdown): home, publications, projects, CV, misc
config/       ← site settings: menus, colours, analytics, …
static/       ← files copied as-is (PDFs, JS, the bank callback files)
assets/       ← site icon
layouts/      ← one small theme override (the About block)
data/         ← share-button settings
themes/       ← the Wowchemy theme (don't edit)
check_site.py ← post-build check, also run by GitHub Actions
.github/workflows/pages.yml ← the build-and-publish workflow
```

---

## 1. Install the tools

You need three things:

| Tool | Version | Why |
|---|---|---|
| Git | any recent | To clone, commit and push |
| **Hugo extended** | **exactly 0.111.3** | Builds the site |
| Python 3 | 3.8 or later | Runs `check_site.py` (standard library only, nothing to `pip install`) |

**Why "extended":** Wowchemy compiles its stylesheets from SCSS, and only the *extended* Hugo build includes the SCSS compiler. The plain `hugo` build fails with an error mentioning "TOCSS".

**Why exactly 0.111.3:** Wowchemy v5 was written for Hugo releases of that period. Newer Hugo versions removed or renamed functions the theme uses (for example `.Site.Author`, `.Site.Social` and the `paginate` setting), and older ones lack features it needs. 0.111.3 is the version the site has always been built with, and the GitHub workflow pins the same one. Use that version locally too, so what you preview is what gets published.

All Hugo downloads are on the official release page: https://github.com/gohugoio/hugo/releases/tag/v0.111.3. Package managers usually install the *latest* Hugo, so where they can't pin 0.111.3, use the official download.

### Windows

```powershell
# Git and Python
winget install --id Git.Git -e
winget install --id Python.Python.3.12 -e

# Hugo extended 0.111.3: option A, winget with a pinned version (if winget lists it)
winget install --id Hugo.Hugo.Extended -e --version 0.111.3
```

If winget doesn't offer 0.111.3, use the official zip (option B):

1. Download `hugo_extended_0.111.3_windows-amd64.zip` from the release page above.
2. Unzip it into a folder such as `C:\tools\hugo`. It contains `hugo.exe`.
3. Add that folder to your PATH: Start → "Edit environment variables for your account" → `Path` → New → `C:\tools\hugo`. Then open a new terminal.

Or use Scoop (option C), which can pin versions:

```powershell
scoop install hugo-extended@0.111.3
```

Check:

```powershell
hugo version   # must say v0.111.3 … +extended
python --version
```

### macOS

```sh
# Git and Python (Homebrew: https://brew.sh)
brew install git python
```

Homebrew's `hugo` formula is always the latest release and can't be pinned to 0.111.3, so install the official build:

```sh
cd /tmp
curl -LO https://github.com/gohugoio/hugo/releases/download/v0.111.3/hugo_extended_0.111.3_darwin-universal.tar.gz
tar -xzf hugo_extended_0.111.3_darwin-universal.tar.gz hugo
sudo mv hugo /usr/local/bin/hugo
xattr -d com.apple.quarantine /usr/local/bin/hugo 2>/dev/null || true   # skip Gatekeeper's "unidentified developer" block
hugo version   # must say v0.111.3 … +extended
```

The `darwin-universal` build runs on both Intel and Apple Silicon Macs.

### Ubuntu / Debian

```sh
sudo apt update
sudo apt install -y git python3
```

**Don't use `sudo apt install hugo`:** Ubuntu's package is the wrong version and usually not the extended build. Don't use the snap either, because it tracks the latest release. Install the official `.deb` instead:

```sh
cd /tmp
wget https://github.com/gohugoio/hugo/releases/download/v0.111.3/hugo_extended_0.111.3_linux-amd64.deb
sudo dpkg -i hugo_extended_0.111.3_linux-amd64.deb
hugo version   # must say v0.111.3 … +extended
```

To keep apt from upgrading it, run `sudo apt-mark hold hugo`.

### Get the source

```sh
git clone https://github.com/Mattiatarabolo/Mattiatarabolo.github.io.git
cd Mattiatarabolo.github.io
```

---

## 2. Preview locally

From the repository folder:

```sh
hugo server
```

Then open **http://localhost:1313**. The preview has live reload: save a Markdown file and the browser updates by itself. Stop it with `Ctrl+C`.

To also show pages marked `draft: true`, use `hugo server -D`.

`hugo server` builds in memory and writes nothing to `public/`.

---

## 3. Change the content

Every page is Markdown with a **front matter** block at the top, between `---` lines, in YAML. Save, watch `hugo server`, and the page updates.

### Home page and About

- `content/_index.md` lays out the home page as two blocks: **About** and **Contact** (address, directions, email).
- `content/authors/admin/_index.md` holds the About text itself: your name, role, bio, interests, education, organisations and social icons (ORCID, Scholar, GitHub, CV link). The text under the front matter is the "About me" paragraph. `admin` is just Wowchemy's username for the site owner; don't rename the folder.
- `content/authors/admin/avatar.jpg` is your photo. Replace the file, keeping the same name.

### Add a publication

Each publication is a folder in `content/publication/` with an `index.md`.

1. Copy an existing folder, for example:
   ```sh
   cp -r content/publication/tarabolo-stability-of-sparse-ecosystems-2025 content/publication/tarabolo-my-new-paper-2026
   ```
   (On Windows PowerShell: `Copy-Item -Recurse content\publication\tarabolo-stability-of-sparse-ecosystems-2025 content\publication\tarabolo-my-new-paper-2026`.)
   The folder name becomes the address: `/publication/tarabolo-my-new-paper-2026/`.
2. Edit its `index.md`. The fields:

   | Field | Meaning |
   |---|---|
   | `title` | Paper title |
   | `authors` | List of names. Write `admin` instead of your own name and it links to your profile and is highlighted |
   | `author_notes` | Optional, one note per author (for example `Equal contribution`) |
   | `date` | Publication date `'YYYY-MM-DD'`; sets the order in lists |
   | `publishDate` | When the page appears on the site (leave as is, or set a date) |
   | `publication_types` | Optional list: `['article-journal']`, `['article']` (preprint), `['paper-conference']`, `['thesis']`, … |
   | `publication` / `publication_short` | Journal name, for example `'*Physical Review E*'` (`*…*` = italics) |
   | `doi` | DOI without `https://doi.org/` |
   | `abstract` | Full abstract (LaTeX `$…$` works) |
   | `summary` | Optional short version for lists |
   | `tags` | List of topics; each tag gets its own page |
   | `featured` | `true` to show it as featured |
   | `url_pdf`, `url_code`, `url_dataset`, `url_slides`, `url_video`, … | Buttons on the page; leave `''` to hide |
   | `image` | Add `featured.png` or `featured.jpg` to the folder for a picture; `caption` is its caption |
   | `projects` | Folder names of related projects, for example `['SCDC']` |

3. Optionally, add a `cite.bib` file in the folder to get a "Cite" button.

### Add a research project

Projects live in `content/project/<Name>/index.md`. Copy an existing folder (for example `content/project/GECaM`) and edit `title`, `summary`, `date`, `tags`, `url_pdf`, `url_code`, and the text below the front matter. Put a `featured.png` in the folder for the card image, with `image.caption` as its caption. To make a card link straight to an outside site, set `external_link`.

### Update the CV

- The **CV page** (`/cv/`) is `content/cv/index.md`: the Education entries are in the `items:` list. Add an entry by copying an existing one.
- The **CV PDF** has two identical copies: `static/media/resume.pdf`, which the "CV" icon in your profile links to (`/media/resume.pdf`), and `content/cv/cv.pdf`, which is served at `/cv/cv.pdf` but not linked anywhere. Replace both files with the new PDF, keeping the names.

### Add a page

For a page under **Miscellaneous**, create `content/miscellaneous/<Name>/index.md`:

```markdown
---
title: "My new page"
summary: "One line shown in lists."
date: 2026-12-22
tags: ["Python"]
share: false
---

Text in Markdown. Math works: $E = mc^2$.
```

It appears at `/miscellaneous/<name>/` and in the Miscellaneous list. The Bouchaud–Mézard page (`content/miscellaneous/Bouchaud_Mezard/`) is an example with embedded HTML and a script (`static/js/bouchaud_mezard.js`).

### Images and files

- An image for a single page goes **in that page's folder** (for example `content/project/SCDC/featured.png`). Use it in the text with `![caption](picture.png)`.
- A file to download (a PDF or similar) goes in `static/`. `static/media/x.pdf` is served at `/media/x.pdf`.
- The site icon is `assets/media/icon.png`.

### Menus

The top navigation bar is `config/_default/menus.yaml`:

```yaml
main:
  - name: Publications
    url: publication/
    weight: 10        # lower = further left
```

Add, remove or reorder entries there. `url: '#contact'` jumps to the Contact block on the home page.

### Site settings

`config/_default/params.yaml`:

- `appearance`: `theme_day` / `theme_night` (colour schemes), `font`, `font_size`.
- `header.navbar.show_day_night`: the dark-mode toggle (`true` / `false`).
- `header.navbar.show_search`: the search icon in the menu.
- `marketing.analytics.google_analytics`: the Google Analytics ID (`G-5MQVMFMQC2`). Set it to `''` to turn analytics off.
- `marketing.seo.description`: the description search engines show.
- `footer.copyright`: the footer text and licence.

`config/_default/config.yaml` holds the site title, URL and technical Hugo settings; you rarely need to touch it.

---

## 4. Test before pushing

Build the site exactly as GitHub will, then run the check:

```sh
hugo --minify
python check_site.py        # on macOS/Ubuntu: python3 check_site.py
```

`hugo --minify` writes the finished site to `public/`. Open `public/index.html` or use `hugo server` to look at it. `check_site.py` must print `OK`. It fails if:

- any built file except the two callback pages mentions `bank-callback` (a link, the sitemap, the RSS feeds, the search index `index.json`);
- `robots.txt` mentions `bank-callback`;
- `.well-known/assetlinks.json` or a callback page is missing, or `assetlinks.json` isn't valid JSON.

The GitHub workflow runs the same two commands and doesn't publish if either fails.

### Common build errors

| Error | Cause and fix |
|---|---|
| `TOCSS: failed to transform` / `this feature is not available in your current Hugo version` | You have the non-extended Hugo. Install **hugo_extended** 0.111.3. |
| `can't evaluate field Author` / `function "…" not defined` / page-template errors right after updating Hugo | Wrong Hugo version. Check `hugo version` and go back to 0.111.3. |
| `failed to unmarshal YAML` / `error parsing page front matter` | A typo in a front matter block: wrong indentation, a tab instead of spaces, or an unquoted value containing `:`. Put such values in quotes, `title: 'A: B'`. The error names the file and line. |
| `module "github.com/wowchemy/…" not found` | Run Hugo from the repository root, and check that `themes/` is complete (don't delete parts of it). |
| A new page doesn't show up | It has `draft: true`, or its `date`/`publishDate` is in the future. Preview with `hugo server -D -F`. |
| `check_site.py` fails with "… mentions bank-callback" | Something links to the callback pages. Remove that link (see section 6). |

---

## 5. Publish

```sh
git add -A
git commit -m "Add new publication"
git push
```

Pushing to `main` starts the **Build and publish site** workflow. It takes about 2 minutes. Then the change is live at https://mattiatarabolo.github.io (reload with `Ctrl+F5` if the browser shows an old copy).

- **See the run:** the repository's **Actions** tab on GitHub. A green tick means it's published; a red cross means it failed. Click it to read the log. The live site keeps the previous version until a run succeeds.
- **Re-run or publish without a change:** Actions → *Build and publish site* → **Run workflow** (on `main`), or open a failed run → **Re-run jobs**.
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

- **Never move, rename, edit or delete them.** The bank and the app depend on these exact addresses. Their **source of truth** is the finance app's repository, folder `callback-site/`. If they need to change, change them there and copy them here unchanged.
- **Keep them unlisted.** No page, menu, redirect or link may point to them. Don't put them in `content/`, which would add them to the menus, sitemap, feeds and search. Don't list them in `robots.txt`, because a `Disallow:` line would advertise the addresses. The pages already tell search engines `noindex`.
- `check_site.py` enforces this on every build.

The site's GitHub repository is public, so this keeps the pages out of sight rather than secret. That's fine: they contain nothing secret.

---

## 7. Upgrading Hugo or the theme later

Don't change the Hugo version casually: the theme is tied to 0.111.3. Wowchemy has since been renamed **Hugo Blox** (https://hugoblox.com), and its newer versions require newer Hugo and a different setup. Upgrading means migrating the theme and the content front matter, not bumping a number. If you do it, do it on a separate branch. Change `HUGO_VERSION` in `.github/workflows/pages.yml` together with your local Hugo, check `hugo server` page by page, and run `check_site.py` before merging.
