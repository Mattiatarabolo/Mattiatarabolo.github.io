# mattiatarabolo.github.io

Source of https://mattiatarabolo.github.io, a Hugo site using the Wowchemy v5 (Academic) theme. The theme is stored in `themes/`, so you don't need Go or an internet connection to build it.

## Updating the site

1. Edit the Markdown in `content/` (or the settings in `config/_default/`).
2. Commit and push to `main`.
3. GitHub Actions (`.github/workflows/pages.yml`) builds the site with Hugo extended 0.111.3, runs `check_site.py`, and publishes it. Watch it in the repo's **Actions** tab.

You never commit the built site. `public/` and `resources/` are ignored.

## Previewing locally

Install [Hugo extended 0.111.3](https://github.com/gohugoio/hugo/releases/tag/v0.111.3). Newer Hugo versions may not work with this theme. Then run:

```sh
hugo server            # live preview at http://localhost:1313
hugo --minify          # full build into public/
python check_site.py   # same check the workflow runs
```

## Unlisted pages: bank callback

`static/.nojekyll`, `static/.well-known/assetlinks.json`, `static/bank-callback/` and `static/bank-callback-sandbox/` serve the finance app's bank redirect. Their source of truth is the app's `callback-site/` folder: copy them from there unchanged, never edit them here.

They must stay **unlisted**:
- Keep them in `static/` only, never in `content/`.
- Don't link to them from any page, menu or redirect.
- Don't mention them in `robots.txt`.

`check_site.py` fails the build if the sitemap, a feed, the search index or any other page mentions `bank-callback`, or if `assetlinks.json` is missing.
