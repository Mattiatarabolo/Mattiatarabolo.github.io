"""Check a built site before it is published.

Usage: python check_site.py [public_dir]   (default: public)

Fails (exit 1) if:
  - any file in the build, except the callback pages themselves, mentions
    "bank-callback" (sitemap, feeds, Pagefind search index, pages...);
  - robots.txt mentions it;
  - .well-known/assetlinks.json or a callback page is missing.
Standard library only.
"""
import gzip
import json
import sys
from pathlib import Path

NEEDLE = b"bank-callback"
CALLBACK_PAGES = ("bank-callback/index.html", "bank-callback-sandbox/index.html")
ASSETLINKS = ".well-known/assetlinks.json"


def read_text_bytes(path: Path) -> bytes:
    """File bytes; gzip files (such as Pagefind's search index) are decompressed."""
    data = path.read_bytes()
    if data[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(data)
        except (OSError, EOFError):
            pass
    return data


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "public")
    if not root.is_dir():
        print(f"FAIL: {root} is not a directory (build the site first)")
        return 1

    errors = []

    assetlinks = root / ASSETLINKS
    if not assetlinks.is_file():
        errors.append(f"{ASSETLINKS} is missing")
    else:
        try:
            json.loads(assetlinks.read_text(encoding="utf-8"))
        except ValueError as exc:
            errors.append(f"{ASSETLINKS} is not valid JSON: {exc}")

    for page in CALLBACK_PAGES:
        if not (root / page).is_file():
            errors.append(f"{page} is missing")

    robots = root / "robots.txt"
    if robots.is_file() and NEEDLE in robots.read_bytes().lower():
        errors.append("robots.txt mentions bank-callback")

    allowed = {root / p for p in CALLBACK_PAGES}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path in allowed or path == robots:
            continue
        if NEEDLE in read_text_bytes(path).lower():
            errors.append(f"{path.relative_to(root).as_posix()} mentions bank-callback")

    if errors:
        for err in errors:
            print(f"FAIL: {err}")
        return 1
    print(f"OK: {root} passes the unlisted-callback checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
