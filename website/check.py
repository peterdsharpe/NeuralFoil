"""Check the built site: every link, picture and script within website/_site/ must lead to something, and every
picture needs a description for readers who cannot see it (or an empty one, if the text beside it says the same).

python website/check.py
"""

import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

SITE = Path(__file__).resolve().parent / "_site"
ADDRESS = "https://peterdsharpe.github.io/NeuralFoil/"
SKIP = ("site_libs", "_extensions")  # Not our pages


class Page(HTMLParser):
    """The addresses on a page, and the names of the places that links can lead to."""

    def __init__(self, file):
        super().__init__()
        self.links, self.anchors, self.undescribed = set(), set(), set()
        self.feed(file.read_text())

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        self.anchors.update(attributes[name] for name in ("id", "name") if attributes.get(name))
        if attributes.get("content", "").startswith(ADDRESS):
            self.links.add(attributes["content"])  # A picture for social media, for example
        if tag == "img" and "alt" not in attributes:
            self.undescribed.add(attributes["src"])
        self.links.update(
            attributes[name] for name in ("href", "src", "srcset") if attributes.get(name)
        )


pages = {
    file: Page(file)
    for file in SITE.rglob("*.html")
    if not str(file.relative_to(SITE)).startswith(SKIP)
}
problems, n_links = [], 0
for file, page in pages.items():
    problems += [f"{file.relative_to(SITE)}: no description of {x}" for x in page.undescribed]
    for link in page.links:
        parts = urlsplit(link.replace(ADDRESS, "/", 1))
        if parts.scheme or parts.netloc:
            continue
        n_links += 1
        path = unquote(parts.path)
        target = (
            file
            if not path
            else SITE / path[1:]
            if path.startswith("/")
            else (file.parent / path).resolve()
        )
        if target.is_dir():
            target /= "index.html"
        if not target.exists():
            problems.append(f"{file.relative_to(SITE)}: no file for {link}")
        elif (
            parts.fragment
            and target in pages
            and unquote(parts.fragment) not in pages[target].anchors
        ):
            problems.append(f"{file.relative_to(SITE)}: no such place on the page: {link}")

print(f"{len(pages)} pages with {n_links} links within the site, {len(problems)} faults")
sys.exit("\n".join(sorted(problems)) or 0)
