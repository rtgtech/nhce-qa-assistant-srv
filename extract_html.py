"""HTML -> blocks. Strict: only paragraphs and lists, with headings as context."""
import re
from dataclasses import dataclass

from bs4 import BeautifulSoup
from bs4.element import NavigableString, Tag

from blocks import Block

NOISE = ("script", "style", "noscript", "template", "nav", "footer", "aside")
HEADINGS = re.compile(r"h[1-6]")
LISTS = ("ul", "ol")
LINK_RATIO = 0.8  # a list that is mostly link text is treated as a menu


@dataclass
class Page:
    title: str
    blocks: list
    root: str  # "main", "body" or "document"
    coverage: float  # share of visible text that ended up in blocks
    skipped_lists: list


def _clean(text):
    lines = (" ".join(line.split()) for line in text.split("\n"))
    return " ".join(filter(None, lines))


def _list_items(node, depth=0):
    """One string per direct <li>; nested lists are indented under their parent."""
    number = int(node.get("start", 1)) if str(node.get("start", "1")).isdigit() else 1
    for li in node.find_all("li", recursive=False):
        own, nested = [], []

        def collect(parent):
            for child in parent.children:
                if isinstance(child, Tag) and child.name in LISTS:
                    nested.extend(_list_items(child, depth + 1))
                elif isinstance(child, Tag):
                    collect(child)
                    own.append(" " if child.name in ("p", "div") else "")
                elif type(child) is NavigableString:
                    own.append(str(child))

        collect(li)
        marker = f"{number}." if node.name == "ol" else "-"
        number += 1
        text = _clean("".join(own))
        if text or nested:
            yield "\n".join([f"{'  ' * depth}{marker} {text}".rstrip(), *nested])


def extract_html(data, encoding=None):
    soup = BeautifulSoup(data, "lxml",
                         from_encoding=encoding if isinstance(data, bytes) else None)
    title = _clean(soup.title.get_text()) if soup.title else ""
    root = soup.find("main") or soup.body or soup
    used = root.name if root.name in ("main", "body") else "document"

    for tag in root.find_all(NOISE):
        tag.extract()
    if used != "main":  # a site header; headers inside articles are content
        for tag in root.find_all("header"):
            if not tag.find_parent(("article", "section")):
                tag.extract()
    for br in root.find_all("br"):
        br.replace_with("\n")

    blocks, skipped, headings = [], [], []
    pending = None  # a paragraph ending in ":" may introduce the next list
    captured = 0

    def heading():
        return " > ".join(text for _, text in headings)

    def flush():
        nonlocal pending
        if pending:
            blocks.append(Block("text", (pending,), heading()))
            pending = None

    def walk(node):
        nonlocal pending, captured
        for child in node.children:
            if not isinstance(child, Tag):
                continue  # loose text in a div or cell is deliberately ignored
            if HEADINGS.fullmatch(child.name):
                flush()
                level, text = int(child.name[1]), _clean(child.get_text())
                while headings and headings[-1][0] >= level:
                    headings.pop()
                if text:
                    headings.append((level, text))
                    captured += len("".join(text.split()))
            elif child.name in ("p", "li"):  # "li" here means one outside any list
                flush()
                text = _clean(child.get_text())
                captured += len("".join(text.split()))
                if text.endswith(":"):
                    pending = text
                elif text:
                    blocks.append(Block("text", (text,), heading()))
            elif child.name in LISTS:
                total = len("".join(child.get_text().split()))
                linked = sum(len("".join(a.get_text().split()))
                             for a in child.find_all("a"))
                items = tuple(_list_items(child))
                if (total and len(items) >= 3 and linked / total > LINK_RATIO):
                    flush()
                    skipped.append(_clean(child.get_text(" "))[:80])
                elif items:
                    blocks.append(Block("list", items, heading(), pending or ""))
                    captured += total + len("".join((pending or "").split()))
                    pending = None
            else:
                walk(child)

    visible = len("".join(root.get_text().split()))
    walk(root)
    flush()
    coverage = min(1.0, captured / visible) if visible else 0.0
    return Page(title, blocks, used, round(coverage, 2), skipped)
