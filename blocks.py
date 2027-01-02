"""Format-neutral content blocks, and how they are fitted into chunks."""
from dataclasses import dataclass

MAX_CHUNK_TOKENS = 200  # headroom under all-MiniLM-L6-v2's 256
OVERLAP_TOKENS = 30


@dataclass(frozen=True)
class Block:
    kind: str  # "text" or "list"
    items: tuple  # one paragraph, or one string per top-level list item
    heading: str = ""
    intro: str = ""


def text_blocks(text):
    for paragraph in text.replace("\r\n", "\n").split("\n\n"):
        if paragraph.strip():
            yield Block("text", (paragraph.strip(),))


def chunk_blocks(blocks, count_tokens, max_tokens=MAX_CHUNK_TOKENS,
                 overlap=OVERLAP_TOKENS):
    """Yield chunk strings. Every piece of a split block repeats its context.

    Token counts are summed word by word, which suits BERT-style tokenizers.
    """
    if not 0 <= overlap < max_tokens:
        raise ValueError("need 0 <= overlap < max_tokens")

    def cost(text):
        return sum(count_tokens(w) for w in text.split())

    for block in blocks:
        context = "\n".join(filter(None, (
            f"{block.heading}:" if block.heading else "", block.intro)))
        items = list(block.items)
        # Context that eats half the budget is treated as content, not repeated.
        if cost(context) > max_tokens // 2:
            items, context = [context, *items], ""
        room = max_tokens - cost(context)
        separator = " " if block.kind == "text" else "\n"

        def emit(body):
            return f"{context}{separator}{body}" if context else body

        group, used = [], 0
        for item in items:
            size = cost(item)
            if group and used + size > room:
                yield emit("\n".join(group))
                group, used = [], 0
            if size > room:
                for part in _split(item, count_tokens, room, min(overlap, room - 1)):
                    yield emit(part)
            else:
                group.append(item)
                used += size
        if group:
            yield emit("\n".join(group))


def _fit(word, count_tokens, limit):
    """Cut a single oversized 'word' (a long URL, say) until each piece fits."""
    size = count_tokens(word)
    if size <= limit or len(word) == 1:
        yield word, size
        return
    middle = len(word) // 2
    yield from _fit(word[:middle], count_tokens, limit)
    yield from _fit(word[middle:], count_tokens, limit)


def _split(text, count_tokens, limit, overlap):
    """Split by words, repeating up to `overlap` tokens between neighbours."""
    pieces = [p for word in text.split() for p in _fit(word, count_tokens, limit)]
    start = 0
    while start < len(pieces):
        end, used = start, 0
        while end < len(pieces) and used + pieces[end][1] <= limit:
            used += pieces[end][1]
            end += 1
        end = max(end, start + 1)  # always make progress
        yield " ".join(word for word, _ in pieces[start:end])
        if end == len(pieces):
            return
        # Step back to repeat the tail, leaving room for at least one new word.
        back, carried = end, 0
        while back - 1 > start:
            size = pieces[back - 1][1]
            if carried + size > overlap or carried + size + pieces[end][1] > limit:
                break
            carried += size
            back -= 1
        start = back
