"""Infer reading order from PDF word positions and recurring vertical gutters."""

from collections import Counter
from dataclasses import dataclass
from itertools import groupby

from .structure import TextBlock, TextSpan
from .text import clean_line


@dataclass(frozen=True)
class Fragment:
    """Keep the horizontal extent and vertical position of a contiguous line fragment."""

    left: float
    right: float
    top: float
    row: int
    spans: tuple[TextSpan, ...]


def _line(spans: tuple[TextSpan, ...], column: int | None = None) -> TextBlock:
    """Join words and expose any hyperlink target hidden behind a display label."""
    text = clean_line(" ".join(span.text for span in spans))
    for url in dict.fromkeys(span.url for span in spans if span.url):
        if url not in text:
            text += f" ({url})"
    return TextBlock(text, spans, kind="line", column=column)


def _fragments(words: list[TextSpan], width: float) -> list[Fragment]:
    """Group words by baseline and split rows at gaps wider than ordinary word spacing."""
    rows: list[list[TextSpan]] = []
    for word in sorted(words, key=lambda span: span.bounds[3]):
        if not rows or word.bounds[3] - rows[-1][0].bounds[3] > 3:
            rows.append([])
        rows[-1].append(word)

    fragments = []
    for row_number, row in enumerate(rows):
        row.sort(key=lambda span: span.bounds[0])
        first = 0
        for index, word in enumerate(row):
            if index + 1 < len(row) and row[index + 1].bounds[0] - word.bounds[2] < width * 0.035:
                continue
            spans = tuple(row[first:index + 1])
            fragments.append(Fragment(
                left=spans[0].bounds[0], right=spans[-1].bounds[2],
                top=min(span.bounds[1] for span in spans), row=row_number, spans=spans,
            ))
            first = index + 1
    return fragments


def _gutter(fragments: list[Fragment], width: float) -> float | None:
    """Find a repeated column start with overlapping text on both sides of a clear gap."""
    best = None
    best_score = 0
    # Sample a fixed grid so the search remains linear in the number of fragments.
    for step in range(20, 81):
        x = width * step / 100
        margin = width * 0.012
        left = [f for f in fragments if f.right <= x - margin]
        right = [f for f in fragments if f.left >= x + margin]
        if min(len(left), len(right)) < 2:
            continue
        if min(left[-1].top, right[-1].top) < max(left[0].top, right[0].top):
            continue
        aligned = sum(f.left < x + width * 0.06 for f in right)
        if aligned < 2:
            continue
        # Right-aligned year ranges are part of their job rows, not a second column.
        if all(
            not any(c.isalpha() for s in f.spans for c in s.text)
            or any(c.isdigit() for s in f.spans for c in s.text) and len(f.spans) <= 5
            for f in right
        ):
            continue
        crossings = len(fragments) - len(left) - len(right)
        score = min(len(left), len(right)) + aligned - crossings
        if score > best_score:
            best, best_score = x, score
    return best


def reading_order(words: list[TextSpan], width: float) -> tuple[TextBlock, ...]:
    """Read each PDF column top to bottom, leaving spanning headings between regions."""
    fragments = _fragments(words, width)
    gutter = _gutter(fragments, width)
    if gutter is None:
        return tuple(
            _line(tuple(span for part in row for span in part.spans))
            for _, row in groupby(fragments, lambda f: f.row)
        )

    counts = Counter(f.row for f in fragments)

    def spans_columns(fragment: Fragment) -> bool:
        """Keep isolated centered headings outside either column even with an offset gutter."""
        centered = abs((fragment.left + fragment.right) / 2 - width / 2) < width * 0.05
        return fragment.left < gutter < fragment.right or (centered and counts[fragment.row] == 1)

    result = []
    for spanning, group in groupby(fragments, spans_columns):
        if spanning:
            result.extend(_line(fragment.spans) for fragment in group)
        else:
            region = list(group)
            result.extend(_line(f.spans, 1) for f in region if f.right <= gutter)
            result.extend(_line(f.spans, 2) for f in region if f.left >= gutter)
    return tuple(result)
